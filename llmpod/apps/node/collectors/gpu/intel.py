"""Intel GPU 采集器：移植 inferzero 的 Level Zero + OpenCL 检测算法。

为什么这样设计：Intel Arc（Xe-LPG / Xe2 / Xe3，含 Panther Lake 的 Arc B390）
的可靠检测不能只靠 sysfs——DRM 只暴露 card/renderD 节点与显存，拿不到 XMX、
sub-group 宽度、IP 版本这些决定推理内核选择的属性。inferzero（C++/Level Zero
推理引擎）用两套运行时分层解决，本采集器把同样的算法用 ctypes 复刻：

1. Level Zero（ze_loader.dll / libze_loader.so.1）主导枚举：
   ``zeInit(1)``（仅 GPU，排除 NPU）→ ``zeDriverGet`` → ``zeDeviceGet`` →
   ``zeDeviceGetProperties``（name / deviceId / flags / 拓扑 / 时钟）与
   ``zeDeviceGetMemoryProperties``（显存总量）。
2. OpenCL（OpenCL.dll / libOpenCL.so.1）读运行期能力：
   驱动版本（CL_DRIVER_VERSION）、XMX（cl_intel_subgroup_matrix_multiply_accumulate
   扩展串）、sub-group 宽度（CL_DEVICE_SUB_GROUP_SIZES_INTEL）、IP 版本
   （CL_DEVICE_IP_VERSION_INTEL，架构判别）。

两者都在运行时动态加载，不链接任何 SDK——与 Ascend 的 dcmi.py 同思路，宿主
无需安装 Intel oneAPI/Level Zero 开发包，只要显卡驱动自带 loader。

跨平台探测（Windows 原生 node 是 Arc 推理的主运行形态）：
- Windows 没有 /dev、/sys，**不能**走设备节点/PCI sysfs 预检；直接动态加载
  ``ze_loader.dll`` / ``OpenCL.dll`` 并枚举 Intel GPU，枚举到即认为可用。
- Linux / WSL 保留「DRM 节点 → PCI vendor → 运行时」三层闸门，并在运行时
  缺失时降级到 DRM sysfs（仍能上报型号/显存/渲染节点）。

判定口径与 inferzero 一致（见其 zero/clrt.h 与 bench/gpu_bench.cpp）：
- PCI deviceId 0xB080-0xB0BF = Arc B390 / B370（Panther Lake, Xe3）
- 0xE200-0xE21F = Battlemage BMG-G21；0x7D00-0x7DFF = Xe-LPG
- IP 版本 ip_arch = ipv>>22：20 = Xe2，30 = Xe3
- xmx && !sg8 → Xe2/Xe3 类（16-lane sub-groups）
"""

from __future__ import annotations

import ctypes
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from llmpod.apps.node.collectors.gpu.base import GpuCollectorBase
from llmpod.apps.node.collectors.gpu.probe import device_nodes, is_wsl, pci_vendor_present
from llmpod.tunnel.schemas.system import GpuInfo

log = logging.getLogger("llmpod.apps.node.collectors.gpu.intel")

_GB = 1024**3
_IS_WINDOWS = os.name == "nt"

# Intel PCI vendor id
_PCI_VENDOR_INTEL = "0x8086"

# DRM 设备节点（仅 Linux/WSL 有效）：计算卡 + 渲染节点
_INTEL_DEVICE_PATTERNS = ("dri/card*", "dri/renderD*")
_DRM_CLASS_DIR = Path("/sys/class/drm")

# ---- Level Zero 常量（与 inferzero zero/ze_min.h 同口径）----
_ZE_INIT_FLAG_ALL = 0
_ZE_INIT_FLAG_GPU_ONLY = 1
_ZE_INIT_FLAG_VPU_ONLY = 2  # Intel NPU 在 Level Zero 里归 VPU
_ZE_DEVICE_TYPE_GPU = 1
_ZE_DEVICE_TYPE_VPU = 5  # Intel(R) AI Boost（0xB03E）实测 type=5
_ZE_STYPE_DEVICE_PROPERTIES = 0x3
_ZE_STYPE_DEVICE_MEMORY_PROPERTIES = 0x5
_ZE_RESULT_SUCCESS = 0
_ZE_DEVICE_PROPERTY_FLAG_INTEGRATED = 1 << 0

# ---- OpenCL 常量（与 inferzero src/cl_min.h 同口径）----
_CL_DEVICE_TYPE_GPU = 1 << 2
_CL_DEVICE_NAME = 0x102B
_CL_DEVICE_VENDOR_ID = 0x1001
_CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
_CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C
_CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
_CL_DRIVER_VERSION = 0x102D
_CL_DEVICE_EXTENSIONS = 0x1030
_CL_DEVICE_SUB_GROUP_SIZES_INTEL = 0x4108
_CL_DEVICE_IP_VERSION_INTEL = 0x4250
_CL_DEVICE_ID_INTEL = 0x4251
_CL_DEVICE_NUM_THREADS_PER_EU_INTEL = 0x4255
_CL_INTEL_VENDOR_ID = 0x8086

_XMX_EXTENSION = "cl_intel_subgroup_matrix_multiply_accumulate"
_BLOCK2D_EXTENSION = "cl_intel_subgroup_2d_block_io"

# PCI device ID → 商用名（inferzero zero/clrt.h 的范围判定）
_DEVICE_RANGES: tuple[tuple[int, int, str], ...] = (
    (0xB080, 0xB0BF, "Intel Arc B390"),  # Panther Lake Xe3, B390/B370
    (0xE200, 0xE21F, "Intel Arc B580"),  # Battlemage BMG-G21
    (0x7D00, 0x7DFF, "Intel Arc Graphics"),  # Meteor Lake Xe-LPG
    (0x64A0, 0x64FF, "Intel Arc 140V"),  # Lunar Lake Xe2
)

_IP_ARCH_NAMES = {20: "Xe2", 30: "Xe3", 12: "Xe-LPG"}


def _device_name(device_id: int, ze_name: str = "") -> str:
    """返回设备名。

    已知 device ID 优先用产品名：Level Zero 在 WSL 下只上报通用名
    ``Intel(R) Graphics [0xb080]``，前端展示不如 ``Intel Arc B390`` 直观。
    device ID 未命中映射表时回退到驱动名。

    Args:
        device_id: PCI device ID（Level Zero ``deviceId`` 或 sysfs ``device``）。
        ze_name: Level Zero / OpenCL 上报的驱动名。

    Returns:
        产品名；未知 ID 用驱动名或十六进制写法。
    """
    for lo, hi, name in _DEVICE_RANGES:
        if lo <= device_id <= hi:
            return name
    if ze_name:
        return ze_name
    return f"Intel GPU 0x{device_id:04X}" if device_id else "Intel GPU"


def _soc_model(device_id: int, ip_version: int) -> str | None:
    """架构/SoC 标识，写进 ``Gpu.spec.soc_model``（与 AMD gfx1201 同口径）。

    Args:
        device_id: PCI device ID。
        ip_version: OpenCL ``CL_DEVICE_IP_VERSION_INTEL`` 原值；0 表示不可用。

    Returns:
        ``Xe2`` / ``Xe3`` / ``Xe-LPG`` 等；无法判定时返回 None。
    """
    ip_arch = ip_version >> 22
    if ip_arch in _IP_ARCH_NAMES:
        return _IP_ARCH_NAMES[ip_arch]
    for lo, hi, _ in _DEVICE_RANGES:
        if lo <= device_id <= hi:
            return "Xe3" if lo == 0xB080 else "Xe2" if lo in (0xE200, 0x64A0) else "Xe-LPG"
    return None


# ---- Level Zero 最小 ctypes 绑定 ----


class _ze_device_properties_t(ctypes.Structure):
    """``ze_device_properties_t``（Level Zero 1.x ABI，368 字节）。

    只声明用到的字段，其余按 ABI 顺序保留占位；末尾 ``name`` 保证结构对齐。
    """

    _fields_ = [
        ("stype", ctypes.c_int),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_int),
        ("vendorId", ctypes.c_uint32),
        ("deviceId", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subdeviceId", ctypes.c_uint32),
        ("coreClockRate", ctypes.c_uint32),
        ("maxMemAllocSize", ctypes.c_uint64),
        ("maxHardwareContexts", ctypes.c_uint32),
        ("maxCommandQueuePriority", ctypes.c_uint32),
        ("numThreadsPerEU", ctypes.c_uint32),
        ("physicalEUSimdWidth", ctypes.c_uint32),
        ("numEUsPerSubslice", ctypes.c_uint32),
        ("numSubslicesPerSlice", ctypes.c_uint32),
        ("numSlices", ctypes.c_uint32),
        ("timerResolution", ctypes.c_uint64),
        ("timestampValidBits", ctypes.c_uint32),
        ("kernelTimestampValidBits", ctypes.c_uint32),
        ("uuid", ctypes.c_ubyte * 16),
        ("name", ctypes.c_char * 256),
    ]


class _ze_device_memory_properties_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int),
        ("pNext", ctypes.c_void_p),
        # Level Zero ABI: flags/maxClockRate/maxBusWidth are uint32; totalSize is uint64.
        # 之前把 flags 写成 uint64 会把 totalSize 整体偏移 8 字节，读到错误显存。
        ("flags", ctypes.c_uint32),
        ("maxClockRate", ctypes.c_uint32),
        ("maxBusWidth", ctypes.c_uint32),
        ("totalSize", ctypes.c_uint64),
    ]


# zeInit 每进程只生效一次，且「先到先得」：实测先 zeInit(1) 后 zeInit(2) 只能枚举到
# GPU，反过来只能枚举到 NPU；先 zeInit(0) 则两类设备都在，后续带 flag 的调用不会缩窄
# （但仍返回成功）。所以 GPU 与 NPU 采集器共用本函数做一次全设备初始化，再各自按
# device.type 过滤——否则 REGISTRY 的先后会决定哪类设备"消失"。
_ze_initialized = False


def _ze_init(lib: ctypes.CDLL) -> bool:
    """进程级只调一次 zeInit(0)，成功后续调用直接返回 True。"""
    global _ze_initialized
    if _ze_initialized:
        return True
    try:
        if lib.zeInit(_ZE_INIT_FLAG_ALL) != _ZE_RESULT_SUCCESS:
            return False
    except AttributeError:
        return False
    _ze_initialized = True
    return True


# WSL2 的 NPU 驱动库由宿主映射进容器，但容器 ldconfig 通常不含 /usr/lib/wsl/lib，
# loader 按 soname 找不到它：实测容器内 zeInit(2)=0x78000001（宿主是 0），
# 而 LD_LIBRARY_PATH=/usr/lib/wsl/lib 或预先 RTLD_GLOBAL 加载该库后即可枚举 AI Boost。
# 预载必须在第一次 zeInit 之前（见 _ze_init 的「先到先得」），所以放在 ZeRuntime 构造里。
_WSL_NPU_LIBS = (
    Path("/usr/lib/wsl/lib/libze_intel_npu.so.1"),
    Path("/usr/lib/x86_64-linux-gnu/libze_intel_npu.so.1"),
)


def _preload_wsl_npu_driver() -> None:
    """在 WSL 容器中预载 NPU 驱动，让随后的 zeInit(0) 同时看到 GPU 与 NPU。"""
    if _IS_WINDOWS or not is_wsl():
        return
    for path in _WSL_NPU_LIBS:
        if not path.exists():
            continue
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            return
        except OSError as e:
            log.debug("preload %s failed: %s", path, e)


class ZeRuntime:
    """Level Zero 动态加载器 + 设备枚举（ctypes，无 SDK 依赖）。

    Windows 用 ``ze_loader.dll``（显卡驱动自带），Linux 用
    ``libze_loader.so.1``（intel-level-zero-gpu / libze1 提供）。
    """

    # Windows 优先 DLL；Linux 优先 .so。放同一元组让 ctypes.CDLL 按名探测。
    _LIB_NAMES = ("ze_loader.dll", "libze_loader.so.1", "/usr/lib/wsl/lib/libze_loader.so")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        self.loaded_as: str = ""
        _preload_wsl_npu_driver()
        for name in self._LIB_NAMES:
            try:
                self.lib = ctypes.CDLL(name)
                self.loaded_as = name
                break
            except OSError:
                continue

    def available(self) -> bool:
        return self.lib is not None

    def devices(self, device_type: int = _ZE_DEVICE_TYPE_GPU) -> list[_ZeDevice]:
        """枚举指定类型的 Intel Level Zero 设备。

        Args:
            device_type: ``1`` = GPU（默认，Arc B390 等），``5`` = VPU/NPU
                （Intel AI Boost）。初始化统一走 :func:`_ze_init`（全设备一次），
                这里只按类型过滤，两个采集器同进程也互不遮蔽。

        Returns:
            ``_ZeDevice`` 列表；loader 缺失、初始化失败或无设备时返回空表。
        """
        lib = self.lib
        if lib is None:
            return []
        try:
            lib.zeInit.argtypes = [ctypes.c_uint32]
            lib.zeInit.restype = ctypes.c_int
        except AttributeError:
            return []
        if not _ze_init(lib):
            return []

        lib.zeDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        lib.zeDriverGet.restype = ctypes.c_int
        ndrv = ctypes.c_uint32(0)
        if lib.zeDriverGet(ctypes.byref(ndrv), None) != _ZE_RESULT_SUCCESS or ndrv.value == 0:
            return []
        drivers = (ctypes.c_void_p * ndrv.value)()
        if lib.zeDriverGet(ctypes.byref(ndrv), drivers) != _ZE_RESULT_SUCCESS:
            return []

        lib.zeDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        lib.zeDeviceGet.restype = ctypes.c_int
        lib.zeDeviceGetProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ze_device_properties_t)]
        lib.zeDeviceGetProperties.restype = ctypes.c_int
        lib.zeDeviceGetMemoryProperties.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        lib.zeDeviceGetMemoryProperties.restype = ctypes.c_int

        out: list[_ZeDevice] = []
        for drv in drivers:
            ndev = ctypes.c_uint32(0)
            if lib.zeDeviceGet(drv, ctypes.byref(ndev), None) != _ZE_RESULT_SUCCESS or ndev.value == 0:
                continue
            handles = (ctypes.c_void_p * ndev.value)()
            if lib.zeDeviceGet(drv, ctypes.byref(ndev), handles) != _ZE_RESULT_SUCCESS:
                continue
            for h in handles:
                props = _ze_device_properties_t()
                props.stype = _ZE_STYPE_DEVICE_PROPERTIES
                if lib.zeDeviceGetProperties(h, ctypes.byref(props)) != _ZE_RESULT_SUCCESS:
                    continue
                if props.type != device_type:
                    continue
                # Level Zero 可以由其他厂商实现；这里只收 Intel 设备，避免把
                # 非 Intel 卡错误标成 level_zero/npu 后送去 OVMS 容器。
                if props.vendorId != _CL_INTEL_VENDOR_ID:
                    continue
                nmem = ctypes.c_uint32(1)
                mem = _ze_device_memory_properties_t()
                mem.stype = _ZE_STYPE_DEVICE_MEMORY_PROPERTIES
                total = 0
                if lib.zeDeviceGetMemoryProperties(h, ctypes.byref(nmem), ctypes.byref(mem)) == _ZE_RESULT_SUCCESS:
                    total = mem.totalSize
                out.append(_ZeDevice(props, total))
        return out


class _ZeDevice(NamedTuple):
    props: _ze_device_properties_t
    total_mem: int

    @property
    def name(self) -> str:
        return self.props.name.decode("utf-8", "replace").strip().rstrip("\x00")

    @property
    def device_id(self) -> int:
        return int(self.props.deviceId)

    @property
    def integrated(self) -> bool:
        return bool(self.props.flags & _ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)

    @property
    def eus(self) -> int:
        return self.props.numSlices * self.props.numSubslicesPerSlice * self.props.numEUsPerSubslice

    @property
    def clock_mhz(self) -> int:
        return self.props.coreClockRate // 1_000_000


# ---- OpenCL 最小 ctypes 绑定（读设备能力）----


class ClRuntime:
    """OpenCL 动态加载器：只读取设备属性，不创建上下文/编译 kernel。"""

    _LIB_NAMES = ("OpenCL.dll", "libOpenCL.so.1", "/usr/lib/wsl/lib/libOpenCL.so")

    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        for name in self._LIB_NAMES:
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue

    def available(self) -> bool:
        return self.lib is not None

    def _info(self, device: ctypes.c_void_p, param: int, ctype, size: int | None = None):
        lib = self.lib
        if lib is None:
            return None
        buf = ctype() if size is None else (ctype * size)()
        lib.clGetDeviceInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.clGetDeviceInfo.restype = ctypes.c_int
        ret = ctypes.c_size_t(0)
        n = ctypes.sizeof(buf)
        if lib.clGetDeviceInfo(device, param, n, ctypes.byref(buf), ctypes.byref(ret)) != _ZE_RESULT_SUCCESS:
            return None
        return buf.value if size is None else list(buf)

    def enumerate(self) -> list[_ClDevice]:
        lib = self.lib
        if lib is None:
            return []
        lib.clGetPlatformIDs.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.clGetPlatformIDs.restype = ctypes.c_int
        nplat = ctypes.c_uint32(0)
        if lib.clGetPlatformIDs(0, None, ctypes.byref(nplat)) != _ZE_RESULT_SUCCESS or nplat.value == 0:
            return []
        plats = (ctypes.c_void_p * nplat.value)()
        if lib.clGetPlatformIDs(nplat.value, plats, None) != _ZE_RESULT_SUCCESS:
            return []

        lib.clGetDeviceIDs.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.clGetDeviceIDs.restype = ctypes.c_int
        out: list[_ClDevice] = []
        for plat in plats:
            ndev = ctypes.c_uint32(0)
            if lib.clGetDeviceIDs(plat, _CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(ndev)) != _ZE_RESULT_SUCCESS:
                continue
            if ndev.value == 0:
                continue
            devs = (ctypes.c_void_p * ndev.value)()
            if lib.clGetDeviceIDs(plat, _CL_DEVICE_TYPE_GPU, ndev.value, devs, None) != _ZE_RESULT_SUCCESS:
                continue
            for d in devs:
                vendor = self._info(d, _CL_DEVICE_VENDOR_ID, ctypes.c_uint32)
                if vendor != _CL_INTEL_VENDOR_ID:
                    continue
                out.append(_ClDevice(self, d))
        return out


class _ClDevice:
    """单个 OpenCL 设备的惰性属性读取器。"""

    def __init__(self, rt: ClRuntime, handle: ctypes.c_void_p) -> None:
        self.rt = rt
        self.h = handle

    def _str(self, param: int) -> str:
        lib = self.rt.lib
        if lib is None:
            return ""
        buf = ctypes.create_string_buffer(16384)
        lib.clGetDeviceInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.clGetDeviceInfo.restype = ctypes.c_int
        if lib.clGetDeviceInfo(self.h, param, len(buf), buf, None) != _ZE_RESULT_SUCCESS:
            return ""
        return buf.value.decode("utf-8", "replace").strip()

    def _uint(self, param: int) -> int:
        v = self.rt._info(self.h, param, ctypes.c_uint32)
        return int(v) if v is not None else 0

    def _ulong(self, param: int) -> int:
        v = self.rt._info(self.h, param, ctypes.c_uint64)
        return int(v) if v is not None else 0

    @property
    def name(self) -> str:
        return self._str(_CL_DEVICE_NAME)

    @property
    def driver_version(self) -> str:
        return self._str(_CL_DRIVER_VERSION)

    @property
    def device_id(self) -> int:
        return self._uint(_CL_DEVICE_ID_INTEL)

    @property
    def eus(self) -> int:
        return self._uint(_CL_DEVICE_MAX_COMPUTE_UNITS)

    @property
    def clock_mhz(self) -> int:
        return self._uint(_CL_DEVICE_MAX_CLOCK_FREQUENCY)

    @property
    def total_mem(self) -> int:
        return self._ulong(_CL_DEVICE_GLOBAL_MEM_SIZE)

    @property
    def ip_version(self) -> int:
        return self._uint(_CL_DEVICE_IP_VERSION_INTEL)

    @property
    def threads_per_eu(self) -> int:
        return self._uint(_CL_DEVICE_NUM_THREADS_PER_EU_INTEL)

    @property
    def xmx(self) -> bool:
        return _XMX_EXTENSION in self._str(_CL_DEVICE_EXTENSIONS)

    @property
    def block2d(self) -> bool:
        return _BLOCK2D_EXTENSION in self._str(_CL_DEVICE_EXTENSIONS)

    @property
    def sg8(self) -> bool:
        """是否支持 8-lane sub-group：Xe-LPG 有；Xe2/Xe3 只有 16/32。"""
        lib = self.rt.lib
        if lib is None:
            return False
        sizes = (ctypes.c_size_t * 8)()
        ret = ctypes.c_size_t(0)
        lib.clGetDeviceInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.clGetDeviceInfo.restype = ctypes.c_int
        if lib.clGetDeviceInfo(
            self.h, _CL_DEVICE_SUB_GROUP_SIZES_INTEL,
            ctypes.sizeof(sizes), sizes, ctypes.byref(ret),
        ) != _ZE_RESULT_SUCCESS:
            return False
        n = min(ret.value // ctypes.sizeof(ctypes.c_size_t), 8)
        return any(sizes[i] == 8 for i in range(n))


# ---- DRM sysfs 降级路径（仅 Linux/WSL）----


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return ""


def _read_int(path: Path) -> int:
    try:
        return int(_read_text(path))
    except ValueError:
        return 0


def _iter_intel_cards() -> Iterator[Path]:
    """遍历 ``/sys/class/drm/cardN``，只产出 PCI vendor 为 Intel 的卡。"""
    try:
        cards = [p for p in _DRM_CLASS_DIR.iterdir()
                 if p.name.startswith("card") and p.name[4:].isdigit()]
    except OSError:
        return
    for card_dir in sorted(cards, key=lambda p: int(p.name[4:])):
        if _read_text(card_dir / "device" / "vendor").lower() == _PCI_VENDOR_INTEL:
            yield card_dir


class IntelCollector(GpuCollectorBase):
    """Intel GPU 采集器（Level Zero + OpenCL，sysfs 降级）。

    探测顺序随平台不同：

    - Windows：直接动态加载 ``ze_loader.dll`` / ``OpenCL.dll`` 枚举 Intel GPU。
      Windows 无 /dev 与 /sys，设备节点/PCI 预检恒不可用，故跳过。
    - Linux/WSL：DRM 节点 → PCI vendor（``probe.py`` 在 WSL 返回 None 即跳过）
      → Level Zero/OpenCL 运行时；运行时缺失仍允许 sysfs 上报基础信息。
    """

    vendor = "intel"
    # 软件栈名，与 nvidia/cann/rocm/cpu 同级；镜像目录按它匹配推理镜像。
    # 选 level_zero 而非 intel，是因为 catalog/调度键的语义是「软件栈」而非「厂商」，
    # 且与 inferzero 引擎实际使用的运行时一致（Intel oneAPI Level Zero）。
    arch = "level_zero"

    def probe_available(self) -> bool:
        """探测 Intel GPU；WSL 用 /dev/dxg，原生 Linux 用 /dev/dri。"""
        ze = ZeRuntime()
        cl = ClRuntime()
        try:
            if ze.available() and ze.devices():
                return True
            if cl.available() and cl.enumerate():
                return True
        except Exception as e:  # noqa: BLE001 - 异常驱动可能从 ctypes 抛出任意异常
            log.warning("Intel runtime enumeration failed: %s", e)

        if _IS_WINDOWS:
            log.debug("Windows: no Intel GPU enumerated via Level Zero/OpenCL")
            return False

        # WSL 的 GPU-P 架构通过 dxg 转发，faux_driver 的 card0 不是真实显卡。
        if is_wsl():
            return Path("/dev/dxg").exists()
        devices = device_nodes(_INTEL_DEVICE_PATTERNS)
        if not devices:
            log.debug("no /dev/dri device nodes, Intel GPU collection disabled")
            return False
        if pci_vendor_present(_PCI_VENDOR_INTEL) is False:
            log.info("no Intel PCI device (vendor %s), skipping", _PCI_VENDOR_INTEL)
            return False
        return any("/dri/card" in d for d in devices)

    def collect(self) -> list[GpuInfo]:
        ze = ZeRuntime()
        cl = ClRuntime()
        ze_devs = ze.devices() if ze.available() else []
        cl_devs = cl.enumerate() if cl.available() else []

        # OpenCL 设备按 deviceId 匹配 Level Zero 设备，拿不到时用名字兜底。
        cl_by_id: dict[int, _ClDevice] = {}
        cl_by_name: dict[str, _ClDevice] = {}
        for d in cl_devs:
            if d.device_id:
                cl_by_id[d.device_id] = d
            if d.name:
                cl_by_name[d.name] = d

        gpus: list[GpuInfo] = []
        for i, zd in enumerate(ze_devs):
            cd = cl_by_id.get(zd.device_id) or cl_by_name.get(zd.name)
            gpus.append(self._build(zd.name, zd.device_id, zd.total_mem, zd.eus,
                                    zd.clock_mhz, zd.integrated, cd, i))

        # Level Zero 不可用 → 用 OpenCL 设备独立建卡。
        if not ze_devs:
            for i, cd in enumerate(cl_devs):
                gpus.append(self._build(cd.name, cd.device_id, cd.total_mem, cd.eus,
                                        cd.clock_mhz, False, cd, i))

        # 两套运行时都没拿到 → DRM sysfs 降级（Linux/WSL）。
        if not gpus and not _IS_WINDOWS:
            gpus = self._collect_from_sysfs()
        return gpus

    def _collect_from_sysfs(self) -> list[GpuInfo]:
        """从 DRM sysfs 采集基础信息（型号/显存/渲染节点），无 Level Zero 能力细节。"""
        # renderD 节点单独枚举并过滤，避免把 cardN 误当渲染节点（stub/异常 sysfs 亦可防）。
        render_nodes = [d for d in device_nodes(("dri/renderD*",)) if "renderD" in d]
        out: list[GpuInfo] = []
        for i, card_dir in enumerate(_iter_intel_cards()):
            dev = card_dir / "device"
            try:
                did = int(_read_text(dev / "device") or "0", 16)
            except ValueError:
                did = 0
            total = _read_int(dev / "mem_info_vram_total")
            # 核显没有独立显存：用 visible VRAM 近似（DRM 的 vram_total 常为 0）。
            if total <= 0:
                total = _read_int(dev / "mem_info_vis_vram_total")
            out.append(GpuInfo(
                uuid=f"intel-{did:04x}-{card_dir.name}",
                index=i,
                name=_device_name(did),
                vendor=self.vendor,
                arch=self.arch,
                soc_model=_soc_model(did, 0),
                render_node=render_nodes[0] if render_nodes else None,
                total_vram_gb=round(total / _GB, 2),
                used_vram_gb=round(_read_int(dev / "mem_info_vram_used") / _GB, 2),
            ))
        return out

    def _build(
        self,
        name: str,
        device_id: int,
        total_mem: int,
        eus: int,
        clock_mhz: int,
        integrated: bool,
        cd: _ClDevice | None,
        index: int,
    ) -> GpuInfo:
        """把 Level Zero / OpenCL 采集结果组装成一个 ``GpuInfo``。

        Args:
            name: 驱动上报的设备名。
            device_id: PCI device ID。
            total_mem: 显存总量（字节）。
            eus: EU（执行单元）数量。
            clock_mhz: 核心频率（MHz）。
            integrated: 是否核显（暂不单独落库，保留供后续 spec 扩展）。
            cd: 匹配到的 OpenCL 设备，可为 None。
            index: 厂商内序号（分发器会做全局重排）。

        Returns:
            填好 arch/soc_model/驱动/显存的 ``GpuInfo``。
        """
        driver = cd.driver_version if cd else ""
        ip_version = cd.ip_version if cd else 0
        xmx = cd.xmx if cd else False
        sg8 = cd.sg8 if cd else False
        block2d = cd.block2d if cd else False
        threads = cd.threads_per_eu if cd else 0
        # XMX 且无 8-lane sub-group = Xe2/Xe3（inferzero 的能力判据）。
        ip_arch = ip_version >> 22
        arch = (_IP_ARCH_NAMES.get(ip_arch)
                or ("Xe2/Xe3" if (xmx and not sg8) else None)
                or _soc_model(device_id, ip_version)
                or "Xe-LPG")
        # 能力标记写进 soc_model，供镜像目录/调度识别（与 AMD gfx1201 同口径）。
        caps = f"{arch}|xmx={'1' if xmx else '0'}|sg8={'1' if sg8 else '0'}|b2d={'1' if block2d else '0'}"
        if threads:
            caps += f"|tpe={threads}"
        if eus:
            caps += f"|eus={eus}"
        if integrated:
            caps += "|igpu=1"
        # 设备节点同时是调度与容器直通的输入。WSL 用 /dev/dxg 做 GPU-PV 转发，
        # 但 Level Zero UMD 实际打开的是 /dev/dri/renderD*；card0 属于 faux_driver，
        # 不参与显卡识别。render 节点由 OvmsAdapter.build_device_config 一并直通。
        if not _IS_WINDOWS:
            if is_wsl() and Path("/dev/dxg").exists():
                render_node = "/dev/dxg"
            else:
                nodes = [d for d in device_nodes(("dri/renderD*",)) if "renderD" in d]
                render_node = nodes[index] if index < len(nodes) else None
        else:
            render_node = None
        # 稳定 uuid：PCI device ID + 序号（重启后相同卡仍得同一 uuid）。
        return GpuInfo(
            uuid=f"intel-{device_id:04x}-{index}",
            index=index,
            name=_device_name(device_id, name or ""),
            vendor=self.vendor,
            arch=self.arch,
            soc_model=caps,
            render_node=render_node,
            driver_version=driver,
            sm_clock_mhz=clock_mhz,
            total_vram_gb=round(total_mem / _GB, 2),
            used_vram_gb=0.0,
            utilization=0.0,
        )


class IntelNpuCollector(GpuCollectorBase):
    """Intel NPU（AI Boost）采集器：Level Zero VPU 路径。

    WSL2 实测 ``zeInit(2)`` 能拿到 ``Intel(R) AI Boost``（type=5 / 0xB03E），
    且 guest 里**没有** ``/dev/accel``——NPU 走的不是 DRM render 节点，所以
    ``render_node`` 留空，也不套用 GPU 的 sysfs/PCI 闸门。

    与 :class:`IntelCollector` 共用进程级 ``zeInit(0)``（见 :func:`_ze_init`），
    这里只按 ``device.type == 5`` 过滤：两个采集器同时注册时谁先谁后都能拿到
    自己的设备。NPU 没有独立显存，``total_vram_gb`` 恒 0，容量折算交给调度侧。
    """

    vendor = "intel"
    # 软件栈名：单独一档，避免 NPU 被镜像目录当成 level_zero 的 GPU 匹配
    arch = "npu"

    def probe_available(self) -> bool:
        """只认 Level Zero 枚举到的 NPU，不做设备节点/PCI 猜测。"""
        ze = ZeRuntime()
        try:
            if ze.available() and ze.devices(_ZE_DEVICE_TYPE_VPU):
                return True
        except Exception as e:  # noqa: BLE001 - 异常驱动可能从 ctypes 抛出任意异常
            log.warning("Intel NPU enumeration failed: %s", e)
        log.debug("no Intel NPU enumerated via Level Zero")
        return False

    def collect(self) -> list[GpuInfo]:
        """把 Level Zero 的 VPU 设备组装成 ``GpuInfo``（无独立显存）。"""
        ze = ZeRuntime()
        if not ze.available():
            return []
        out: list[GpuInfo] = []
        for i, zd in enumerate(ze.devices(_ZE_DEVICE_TYPE_VPU)):
            did = zd.device_id
            name = zd.name or f"Intel NPU 0x{did:04X}"
            # NPU 的 slices/subslices 不是 GPU 那套拓扑，乘积（18）没有语义；
            # 用 Level Zero 原样的 numEUsPerSubslice（实测 6）作为能力标记。
            eus = int(zd.props.numEUsPerSubslice) or 6
            out.append(
                GpuInfo(
                    uuid=f"intel-npu-{did:04x}-{i}",
                    index=i,
                    name=name,
                    vendor=self.vendor,
                    arch=self.arch,
                    soc_model=f"AI-Boost|dev=0x{did:04X}|eu={eus}",
                    total_vram_gb=0.0,
                    used_vram_gb=0.0,
                    utilization=0.0,
                    sm_clock_mhz=zd.clock_mhz,
                    # 原生 Linux 的 NPU 走 /dev/accel；WSL2 没有该节点（Level Zero VPU
                    # 转发），留空。部署侧据此决定挂 accel 设备还是整目录挂 /usr/lib/wsl。
                    render_node=(
                        "/dev/accel/accel0"
                        if not _IS_WINDOWS and Path("/dev/accel/accel0").exists()
                        else None
                    ),
                )
            )
        return out
