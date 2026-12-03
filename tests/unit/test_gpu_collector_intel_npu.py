"""Intel NPU（AI Boost）采集器纯逻辑测试。

stub Level Zero，验证两件事：
1. GPU 与 NPU 采集器共用一次 zeInit(0)，各自按 device.type 过滤，互不遮蔽；
2. NPU 上报 arch=npu / 无独立显存 / 稳定 uuid，缺设备时不崩。
"""

from __future__ import annotations

from llmpod.apps.node.collectors.gpu import intel as mod


class _Fn:
    """可写 argtypes/restype 的假函数：ctypes 绑定代码会给函数对象赋属性。"""

    def __init__(self, fn) -> None:
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _FakeLevelZero:
    """一台机器同时有 Arc B390（GPU）和 AI Boost（NPU）。"""

    def __init__(self, *, with_npu: bool = True, init_ok: bool = True) -> None:
        self.with_npu = with_npu
        self.init_ok = init_ok
        self.init_flags: list[int] = []
        self.zeInit = _Fn(self._ze_init)
        self.zeDriverGet = _Fn(self._ze_driver_get)
        self.zeDeviceGet = _Fn(self._ze_device_get)
        self.zeDeviceGetProperties = _Fn(self._ze_device_get_properties)
        self.zeDeviceGetMemoryProperties = _Fn(self._ze_device_get_memory_properties)

    def _ze_init(self, flags):
        self.init_flags.append(flags)
        return 0 if self.init_ok else -1

    def _ze_driver_get(self, count, drivers):
        if drivers is None:
            count._obj.value = 1
        else:
            drivers[0] = 1
        return 0

    def _ze_device_get(self, driver, count, devices):
        want = 2 if self.with_npu else 1
        if devices is None:
            count._obj.value = want
        else:
            devices[0] = 11
            if self.with_npu:
                devices[1] = 22
        return 0

    def _ze_device_get_properties(self, handle, out):
        p = out._obj
        if handle == 11:
            p.type = mod._ZE_DEVICE_TYPE_GPU
            p.vendorId = 0x8086
            p.deviceId = 0xB080
            p.name = b"Intel(R) Graphics [0xb080]"
            p.numSlices = 1
            p.numSubslicesPerSlice = 8
            p.numEUsPerSubslice = 12
            p.coreClockRate = 2_500_000_000
        else:
            p.type = mod._ZE_DEVICE_TYPE_VPU
            p.vendorId = 0x8086
            p.deviceId = 0xB03E
            p.name = b"Intel(R) AI Boost"
            p.numSlices = 1
            p.numSubslicesPerSlice = 1
            p.numEUsPerSubslice = 6
            p.coreClockRate = 0
        return 0

    def _ze_device_get_memory_properties(self, handle, count, out):
        out._obj.totalSize = 25 * 1024**3 if handle == 11 else 0
        return 0


def _patch_runtime(monkeypatch, fake: _FakeLevelZero) -> None:
    monkeypatch.setattr(mod, "_ze_initialized", False)
    monkeypatch.setattr(mod.ZeRuntime, "__init__", lambda self: setattr(self, "lib", fake))


def test_gpu_and_npu_share_one_full_init(monkeypatch):
    """先枚举 GPU 再枚举 NPU，两者都要拿到；zeInit 只能调一次且必须是 0。"""
    fake = _FakeLevelZero()
    _patch_runtime(monkeypatch, fake)

    gpu = mod.ZeRuntime().devices()
    npu = mod.ZeRuntime().devices(mod._ZE_DEVICE_TYPE_VPU)

    assert [d.device_id for d in gpu] == [0xB080]
    assert [d.device_id for d in npu] == [0xB03E]
    assert fake.init_flags == [mod._ZE_INIT_FLAG_ALL]


def test_npu_collector_builds_gpuinfo(monkeypatch):
    """NPU 上报：arch=npu、稳定 uuid、无独立显存、能力写进 soc_model。"""
    _patch_runtime(monkeypatch, _FakeLevelZero())

    got = mod.IntelNpuCollector().collect()

    assert len(got) == 1
    g = got[0]
    assert g.vendor == "intel"
    assert g.arch == "npu"
    assert g.name == "Intel(R) AI Boost"
    assert g.uuid == "intel-npu-b03e-0"
    assert g.soc_model == "AI-Boost|dev=0xB03E|eu=6"
    assert g.total_vram_gb == 0.0
    assert g.render_node is None


def test_probe_available_true_only_when_npu_enumerated(monkeypatch):
    _patch_runtime(monkeypatch, _FakeLevelZero())
    assert mod.IntelNpuCollector().probe_available() is True

    _patch_runtime(monkeypatch, _FakeLevelZero(with_npu=False))
    assert mod.IntelNpuCollector().probe_available() is False


def test_init_failure_returns_empty_without_raising(monkeypatch):
    """zeInit 失败（驱动没投放/版本不对）→ 空表，不让节点采集整体挂掉。"""
    _patch_runtime(monkeypatch, _FakeLevelZero(init_ok=False))

    assert mod.ZeRuntime().devices() == []
    assert mod.ZeRuntime().devices(mod._ZE_DEVICE_TYPE_VPU) == []
    assert mod.IntelNpuCollector().collect() == []
    assert mod.IntelNpuCollector().probe_available() is False


def test_npu_uuid_stable_across_collections(monkeypatch):
    """同一张卡多次采集 uuid 不变（DB upsert 依赖它）。"""
    _patch_runtime(monkeypatch, _FakeLevelZero())
    collector = mod.IntelNpuCollector()
    assert collector.collect()[0].uuid == collector.collect()[0].uuid
