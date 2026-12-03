"""Intel 采集器纯逻辑测试（stub 运行时，不依赖真实显卡）。"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

from llmpod.apps.node.collectors.gpu import intel as mod


class _FakeLevelZeroLib:
    """返回一张 NVIDIA 卡和一张 Intel 卡，验证 Level Zero 枚举的厂商过滤。"""

    @staticmethod
    def zeInit(flags):
        return 0

    @staticmethod
    def zeDriverGet(count, drivers):
        if drivers is None:
            count._obj.value = 1
        else:
            drivers[0] = 1
        return 0

    @staticmethod
    def zeDeviceGet(driver, count, devices):
        if devices is None:
            count._obj.value = 2
        else:
            devices[0] = 11
            devices[1] = 22
        return 0

    @staticmethod
    def zeDeviceGetProperties(handle, out):
        props = out._obj
        props.type = 1
        props.vendorId = 0x10DE if handle == 11 else 0x8086
        props.deviceId = 0x2684 if handle == 11 else 0xB0BF
        props.name = b"GPU"
        return 0

    @staticmethod
    def zeDeviceGetMemoryProperties(handle, count, out):
        out._obj.totalSize = 8 * 1024**3
        return 0


def test_memory_properties_abi_offsets():
    """64 位 ABI：flags 为 uint32，totalSize 8 字节对齐后在偏移 32。"""
    assert mod._ze_device_memory_properties_t.flags.offset == 16
    assert mod._ze_device_memory_properties_t.maxClockRate.offset == 20
    assert mod._ze_device_memory_properties_t.maxBusWidth.offset == 24
    assert ctypes.sizeof(mod._ze_device_memory_properties_t) == 40
    assert mod._ze_device_memory_properties_t.totalSize.offset == 32


def test_level_zero_enumeration_filters_non_intel(monkeypatch):
    monkeypatch.setattr(mod.ZeRuntime, "__init__",
                        lambda self: setattr(self, "lib", _FakeLevelZeroLib()))
    devices = mod.ZeRuntime().devices()
    assert len(devices) == 1
    assert devices[0].device_id == 0xB0BF


def test_device_name_and_architecture():
    assert mod._device_name(0xB0BF) == "Intel Arc B390"
    assert mod._device_name(0xE200) == "Intel Arc B580"
    assert mod._device_name(0x1234) == "Intel GPU 0x1234"


def test_device_name_prefers_product_over_generic_ze_name():
    # WSL 的 Level Zero 只给通用名，产品名对前端更友好。
    assert mod._device_name(0xB080, "Intel(R) Graphics [0xb080]") == "Intel Arc B390"
    # 未命中映射表时保留驱动名。
    assert mod._device_name(0x1234, "Some Vendor GPU") == "Some Vendor GPU"
    assert mod._soc_model(0xB0BF, 30 << 22) == "Xe3"
    assert mod._soc_model(0xE200, 20 << 22) == "Xe2"


def test_build_reports_level_zero_and_render_node(monkeypatch):
    monkeypatch.setattr(mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(mod, "is_wsl", lambda: False)
    monkeypatch.setattr(mod, "device_nodes", lambda patterns: ["/dev/dri/renderD128"])
    cd = SimpleNamespace(driver_version="32.0.101.9033", ip_version=30 << 22,
                         xmx=True, sg8=False, block2d=True, threads_per_eu=8)
    gpu = mod.IntelCollector()._build("Intel(R) Arc(TM) B390 GPU", 0xB0BF, 25 * 1024**3,
                                      12, 2500, True, cd, 0)
    assert gpu.arch == "level_zero"
    assert "Xe3" in gpu.soc_model and "xmx=1" in gpu.soc_model
    assert gpu.render_node == "/dev/dri/renderD128"
    assert gpu.total_vram_gb == 25.0


def test_wsl_reports_dxg(monkeypatch):
    monkeypatch.setattr(mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(mod, "is_wsl", lambda: True)
    monkeypatch.setattr(mod.Path, "exists", lambda self: True)
    cd = SimpleNamespace(driver_version="d", ip_version=0, xmx=True, sg8=False,
                         block2d=False, threads_per_eu=0)
    gpu = mod.IntelCollector()._build("Arc", 0xB0BF, 1024**3, 12, 1, True, cd, 0)
    assert gpu.render_node == "/dev/dxg"


def test_probe_accepts_dxg_without_pci(monkeypatch):
    monkeypatch.setattr(mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(mod, "is_wsl", lambda: True)
    monkeypatch.setattr(mod.Path, "exists", lambda self: True)
    monkeypatch.setattr(mod.ZeRuntime, "available", lambda self: False)
    monkeypatch.setattr(mod.ClRuntime, "available", lambda self: False)
    assert mod.IntelCollector().probe_available() is True
