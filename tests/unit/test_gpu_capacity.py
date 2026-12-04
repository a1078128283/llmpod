"""显卡容量口径单元测试：核显共享显存按可分配上限记账。

背景：Arc B390 这类 iGPU 的「显存」是系统内存的一部分，Level Zero 的 total 由共享堆
给出（Windows 物理内存量级），WSL 里却只有虚拟机配额。直接按 total 记账会让预检放行
必然 OOM 的模型，所以折算值落在 ``Gpu.spec.usable_vram_gb``，读写两侧都走 capacity 模块。
"""

from __future__ import annotations

from types import SimpleNamespace

from llmpod.apps.manager.deployment.capacity import (
    is_shared_memory_total,
    is_system_memory_device,
    shared_vram_capacity,
    system_memory_capacity,
    usable_vram_gb,
)
from llmpod.apps.manager.deployment.resource_ledger import DEFAULT_GPU_MEMORY_UTILIZATION
from llmpod.apps.manager.deployment.scheduler.gpu import card_reserve, physical_fits

_IGPU_SOC = "Xe3|xmx=1|sg8=0|b2d=1|tpe=10|eus=96|igpu=1"


def _gpu(total: float, spec: dict | None = None, used: float = 0.0):
    """最小卡替身：只带容量判定用到的字段。"""
    return SimpleNamespace(uuid="intel-b080-0", total_vram_gb=total, spec=spec or {}, used_vram_gb=used)


def test_is_shared_memory_total():
    assert is_shared_memory_total(25.36, _IGPU_SOC) is True
    # 独显没有 soc_model / 不带 igpu 标记 → 不折容量
    assert is_shared_memory_total(24.0, None) is False
    assert is_shared_memory_total(24.0, "") is False
    assert is_shared_memory_total(31.86, "gfx1201") is False


def test_shared_vram_capacity_takes_min_of_heap_and_node_memory():
    """共享堆 25.36、节点内存 15.39 → 按内存折算；节点内存够大时不放大容量。"""
    # 15.39 × 0.9 = 13.851
    assert shared_vram_capacity(25.36, 15.39, 0.9) == 13.85
    # 节点内存 64GB 时受共享堆本身约束
    assert shared_vram_capacity(25.36, 64.0, 0.9) == 25.36
    # 拿不到节点内存 / 显存为 0 → 不落键（返回 None，读侧回落 total）
    assert shared_vram_capacity(25.36, None, 0.9) is None
    assert shared_vram_capacity(25.36, 0.0, 0.9) is None
    assert shared_vram_capacity(0.0, 15.39, 0.9) is None


def test_usable_vram_gb_prefers_spec_capacity():
    """有折算值取折算值；没有（独显 / 存量行 / 测试替身）回落总显存。"""
    assert usable_vram_gb(_gpu(25.36, {"usable_vram_gb": 13.85})) == 13.85
    assert usable_vram_gb(_gpu(24.0)) == 24.0
    assert usable_vram_gb(_gpu(24.0, {"soc_model": "gfx1201"})) == 24.0
    # 脏值不当真（历史数据/手工改库），回落总显存而不是崩
    assert usable_vram_gb(_gpu(24.0, {"usable_vram_gb": "n/a"})) == 24.0


def test_card_reserve_uses_capacity_not_heap_total():
    """整卡预留按容量×默认占比，不再按 25.36 的共享堆。"""
    gpu = _gpu(25.36, {"usable_vram_gb": 13.85})
    assert card_reserve(gpu, None) == 13.85 * DEFAULT_GPU_MEMORY_UTILIZATION
    assert card_reserve(gpu, 0.5) == 13.85 * 0.5
    # 独显口径不变
    assert card_reserve(_gpu(24.0), None) == 24.0 * DEFAULT_GPU_MEMORY_UTILIZATION


def test_physical_fits_uses_capacity():
    """物理闸按「容量 − 已用」判：按共享堆总量会误放行。"""
    gpu = _gpu(25.36, {"usable_vram_gb": 13.85})
    reserve = card_reserve(gpu, None)  # ≈12.47GB
    assert physical_fits(gpu, reserve, 12.0) is True
    # 心跳已用 2GB → 剩 11.85GB，装不下 12.47GB 的预留
    busy = _gpu(25.36, {"usable_vram_gb": 13.85}, used=2.0)
    assert physical_fits(busy, reserve, 12.0) is False


# ---- NPU（无独立显存）容量口径 ----


def test_system_memory_capacity_for_npu():
    """NPU 的 total_vram_gb 恒 0：容量来自节点内存，不再被 min(0,...) 判死。"""
    # 节点内存 15.39、util 0.9 → 13.85；没有共享堆上限时不打折
    assert system_memory_capacity(15.39, 0.9) == 13.85
    # 采集器若也报了 total（例如 8GB），取两者较小者，不放大容量
    assert system_memory_capacity(15.39, 0.9, 8.0) == 8.0
    assert system_memory_capacity(15.39, 0.9, 25.36) == 13.85
    assert system_memory_capacity(None, 0.9) is None
    assert system_memory_capacity(0.0, 0.9) is None


def test_is_system_memory_device_covers_npu_and_igpu():
    """核显与 NPU 都吃系统内存；独显不是。"""
    npu = SimpleNamespace(
        uuid="intel-npu-b03e-0", arch="npu", total_vram_gb=0.0,
        spec={"soc_model": "AI-Boost|dev=0xB03E|eu=6"},
        soc_model="AI-Boost|dev=0xB03E|eu=6",
    )
    igpu = _gpu(25.36, {"usable_vram_gb": 13.85, "soc_model": _IGPU_SOC})
    igpu.arch = "level_zero"
    igpu.soc_model = _IGPU_SOC
    nv = _gpu(24.0, {})
    nv.arch = "nvidia"
    nv.soc_model = None
    assert is_system_memory_device(npu) is True
    assert is_system_memory_device(igpu) is True
    assert is_system_memory_device(nv) is False


def test_npu_capacity_through_card_reserve():
    """NPU 落 spec.usable_vram_gb 后，整卡预留按节点内存折算，不再算出 0。"""
    npu = SimpleNamespace(
        uuid="intel-npu-b03e-0", arch="npu", total_vram_gb=0.0,
        spec={"usable_vram_gb": 13.85, "shared_memory": True},
        used_vram_gb=0.0,
    )
    assert usable_vram_gb(npu) == 13.85
    assert card_reserve(npu, None) == 13.85 * DEFAULT_GPU_MEMORY_UTILIZATION
    assert physical_fits(npu, card_reserve(npu, None), 12.0) is True
