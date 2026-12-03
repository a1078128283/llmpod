"""显卡容量口径：把「硬件报了多少」折成「能装多少」。

独立成模块是为了避开循环导入：``resource`` / ``scheduler.gpu`` / ``services.node_service``
都要用这条口径，而 ``resource`` 被 ``resource_ledger`` 依赖、``resource_ledger`` 又被
``scheduler.gpu`` 依赖。本模块只做纯计算，不碰 ORM、不读配置。

**核显（共享显存）为什么要折**：Arc B390 这类 iGPU 的「显存」是系统内存的一部分，
Level Zero 的 ``total_vram_gb`` 报的是共享堆上限（本机 25.36GB ≈ Windows 物理内存），
而真正能分配的受节点内存约束（WSL 虚拟机只有 15.39GB）。若直接按 25.36GB 记账，
预检会放行一个必然 OOM 的模型（Qwen3.6-35B 就踩过这条）。
"""

from __future__ import annotations

#: 核显共享显存的上报键（``Gpu.spec`` 里的 JSONB 键，本轮上报整体覆盖写）
USABLE_VRAM_SPEC_KEY = "usable_vram_gb"

#: 判定核显的 soc_model 标记（Intel 采集器：``Xe3|xmx=1|...|igpu=1``）
IGPU_MARKER = "igpu=1"


def is_shared_memory_total(total_vram_gb: float, soc_model: str | None) -> bool:
    """这张卡是否是「显存即系统内存」的核显。

    ``soc_model`` 是采集器上报的架构串（Intel 走 ``igpu=1``）；NVIDIA/昇腾不带该标记，
    恒为独显。没有 soc_model 时按独显处理——不靠猜改写别人的容量。
    """
    if not soc_model:
        return False
    return IGPU_MARKER in soc_model


def shared_vram_capacity(
    total_vram_gb: float,
    node_memory_gb: float | None,
    utilization: float,
) -> float | None:
    """核显的有效显存容量：``min(共享堆, 节点内存 × 利用率上限)``。

    节点内存取的是**节点进程看到的内存**——原生 Linux 是整机内存，WSL2 是虚拟机配额，
    两者都是「这张卡真正能借到的池子」。拿不到节点内存时返回 ``None``，调用方不落该键，
    读侧回落到 ``total_vram_gb``（宁可保守放行，也不凭空缩小容量）。
    """
    total = float(total_vram_gb or 0.0)
    memory = float(node_memory_gb or 0.0)
    if total <= 0 or memory <= 0:
        return None
    return round(min(total, memory * utilization), 2)


def usable_vram_gb(gpu) -> float:
    """该卡可用于装模型的容量（GB）——容量判定的唯一取数口。

    优先取 ``spec.usable_vram_gb``（上报时已按 :func:`shared_vram_capacity` 折算）；
    独显或存量行没有该键时回落到 ``total_vram_gb``，行为与改动前一致（测试替身、
    旧数据都不会因此变形）。
    """
    total = float(getattr(gpu, "total_vram_gb", 0.0) or 0.0)
    spec = getattr(gpu, "spec", None)
    if not isinstance(spec, dict):
        return total
    cap = spec.get(USABLE_VRAM_SPEC_KEY)
    try:
        return float(cap) if cap is not None else total
    except (TypeError, ValueError):
        return total
