"""llama.cpp 适配器的 Intel Arc（level_zero）支持测试。

覆盖三件事：
- ``level_zero`` 在声明里（否则调度/预检直接判不支持，GGUF 在 Intel 卡上无路可走）；
- 设备直通与 OVMS 同一份实现（``/dev/dxg`` 必带 ``/dev/dri`` 与整个 ``/usr/lib/wsl``）；
- 生成参数在 Intel 卡上照常带 ``--n-gpu-layers``（不能因为架构不同退成纯 CPU）。
"""

from __future__ import annotations

import pytest

from llmpod.apps.manager.deployment.engine.llamacpp import LlamaCppAdapter
from llmpod.apps.manager.deployment.schemas import InstanceSpec, Topology
from llmpod.core.exceptions import LLMPodValidationError


def _inst(**kw):
    base = {
        "instance_id": "i1",
        "port": 8080,
        "model_path": "/data/models/qwen/qwen.gguf",
        "served_model_name": "qwen",
        "task": "generate",
        "gpu_arch": "level_zero",
        "render_nodes": ["/dev/dxg"],
    }
    base.update(kw)
    return InstanceSpec(**base)


def test_level_zero_is_declared():
    assert "level_zero" in LlamaCppAdapter.supported_gpu_archs
    # 预检/编排按 offload_gpu_archs 过滤显存池，漏了就等于「Intel 卡可用 0 GB」
    assert "level_zero" in LlamaCppAdapter.offload_gpu_archs()


def test_wsl_device_config_adds_dri_and_whole_wsl_dir():
    device = LlamaCppAdapter.build_device_config(_inst(render_nodes=["/dev/dxg"]), "level_zero")
    # 只挂 /dev/dxg 时容器里只能枚举到 NPU，/dev/dri 必须由适配器补上
    assert device.extra_devices == ["/dev/dxg:/dev/dxg:rwm", "/dev/dri:/dev/dri:rwm"]
    # 必须是整个 /usr/lib/wsl（libdxcore.so 要靠同级 drivers/ 枚举 GPU），不是只挂 lib
    assert device.driver_mounts == ["/usr/lib/wsl:/usr/lib/wsl:ro"]
    assert device.privileged is True


def test_native_linux_device_config_has_no_wsl_mount():
    device = LlamaCppAdapter.build_device_config(_inst(render_nodes=["/dev/dri/renderD128"]), "level_zero")
    assert device.extra_devices == ["/dev/dri/renderD128:/dev/dri/renderD128:rwm"]
    assert device.driver_mounts == []


def test_missing_render_node_fails_closed():
    with pytest.raises(LLMPodValidationError):
        LlamaCppAdapter.build_device_config(_inst(render_nodes=[]), "level_zero")


def test_unknown_arch_still_rejected():
    with pytest.raises(NotImplementedError):
        LlamaCppAdapter.build_device_config(_inst(), "rocm")


def test_start_args_keep_gpu_offload_on_intel():
    args = LlamaCppAdapter().generate_start_args(_inst(offload_layers=999), Topology(tp=1), {})
    assert args[args.index("--n-gpu-layers") + 1] == "999"
    assert args[args.index("--model") + 1] == "/data/models/qwen/qwen.gguf"
