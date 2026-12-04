"""OVMS 适配器测试：IR/GGUF 参数、白名单、Intel/WSL 设备直通。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llmpod.apps.manager.deployment.engine.ovms import OvmsAdapter
from llmpod.apps.manager.deployment.schemas import InstanceSpec, Topology
from llmpod.core.exceptions import LLMPodValidationError


def _inst(**kw):
    base = {"instance_id": "i1", "port": 8088, "model_path": "/models/qwen/openvino_model.xml",
            "served_model_name": "qwen", "task": "generate", "render_nodes": ["/dev/dri/renderD128"]}
    base.update(kw)
    return InstanceSpec(**base)


def test_ir_args_use_local_xml_and_gpu():
    args = OvmsAdapter().generate_start_args(_inst(), Topology(tp=1), {})
    assert args == ["--model_name", "qwen", "--target_device", "GPU", "--rest_port", "8088",
                    "--model_path", "/models/qwen/openvino_model.xml"]
    assert "--source_model" not in args


def test_ir_directory_resolves_to_xml():
    args = OvmsAdapter().generate_start_args(_inst(model_path="/models/qwen"), Topology(tp=1), {})
    assert args[args.index("--model_path") + 1] == "/models/qwen/openvino_model.xml"


def test_supported_gguf_and_mtp():
    args = OvmsAdapter().generate_start_args(
        _inst(model_path="/models/qwen/qwen2.5-3b-q4_k_m.gguf"), Topology(tp=1),
        {"source_model": "Qwen/Qwen2.5-3B-Instruct-GGUF", "enable_mtp": "true"},
    )
    assert args[args.index("--task") + 1] == "text_generation"
    assert args[args.index("--source_model") + 1] == "Qwen/Qwen2.5-3B-Instruct-GGUF"
    assert args[args.index("--model_repository_path") + 1] == "/models/qwen"
    assert args[args.index("--gguf_filename") + 1] == "qwen2.5-3b-q4_k_m.gguf"
    assert "--draft_model_path" in args


def test_assemble_args_consumes_page_extra_args():
    """页面参数芯片写入 extra_args，系统层生成与三层合并都必须消费它。"""
    entry = SimpleNamespace(engine_version="2026.5.0", params={})
    params = {"extra_args": [
        "--source_model", "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "--gguf_filename", "qwen2.5-3b-instruct-q4_k_m.gguf",
    ]}
    args = OvmsAdapter().assemble_args(
        _inst(model_path="/models/qwen/qwen2.5-3b-q4_k_m.gguf"), Topology(tp=1), entry, params,
    )
    assert args[args.index("--source_model") + 1] == "Qwen/Qwen2.5-3B-Instruct-GGUF"
    assert args[args.index("--gguf_filename") + 1] == "qwen2.5-3b-instruct-q4_k_m.gguf"
    assert args.count("--source_model") == 1
    assert args.count("--gguf_filename") == 1


@pytest.mark.parametrize("source", [
    "meta-llama/Llama-3.1-8B-Instruct-GGUF",
    "bartowski/Meta-Llama-3.2-3B-Instruct-GGUF",
])
def test_documented_llama_gguf_families(source):
    args = OvmsAdapter().generate_start_args(
        _inst(model_path="/models/llama/model.gguf"), Topology(tp=1), {"source_model": source},
    )
    assert args[args.index("--source_model") + 1] == source


@pytest.mark.parametrize("params", [{}, {"source_model": "Qwen/Qwen3.6-35B-A3B-GGUF"}])
def test_gguf_unsupported_fails_before_deployment(params):
    with pytest.raises(LLMPodValidationError):
        OvmsAdapter().generate_start_args(
            _inst(model_path="/models/qwen.gguf"), Topology(tp=1), params,
        )


def test_native_linux_device():
    device = OvmsAdapter.build_device_config(_inst(), "level_zero")
    assert device.gpus is None
    assert device.extra_devices == ["/dev/dri/renderD128:/dev/dri/renderD128:rwm"]
    assert device.driver_mounts == []


def test_wsl_device_and_driver_mount():
    device = OvmsAdapter.build_device_config(_inst(render_nodes=["/dev/dxg"]), "level_zero")
    # WSL 既要 GPU-PV 转发通道，也要 Level Zero UMD 打开的 DRM render 节点。
    assert device.extra_devices == ["/dev/dxg:/dev/dxg:rwm", "/dev/dri:/dev/dri:rwm"]
    assert device.driver_mounts == ["/usr/lib/wsl:/usr/lib/wsl:ro"]


def test_wsl_device_does_not_duplicate_render_dir():
    device = OvmsAdapter.build_device_config(
        _inst(render_nodes=["/dev/dxg", "/dev/dri"]), "level_zero",
    )
    assert device.extra_devices == ["/dev/dxg:/dev/dxg:rwm", "/dev/dri:/dev/dri:rwm"]


def test_missing_or_invalid_render_node_fails_closed():
    for nodes in (None, ["/dev/kfd"]):
        with pytest.raises(LLMPodValidationError):
            OvmsAdapter.build_device_config(_inst(render_nodes=nodes), "level_zero")


def test_health_checks_model_list_not_only_process():
    path, predicate = OvmsAdapter.health_check()
    assert path == "/v1/models"
    assert predicate(type("R", (), {"status_code": 200})())
    assert not predicate(type("R", (), {"status_code": 503})())


# ---- Intel NPU（AI Boost）----


def test_npu_ir_args_use_target_device_npu():
    args = OvmsAdapter().generate_start_args(
        _inst(gpu_arch="npu", render_nodes=None), Topology(tp=1), {},
    )
    assert args == ["--model_name", "qwen", "--target_device", "NPU", "--rest_port", "8088",
                    "--model_path", "/models/qwen/openvino_model.xml"]


def test_npu_rejects_gguf_in_start_args():
    with pytest.raises(LLMPodValidationError, match="NPU"):
        OvmsAdapter().generate_start_args(
            _inst(gpu_arch="npu", model_path="/models/qwen/model.gguf"), Topology(tp=1),
            {"source_model": "Qwen/Qwen2.5-3B-Instruct-GGUF"},
        )


def test_npu_rejects_gguf_in_command_template():
    rendered = "ovms --model_name qwen --target_device NPU --model_path /models/qwen/model.gguf"
    with pytest.raises(LLMPodValidationError, match="NPU"):
        OvmsAdapter().command_run_argv(rendered, "npu")


def test_npu_rejects_wrong_target_device_in_template():
    rendered = "ovms --model_name qwen --target_device GPU --model_path /models/qwen/openvino_model.xml"
    with pytest.raises(LLMPodValidationError, match="target_device"):
        OvmsAdapter().command_run_argv(rendered, "npu")


def test_npu_wsl_device_mounts_wsl_dir():
    """WSL2 无 /dev/accel：NPU 走 Level Zero VPU，整目录挂 /usr/lib/wsl。"""
    device = OvmsAdapter.build_device_config(_inst(gpu_arch="npu", render_nodes=None), "npu")
    assert device.extra_devices == []
    assert device.driver_mounts == ["/usr/lib/wsl:/usr/lib/wsl:ro"]
    assert device.privileged is True


def test_npu_native_device_passes_accel():
    """原生 Linux：采集器上报 /dev/accel/accel0，按它直通。"""
    device = OvmsAdapter.build_device_config(
        _inst(gpu_arch="npu", render_nodes=["/dev/accel/accel0"]), "npu",
    )
    assert device.extra_devices == ["/dev/accel/accel0:/dev/accel/accel0:rwm"]
    assert device.driver_mounts == []
    assert device.privileged is True


def test_npu_rejects_non_accel_render_node():
    with pytest.raises(LLMPodValidationError, match="NPU"):
        OvmsAdapter.build_device_config(
            _inst(gpu_arch="npu", render_nodes=["/dev/dri/renderD128"]), "npu",
        )


def test_npu_wsl_env_preloads_npu_driver():
    """WSL2 的 NPU 需预载 libze_intel_npu.so.1，否则 OpenVINO 只见 CPU/GPU。"""
    from llmpod.apps.manager.deployment.schemas import EngineConfig

    env = OvmsAdapter.build_env(
        _inst(gpu_arch="npu", render_nodes=None), Topology(tp=1), EngineConfig(),
    )
    assert env["LD_PRELOAD"] == "/usr/lib/wsl/lib/libze_intel_npu.so.1"
    assert env["LD_LIBRARY_PATH"] == "/usr/lib/wsl/lib"


def test_npu_native_env_does_not_preload_wsl_driver():
    from llmpod.apps.manager.deployment.schemas import EngineConfig

    env = OvmsAdapter.build_env(
        _inst(gpu_arch="npu", render_nodes=["/dev/accel/accel0"]), Topology(tp=1), EngineConfig(),
    )
    assert "LD_PRELOAD" not in env


# ---- embedding 类别（OVMS --task embeddings）----


def test_embedding_task_mapping():
    """model_type ↔ task 双向映射同源：编排器 inst.task 据此落盘。"""
    assert OvmsAdapter.task_for("embedding") == "embeddings"
    assert OvmsAdapter.category_for_task("embeddings") == "embedding"
    assert OvmsAdapter.task_for("llm") == "generate"
    assert "embedding" in [str(c) for c in OvmsAdapter.supported_categories]


def test_ir_embedding_args_add_task_embeddings():
    """embeddings 的 --model_path 是**目录**（OVMS 限制：--task embeddings 只接受目录，
    与 LLM 单模型模式接受 xml 文件路径不同）。"""
    args = OvmsAdapter().generate_start_args(
        _inst(task="embeddings"), Topology(tp=1), {},
    )
    assert args[args.index("--task") + 1] == "embeddings"
    assert args[args.index("--target_device") + 1] == "GPU"
    assert args[args.index("--model_path") + 1] == "/models/qwen"


def test_ir_embedding_xml_path_normalized_to_dir():
    args = OvmsAdapter().generate_start_args(
        _inst(task="embeddings", model_path="/models/deep/openvino_model.xml"), Topology(tp=1), {},
    )
    assert args[args.index("--model_path") + 1] == "/models/deep"
    assert "--task" in args


def test_npu_embedding_args_target_npu():
    """NPU + IR embedding 是合法组合：--target_device NPU + --task embeddings。"""
    args = OvmsAdapter().generate_start_args(
        _inst(task="embeddings", gpu_arch="npu", render_nodes=None), Topology(tp=1), {},
    )
    assert args[args.index("--target_device") + 1] == "NPU"
    assert args[args.index("--task") + 1] == "embeddings"


def test_llm_ir_args_have_no_task_flag():
    """LLM IR 的启动命令不带 --task（与真机验证过的形态一致，默认 generative）。"""
    args = OvmsAdapter().generate_start_args(_inst(), Topology(tp=1), {})
    assert "--task" not in args


def test_gguf_embedding_rejected():
    with pytest.raises(LLMPodValidationError, match="embedding"):
        OvmsAdapter().generate_start_args(
            _inst(task="embeddings", model_path="/models/qwen/qwen2.5-3b-q4_k_m.gguf"),
            Topology(tp=1),
            {"source_model": "Qwen/Qwen2.5-3B-Instruct-GGUF"},
        )
