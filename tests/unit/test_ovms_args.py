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
