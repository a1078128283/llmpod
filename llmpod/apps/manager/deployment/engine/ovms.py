"""OpenVINO Model Server 引擎适配器（Intel GPU / Level Zero）。

推理由 OVMS 完成，不依赖 inferzero。默认部署本地 OpenVINO IR；GGUF 是显式
opt-in 路径，仅接受 OVMS 官方文档列出的模型族，避免把不支持的权重下载到
启动阶段才失败。

设备配置通过 ``render_node`` 区分原生 Linux（/dev/dri/renderD*）与 WSL2
（/dev/dxg + /usr/lib/wsl）。WSL 路径来自 OVMS 官方 accelerator 文档。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any, ClassVar

from llmpod.apps.manager.deployment.engine.base import (
    EngineAdapter,
    ParamSuggestion,
    StartArgs,
    intel_device_config,
    intel_npu_device_config,
    merge_start_args,
)
from llmpod.apps.manager.deployment.command import command_argv
from llmpod.apps.manager.deployment.schemas import DeviceConfig, EngineConfig, InstanceSpec, Topology
from llmpod.config.enums import ModelType
from llmpod.core.exceptions import LLMPodValidationError

# https://docs.openvino.ai/2026/model-server/ovms_demos_gguf.html
# 精确匹配模型名与尺寸；允许任意 Hugging Face 仓库组织和可选的 Meta- 前缀，
# 以兼容官方仓库与常见 GGUF 镜像仓库，但不凭猜测放行新架构。
_GGUF_SOURCE_PATTERNS = (
    re.compile(r"^[^/]+/DeepSeek-R1-Distill-Qwen-(?:1\.5B|7B)(?:-GGUF)?$", re.IGNORECASE),
    re.compile(r"^[^/]+/Qwen2\.5-(?:1\.5B|3B|7B)-Instruct(?:-GGUF)?$", re.IGNORECASE),
    re.compile(r"^[^/]+/(?:Meta-)?Llama-3\.1-8B-Instruct(?:-GGUF)?$", re.IGNORECASE),
    re.compile(r"^[^/]+/(?:Meta-)?Llama-3\.2-(?:1B|3B)-Instruct(?:-GGUF)?$", re.IGNORECASE),
)


def _engine_param(params: dict, key: str, flag: str) -> str:
    """读取引擎参数；优先顶层字段，再读页面参数芯片写入的 ``extra_args``。"""
    value = str((params or {}).get(key) or "").strip()
    if value:
        return value
    parsed = StartArgs.parse(list((params or {}).get("extra_args") or []))
    return str(parsed.flags.get(flag) or "").strip()


def _source_model(params: dict) -> str:
    """读取并校验 GGUF 来源仓库。

    Args:
        params: 用户引擎参数。

    Returns:
        官方 GGUF frontend 已覆盖的 Hugging Face 仓库名。

    Raises:
        LLMPodValidationError: 未提供来源或模型族不在白名单。
    """
    source = _engine_param(params, "source_model", "--source_model")
    if not source:
        raise LLMPodValidationError(
            "OVMS 的 GGUF 模式必须提供 --source_model（Hugging Face 仓库名）；"
            "本地 OpenVINO IR 模式无需此参数"
        )
    if not any(pattern.fullmatch(source) for pattern in _GGUF_SOURCE_PATTERNS):
        raise LLMPodValidationError(
            f"OVMS 2026.5 GGUF frontend 尚未确认支持 {source!r}。"
            "支持 Qwen2.5、DeepSeek-R1-Distill-Qwen、Llama-3.1/3.2 的指定尺寸；"
            "Qwen3.6 等模型请先导出 OpenVINO IR，或显式使用兼容的自定义镜像"
        )
    return source


def _ir_model_path(model_path: str) -> str:
    """把模型目录规范化为 XML 路径；拒绝不存在的本地 IR 形态。"""
    path = PurePosixPath(model_path)
    if path.suffix.lower() == ".xml":
        return str(path)
    if path.name == "openvino_model.xml":
        return str(path)
    return str(path / "openvino_model.xml")


def _ir_model_dir(model_path: str) -> str:
    """embeddings 任务的 --model_path 形态：模型**目录**（OVMS 限制）。

    实测 `--task embeddings` 只接受目录（LLM 的单模型模式接受 xml 文件路径，两者不同）；
    GenAI tokenizer/detokenizer IR 与权重 XML 同目录，指向目录即一起解析。
    """
    path = PurePosixPath(model_path)
    directory = path.parent if path.suffix.lower() == ".xml" else path
    if directory.name == "openvino_model.xml":
        directory = directory.parent
    return str(directory)


class OvmsAdapter(EngineAdapter):
    """OVMS 适配器：本地 IR + 白名单 GGUF，Intel GPU 单卡。"""

    # 面向用户的展示名。严格说引擎实现是 OVMS（启动命令 `/ovms/bin/ovms`、参数都是
    # 它的 CLI），"OpenVINO GenAI" 是它内部承担 LLM/VLM 推理的后端库（启动日志里的
    # `OpenVINO GenAI backend 2026.5.0`）。UI 上用后者——"OVMS" 这个缩写对不熟悉
    # Intel 生态的人没有信息量，而 "Ovms"（capitalize 的结果）更是看不懂。
    display_name = "OpenVINO GenAI"
    supported_formats: ClassVar[list[str]] = ["openvino", "gguf"]
    # supported_formats 里有 gguf，但那条路是白名单制（见 _GGUF_SOURCE_PATTERNS）：
    # 必须从 Hugging Face 拉（OVMS 的 GGUF frontend 要仓库里的 tokenizer 元数据，裸 .gguf
    # 没有），且只覆盖 4 个模型族。不写出来，用户会以为任意 GGUF 都能用，选完点部署才被拒。
    format_notes: ClassVar[dict[str, str]] = {
        "gguf": (
            "仅支持白名单模型族（DeepSeek-R1-Distill-Qwen 1.5B/7B、Qwen2.5 1.5B/3B/7B-Instruct、"
            "Llama-3.1-8B、Llama-3.2 1B/3B），且必须填 Hugging Face 仓库名而不是本地文件；"
            "其它 GGUF 请先导出 OpenVINO IR，或改用 llama.cpp"
        ),
    }
    supported_gpu_archs: ClassVar[list[str]] = ["level_zero", "npu"]
    # GGUF frontend 走 GPU 计算；NPU 后端只接 OpenVINO IR，别让 GGUF 模型把 NPU 算成可用卡。
    arch_formats: ClassVar[dict[str, list[str]]] = {"npu": ["openvino"]}
    # OVMS 2026.5 起 VLM 走同一条 text_generation 管道（OpenAI chat/completions 收
    # image_url / video），分类上就是 multimodal，声明 LLM 单类别会把 VLM 判成不支持。
    # 注意：这里放开的是「引擎能力」，模型本身还得是 OVMS 能加载的 IR（或白名单 GGUF）。
    supported_categories: ClassVar[list[ModelType]] = [ModelType.LLM, ModelType.MULTIMODAL, ModelType.EMBEDDING]
    supported_operations: ClassVar[list[str]] = ["chat.completions", "embeddings"]
    # model_type → OVMS task 词表：embedding 类别走 --task embeddings（OVMS 2025.4+ 支持，
    # 2026.5 实测 --help 收录）。GGUF frontend 只接 text_generation，embedding + GGUF 在
    # generate_start_args 里拦。
    type_to_task: ClassVar[dict[str, str]] = {"embedding": "embeddings"}
    supported_parallel: ClassVar[list[str]] = []
    supported_protocols: ClassVar[list[str]] = ["openai"]
    default_protocol = "openai"
    supports_multinode = False
    tp_splits_by_heads = False
    supported_features: ClassVar[list[str]] = ["speculative"]
    single_node_arch_labels: ClassVar[dict[str, str]] = {
        "level_zero": "Intel Arc (Level Zero)",
        "npu": "Intel NPU (AI Boost)",
    }
    deployable = True
    protected_flags: ClassVar[list[str]] = [
        "--model_name", "--model_path", "--model_repository_path",
        "--target_device", "--rest_port", "--task",
    ]
    command_placeholder_flags: ClassVar[dict[str, str]] = {
        "--model_path": "{model_path}",
        "--model_name": "{served_model_name}",
        "--rest_port": "{port}",
    }
    command_prefix: ClassVar[list[str]] = ["ovms"]
    entrypoint = None
    default_port = 8000
    default_network_mode = "host"
    param_suggestions: ClassVar[list[ParamSuggestion]] = [
        ParamSuggestion(name="--source_model", hint="GGUF 模式的 Hugging Face 来源仓库（IR 模式留空）"),
        ParamSuggestion(name="--gguf_filename", hint="GGUF 文件名；分片模型只填第一片"),
        ParamSuggestion(name="--draft_model_path", hint="可选：包含 openvino_mtp_model.xml 的 MTP 头目录"),
    ]

    @classmethod
    def build_device_config(cls, instance: InstanceSpec, gpu_arch: str) -> DeviceConfig:
        """Intel 设备直通：GPU 走 render 节点，NPU 走 accel/Level Zero VPU。

        设备/挂载口径的实测结论（/dev/dxg + /dev/dri 两个都要、``/usr/lib/wsl`` 必须
        整目录挂）写在 base 里的公共实现，两个引擎共用一份，避免改一处漏一处。
        """
        if gpu_arch == "level_zero":
            return intel_device_config(instance)
        if gpu_arch == "npu":
            return intel_npu_device_config(instance)
        raise NotImplementedError(f"OVMS 不支持的软件栈：{gpu_arch}")

    @classmethod
    def build_env(cls, instance: InstanceSpec, topology: Topology, engine_config: EngineConfig,
                  health_timeout_s: int = 600) -> dict:
        """GGUF 导出/服务只使用已挂载模型，禁止 Hugging Face 隐式回源。

        WSL2 的 NPU：guest 里没有 /dev/accel，OpenVINO 靠 Level Zero VPU 找 AI Boost，
        但 OVMS 镜像的 ldconfig 不含 /usr/lib/wsl/lib。实测必须预载
        ``libze_intel_npu.so.1``，否则 OpenVINO 只报 CPU/GPU 两个设备。原生 Linux 走
        /dev/accel（render_nodes 非空），不需要也不该预载 WSL 库。
        """
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if str(getattr(instance, "gpu_arch", "") or "").lower() == "npu" and not (instance.render_nodes or []):
            env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib"
            env["LD_PRELOAD"] = "/usr/lib/wsl/lib/libze_intel_npu.so.1"
        return env

    @classmethod
    def health_check(cls) -> tuple[str, Callable[[Any], bool]]:
        """OVMS 的模型列表端点同时验证 REST 服务与模型加载状态。"""
        return "/v1/models", lambda response: getattr(response, "status_code", 0) == 200

    def command_run_argv(self, rendered: str, arch: str) -> tuple[list[str] | None, list[str]]:
        """拦掉「把 GGUF 当 IR 塞进 --model_path」的命令模板。

        前端把预检回显的整条命令当可编辑模板回传，模板一旦是旧版本（或手改成
        ``--model_path xxx.gguf``），OVMS 会把它当 IR 单模型打开，容器起 6 秒就
        ``Invalid model file`` 退出——报错离原因很远，所以在提交时直接拦。
        """
        try:
            parsed = StartArgs.parse(command_argv(rendered))
        except Exception:  # 解析失败交给父类按 shell 形态处理
            return super().command_run_argv(rendered, arch)
        model_path = str(parsed.flags.get("--model_path") or "")
        target = str(parsed.flags.get("--target_device") or "").upper()
        if str(arch).lower() == "npu" or target == "NPU":
            if model_path.lower().endswith(".gguf") or "--source_model" in parsed.flags:
                raise LLMPodValidationError(
                    "Intel NPU 只支持 OpenVINO IR，不能部署 GGUF / --source_model 模型。"
                    "请把权重导出为 IR 后再提交"
                )
            if target and target != "NPU":
                raise LLMPodValidationError(f"NPU 部署的 --target_device 必须是 NPU，收到 {target}")
        if model_path.lower().endswith(".gguf"):
            raise LLMPodValidationError(
                "OVMS 的 --model_path 只接受 OpenVINO IR 的 .xml（或含 openvino_model.xml 的目录），"
                "不能直接指向 GGUF 文件。本地 GGUF 请改用 llama.cpp 引擎"
                "（Intel 卡选 arch=level_zero 的 server-intel 镜像），"
                "或把权重转成 OpenVINO IR 后再用 OVMS。"
            )
        return super().command_run_argv(rendered, arch)

    def assemble_args(self, instance: InstanceSpec, topology: Topology, image_entry,
                      engine_params: dict) -> list[str]:
        """GGUF 的 source_model 来自用户参数，系统参数生成必须看到同一份参数。

        基类先用空 ``engine_params`` 生成系统层，适用于参数完全由结构字段决定的引擎；
        OVMS 的 GGUF 模式需要用户提供 ``--source_model``，因此覆盖此入口，避免预检阶段
        在用户参数合并前就误报“缺少来源仓库”。
        """
        engine_version = image_entry.engine_version if image_entry else None
        system = self.generate_start_args(instance, topology, engine_params or {}, engine_version=engine_version)
        image_args = (image_entry.params.get("args") if image_entry else []) or []
        user_args = list((engine_params or {}).get("extra_args") or [])
        return merge_start_args(image_args, system, user_args, set(self.protected_flags))

    def generate_start_args(self, instance: InstanceSpec, topology: Topology, engine_params: dict,
                            *, engine_version: str | None = None) -> list[str]:
        """构造 OVMS argv；IR 与 GGUF 使用两套互斥参数。"""
        if not instance.model_path:
            raise LLMPodValidationError("OVMS 缺少模型路径")
        port = int(instance.port or self.default_port)
        served = instance.served_model_name or PurePosixPath(instance.model_path).name
        gguf = str(instance.model_path).lower().endswith(".gguf")
        # NPU 只吃 OpenVINO IR，且 target_device 必须是 NPU；OVMS 的 GGUF frontend
        # 不接 NPU 插件，所以 NPU + GGUF 在提交参数和命令模板两处都直接拦。
        arch = str(getattr(instance, "gpu_arch", "") or "").lower()
        npu = arch == "npu"
        if npu and gguf:
            raise LLMPodValidationError(
                "Intel NPU（AI Boost）只能通过 OpenVINO IR 部署（--target_device NPU），"
                "不支持 GGUF 权重。请先把模型导出为 IR，或改用 llama.cpp 引擎"
            )
        target = "NPU" if npu else "GPU"
        args = ["--model_name", str(served), "--target_device", target, "--rest_port", str(port)]
        # 类别 → task：instance.task 由编排器按 adapter.task_for(model_type) 落盘
        # （embedding → "embeddings"）。IR 的 LLM/VLM 不显式传 --task（默认 generative，
        # 与已真机验证的启动命令保持一致）；embeddings 必须显式声明。
        embeddings = str(instance.task or "").lower() == "embeddings"
        if gguf:
            if embeddings:
                raise LLMPodValidationError(
                    "OVMS 的 GGUF frontend 只支持 text_generation，不能部署向量化（embedding）模型；"
                    "请使用 OpenVINO IR 的 embedding 模型"
                )
            params = engine_params or {}
            source = _source_model(params)
            filename = _engine_param(params, "gguf_filename", "--gguf_filename") or PurePosixPath(instance.model_path).name
            if not filename.lower().endswith(".gguf"):
                raise LLMPodValidationError("OVMS gguf_filename 必须是 .gguf 文件名")
            repository = str(PurePosixPath(instance.model_path).parent)
            args += ["--model_repository_path", repository, "--task", "text_generation",
                     "--source_model", source, "--gguf_filename", filename]
            if str(params.get("enable_mtp", "false")).lower() in {"1", "true", "yes"}:
                args += ["--draft_model_path", repository]
        else:
            # embeddings 只接受模型目录（见 _ir_model_dir）；LLM/VLM 沿用已验证的 xml 形态
            args += ["--model_path", _ir_model_dir(instance.model_path) if embeddings else _ir_model_path(instance.model_path)]
            if embeddings:
                args += ["--task", "embeddings"]
        return args
