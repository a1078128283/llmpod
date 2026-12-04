# Intel NPU（AI Boost）节点与部署

> 本文只记录**已验证的事实**与据此推导的配置口径。验证范围（唯一样本、未验证型号与能力）见 [README 的「Intel Arc 与 NPU 验证范围」](../../README.md#intel-arc-与-npu-验证范围)。

实测结论（本机 WSL2 + `Intel(R) AI Boost`）：

- **KServe 分类模型**：OVMS `--target_device NPU` 能加载 ResNet50-INT8 IR 并返回推理结果（KServe v2 infer HTTP 200、`[1,1000]` FP32 输出，Top-1 与 GPU 相同）。同节点上 GPU 与 NPU 两个 OVMS 容器可同时运行、各自推理正常。
- **向量化（embedding）**：OVMS `--task embeddings --target_device NPU` 加载 `OpenVINO/Qwen3-Embedding-0.6B-int8-ov` 实测可用：`/v3/embeddings` 返回 1024 维向量、默认归一化（L2=1.0），相似句对余弦 0.80 vs 无关句对 0.31，语义判定正确。这证明"采集 → 调度 → 设备直通 → NPU 推理"链路在分类与 embedding 两类模型上都可用，**大模型文本生成的吞吐仍未知**。

Intel NPU 在这套系统里是**可选的小模型设备**：它无独立显存、算力低，适合 embedding / rerank / 常驻小模型，不适合跑大模型对话。当前唯一验证过的样本是 Panther Lake 上的 `Intel(R) AI Boost`（`0xB03E`）。

## 1. 采集器怎么看到 NPU

节点采集器（`llmpod/apps/node/collectors/gpu/intel.py`）用 Level Zero 枚举：

- `zeInit(0)` 每进程只初始化一次，GPU 与 NPU 共用这一次调用，之后按 `zeDeviceGetProperties().type` 分流：`1` = GPU、`5` = VPU/NPU。不要分别调 `zeInit(1)` 和 `zeInit(2)`——实测先到先得，先调哪个就只剩哪类设备。
- WSL2 容器中 NPU 驱动库在 `/usr/lib/wsl/lib/libze_intel_npu.so.1`，容器 ldconfig 默认不含该目录。采集器在首次 `zeInit` 前预载它（`RTLD_GLOBAL`），否则 `zeInit` 只枚举到 GPU。
- NPU 没有独立显存，`total_vram_gb` 上报 `0`，`render_node` 在 WSL 下为空（原生 Linux 有 `/dev/accel/accel0` 时上报该节点）。

节点上报后的 `Gpu` 行形如：

```
uuid=intel-npu-b03e-0  name=Intel(R) AI Boost  arch=npu  total_vram_gb=0
spec={"soc_model":"AI-Boost|dev=0xB03E|eu=6","shared_memory":true,"usable_vram_gb":13.85}
```

## 2. 容量口径（无独立显存）

NPU 的「显存」就是系统内存。上报时按 `节点内存 × 90%` 折算成 `spec.usable_vram_gb`（本机 15.39 GB → 13.85 GB），预检、账本、调度统一读这个值，不再用 `total_vram_gb=0` 判死。

由于这块容量来自节点内存，账本在预留 NPU 显存时会**同步扣减节点内存账本**：同一节点上 GPU/NPU 部署与纯 CPU 部署不会各拿一份、合计撑爆内存。这个联动只在 `arch=npu` 或 `spec.shared_memory=true` 的卡上生效；独显行为不变。

## 3. 部署 OpenVINO IR 到 NPU

引擎侧用 OVMS（`--target_device NPU`），只接受 OpenVINO IR：

1. 把模型导出为 IR（`openvino_model.xml` + `openvino_model.bin`），放到模型目录。
2. 添加模型，引擎选 **OpenVINO GenAI**（OVMS），权重格式选 `OpenVINO IR`。
3. 部署向导选 `arch=npu` 的卡；镜像目录条目 `ovms-intel-npu-2026.5.0` 对应 `openvino/model_server:2026.5.0-gpu`——**`-gpu` 标签的镜像才带 NPU 插件**（官方明确：`latest-gpu` = CPU/GPU/NPU），纯 CPU 标签不带。
4. 生成的启动参数形如：

   ```
   ovms --model_name qwen --target_device NPU --rest_port 8000 --model_path /models/qwen/openvino_model.xml --batch_size 1
   ```

   NPU 只支持静态输入/输出形状，动态形状的模型要用 `--batch_size` 或 `--shape` 固定；镜像条目已默认带 `--batch_size 1`。

**GGUF 不能用**：OVMS 的 GGUF frontend 不接 NPU 插件，提交参数与命令模板两处都会直接拦下。GGUF 模型请改用 llama.cpp 引擎跑在 Arc GPU 上，或先把权重转成 IR。

## 3.1 向量化（embedding）模型

引擎已声明支持 `embedding` 类别：部署向导里 embedding 模型可选 OpenVINO GenAI，启动参数自动带 `--task embeddings`（LLM/VLM 不带 `--task`，与已验证命令保持一致）。服务端点是 OpenAI 兼容的 `POST /v3/embeddings`（KServe ready 探针 `/v2/models/{name}/ready` 正常返回 200）。

模型要求（实测得出，都来自踩坑）：

1. **必须是含 GenAI tokenizer 的完整 IR 目录**：`openvino_model.xml` + `openvino_tokenizer.xml`（embeddings 管道用 GenAI Tokenizer，缺 tokenizer IR 启动即崩）。推荐直接用 OpenVINO 官方组织的预转换模型，如 `OpenVINO/Qwen3-Embedding-0.6B-int8-ov`。普通 HF 模型目录（只有 safetensors）不带 tokenizer IR，不能直接用。
2. **`--model_path` 传目录而不是 xml 文件**：`--task embeddings` 只接受模型目录（LLM 的单模型模式接受 xml 路径，两者不同，实测报 "Graph path is not a directory"）。适配器已按此生成参数（传 xml 路径会自动规范化为目录）。
3. **上下文长度受限**：`BAAI/bge-m3`（8192 token 上下文）在 NPU 上编译能过、推理时 Level Zero 报 `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY`；`Qwen3-Embedding-0.6B` 实测通过。短上下文（512 token）的模型更稳。
4. **NPU 编译很慢**：0.6B int8 模型从容器启动到 ready 约 5–6 分钟（图节点初始化期间日志安静属正常），健康探针要放宽超时。

与 GGUF 一样，embedding + GGUF 组合在提交参数时直接拒（GGUF frontend 只支持 text_generation）。

## 4. 设备直通

| 环境 | 采集器上报的 `render_node` | 容器设备配置 |
| --- | --- | --- |
| WSL2 | 空（无 `/dev/accel`） | 整目录挂 `/usr/lib/wsl:/usr/lib/wsl:ro`，不挂设备节点，走 Level Zero VPU；容器环境注入 `LD_LIBRARY_PATH=/usr/lib/wsl/lib`、`LD_PRELOAD=/usr/lib/wsl/lib/libze_intel_npu.so.1`（不预载时 OpenVINO 只报 CPU/GPU 两个设备，实测） |
| 原生 Linux | `/dev/accel/accel0` | 直通 `/dev/accel/accel0:/dev/accel/accel0:rwm`，`privileged=True`；不需要 WSL 库预载 |

原生 Linux 需要 `intel_vpu` 内核驱动暴露 `/dev/accel/accel0`，以及 OVMS 镜像内带 `openvino_intel_npu_plugin`。这两点在本机（WSL2）无法验证，需要真机确认。

## 5. 未验证与风险

- **未测的推理类型**：分类（ResNet, KServe v2）与 embedding（`/v3/embeddings`）已实测；LLM 文本生成 / rerank 在 NPU 上的吞吐与稳定性没有实测。
- **镜像插件**：`-gpu` 标签已验证带 NPU 插件（`libopenvino_intel_npu_compiler.so` 已加载）；其他 OVMS 版本未测。
- **其他 NPU 型号**：Core Ultra 100V / 200V 的 NPU、多 NPU 未验证；GPU+NPU 混部已验证（见上）。
- **版本**：Windows 驱动 `32.0.101.9033` + guest `libze-intel-gpu1 25.18` 之外的组合未测。
- **embedding 样本**：只验证了 `OpenVINO/Qwen3-Embedding-0.6B-int8-ov`（通过）与 `BAAI/bge-m3-int8-ov`（推理期 host 内存超限）；其他模型 / int4 精度 / rerank 任务未测。
