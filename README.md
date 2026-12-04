<div align="center">

# LLMPod

**开源的私有化大模型推理基础设施**

把自建算力变成可调用、可管理、可计量的模型 API。

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue)](LICENSE)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)](docs/usage/deployment.md)
[![QQ 交流群：836253774](https://img.shields.io/badge/QQ交流群-836253774-12B7F5)](https://qm.qq.com/q/o9aWnbPMnS)

[官网](https://llmpod.ai/) · [产品预览](#产品预览) · [功能特性](#功能特性) · [快速开始](#快速开始) · [文档](#文档) · [QQ 交流群](https://qm.qq.com/q/o9aWnbPMnS)

</div>

LLMPod 帮助个人、团队和企业将自有算力上的模型交付为可用的推理服务。从接入服务器、导入模型，到部署、在线调试、发布 API，再到管理租户、配额和消费记录，都可以在同一个平台完成。

**让模型跑起来，让业务接得上，让资源和用量看得清。**

<p align="center">
  <a href="docs/images/readme/cluster-topology.webp">
    <img src="docs/images/readme/cluster-topology.webp" alt="LLMPod 集群资源拓扑：两个在线节点、GPU 与运行中的模型部署及推理引擎" width="1440" />
  </a>
</p>
<p align="center"><sub>从集群、节点和 GPU，到模型部署与推理引擎，统一查看资源与服务的关联。</sub></p>

## 适用场景

| 你想做什么 | LLMPod 可以提供什么 |
| --- | --- |
| 搭建私有模型服务 | 在自有服务器上部署模型，为内部助手、智能体和业务系统提供统一 API |
| 为知识库应用提供模型能力 | 部署对话、Embedding 和 Rerank 模型，为应用提供生成、向量化与重排序接口 |
| 多个团队共享模型与算力 | 集中管理计算资源，按租户区分成员、模型访问范围、调用配额和消费记录 |
| 统一管理自建与外部模型 | 将本地推理服务和已有外部模型端点发布到同一网关，统一接入和观察调用情况 |

## 产品预览

从选择算力、发布服务，到在线验证与调用计量，在同一个平台完成。点击图片查看完整界面。

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/images/readme/model-deployment.webp"><img src="docs/images/readme/model-deployment.webp" alt="部署向导中的 GPU 显存评估、占用状态与算力选择" width="720" /></a>
      <p><strong>可视化部署</strong><br />评估显存需求，选择计算节点与 GPU。</p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/readme/model-publishing.webp"><img src="docs/images/readme/model-publishing.webp" alt="已发布模型的上游绑定、协议、权重与优先级" width="720" /></a>
      <p><strong>统一模型发布</strong><br />管理服务别名、上游绑定与路由配置。</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/images/readme/playground.webp"><img src="docs/images/readme/playground.webp" alt="Playground 在线调试中本地模型返回的真实中文回答" width="720" /></a>
      <p><strong>在线调试</strong><br />直接在浏览器中验证模型的实际响应。</p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/readme/request-metering.webp"><img src="docs/images/readme/request-metering.webp" alt="真实调用的计量详情：输入与输出 Token、响应耗时和请求明细" width="720" /></a>
      <p><strong>调用计量与追踪</strong><br />查看 Token 用量、响应耗时与请求明细。</p>
    </td>
  </tr>
</table>

## 功能特性

### 集群与算力管理

把多台服务器的计算资源放到同一视图中，了解哪些设备可用、资源被哪些模型占用。

- **节点接入**：通过管理端生成接入命令，统一管理集群与计算节点，查看在线状态和资源信息；接入命令内置 NVIDIA 驱动检测与安装引导、Docker 环境检查。支持 ARM64（aarch64）节点接入。
- **节点运维**：管理端可对节点容器下发版本升级（落后节点在列表中标记，可一键升级）；离线报废的节点支持连同其上部署一并强制移除。
- **设备监控**：支持 NVIDIA GPU、Ascend NPU、Intel Arc GPU 与 Intel NPU（AI Boost）探测与监控，查看显存、利用率、温度等设备指标，以及节点 CPU、内存和磁盘状态。Intel Arc 通过 Level Zero + OpenCL 识别架构与推理能力，原生 Linux 与 WSL2 均可作为节点。
- **资源拓扑**：展示集群、节点、设备与模型部署之间的关系，结合资源占用选择部署位置。

### 模型导入与部署

从模型文件到可调用服务，提供可视化的部署流程和状态追踪。

- **模型来源**：支持从 Hugging Face、ModelScope 或本地文件导入模型，也可直接引用节点磁盘上已有的模型目录；提供模型信息探测、文件检查、大文件分片上传和节点分发，并可查看与清理各节点上的模型副本。
- **部署预检**：根据模型和现有资源评估显存需求与兼容性，推荐引擎、镜像和部署配置，支持自动选卡或手动指定资源；也可以使用自定义镜像与完整启动命令模板。
- **生命周期管理**：管理模型版本、部署实例与副本，执行启动、停止和重新启动，查看部署进度与容器日志。
- **多副本与扩缩容**：为同一模型运行多个服务副本；各副本配置一致的 GPU 部署可在线手动调整副本数，并预览可用资源与扩容上限。

### 多引擎与多种硬件

根据模型格式和现有设备选择推理引擎，在同一套管理流程下运行不同模型。

| 推理引擎 | 支持的设备 | 部署能力 |
| --- | --- | --- |
| vLLM | NVIDIA GPU、Ascend NPU | 单机部署；NVIDIA 环境支持多机部署 |
| SGLang | NVIDIA GPU | 单机及多机部署 |
| llama.cpp | NVIDIA GPU、Intel Arc GPU、CPU | GGUF 模型的单机 GPU 或纯 CPU 推理 |
| OpenVINO GenAI | Intel Arc GPU（Level Zero）、Intel NPU（AI Boost） | 由 OVMS 承载的 OpenVINO IR 推理；GGUF 支持 OVMS 官方列出的模型族，单机部署 |
| MindIE | Ascend NPU（310P 系列） | 昇腾官方推理引擎，对话模型的单机部署 |

支持单机多卡部署，提供按引擎、硬件架构和版本选择的推理镜像目录。跨机部署会校验各节点 CPU 架构一致，避免在 amd64 与 arm64 混编的集群中分发不兼容的实例。具体可用的模型、并行方式及设备组合取决于所选镜像、驱动和运行环境。Intel Arc 的节点准备、OpenVINO IR 导出与 OVMS 部署见[部署指南](docs/usage/deployment.md#intel-arclevel-zero--ovms)，Intel NPU 的节点准备与 IR 部署见 [Intel NPU 使用说明](docs/usage/intel-npu.md)；验证过的环境、硬件样本与已知限制见[Intel Arc 与 NPU 验证范围](#intel-arc-与-npu-验证范围)。

### 统一 API 网关与服务发布

通过一个入口调用自建模型和外部模型服务，让业务应用使用统一的模型名称与访问凭据。

- **协议接入**：提供 OpenAI Chat Completions、Embeddings、模型列表，以及 Anthropic Messages、Token 计数和 Rerank 接口，支持对话流式响应。
- **模型发布**：使用模型别名对外提供服务，管理发布、下架及上游绑定；部署就绪后自动创建对应发布路由。
- **多端点路由**：同一模型别名可绑定多个服务端点，支持优先级、权重分流、会话亲和及可配置的失败切换；外部端点支持连通性测试与批量登记。
- **统一鉴权**：通过 API Key 控制调用权限，记录请求流向和调用结果，便于接入现有 SDK 与业务应用。

### 多租户、配额与用量计费

让不同团队共用平台，同时分别管理访问权限、调用额度和调用成本。

- **团队与权限**：提供平台管理端和租户工作台，管理租户成员与角色权限，按租户隔离 API Key 和调用数据。
- **模型访问范围**：按租户配置模型访问限制，并进一步限定每个 API Key 可调用的模型。
- **精细配额**：支持每分钟请求数（RPM）、每分钟 Token 数（TPM）、总 Token、按模型 Token 配额，以及 Key 预算和有效期。
- **计量与定价**：统计输入、输出与缓存命中 Token，支持相应定价、租户余额、消费明细和用量查询，方便核算各团队的调用开销。

### 在线调试与模型验证

模型发布后，可以直接在浏览器中验证对话效果，再接入实际业务。

- **对话调试**：内置 Playground，支持多轮对话、流式输出，以及系统提示词、采样参数和输出长度调整。
- **模型切换**：选择已发布的对话模型测试效果；租户可使用自己的 API Key 验证实际访问权限和调用情况。
- **推理展示**：展示模型返回的回答与思考内容；具备视觉能力的模型可进行图文输入测试，具体能力取决于模型与引擎。

## Intel Arc 与 NPU 验证范围

> **Intel 支持只在一套环境上验证过，硬件样本只有 Intel Arc B390 核显和同芯片的 Intel NPU（AI Boost）。** 下表中没有出现的显卡型号、驱动版本、发行版和部署方式**均未验证**，行为未知，不承诺可用。

### 唯一验证环境

| 项 | 验证值 |
| --- | --- |
| 设备 | 红米 BookPro 2026 14 英寸，只有核显 |
| 显卡 | Intel Arc B390（Panther Lake / Xe3-LPG，96 EU，device ID `0xB080`） |
| 显存 | Level Zero 上报 25.36 GiB，是 Windows 物理内存共享，不是独立显存 |
| 宿主 | Windows 11 `26300`；WSL `3.0.5.0`，内核 `6.18.58.1-1-microsoft-standard-WSL2` |
| 发行版 | Ubuntu 24.04.5 LTS |
| Windows 驱动 | `32.0.101.9033`（Intel 的 WSL2 验证基线是 `101.9030`） |
| guest 计算栈 | Intel 官方 GPU 仓库：`libze-intel-gpu1 25.18.33578.15`、`libze1 1.21.9`、`intel-opencl-icd 25.18.33578` |
| 容器 | Docker 29.8.2；节点镜像由 `docker/Dockerfile.ubuntu-intel` 构建，运行时版本与宿主一致 |

GPU 是否可用的判据是**单独进程只调用 `zeInit(1)` 返回 `0`**，不是 `clinfo` 有没有平台：

```bash
python3 -c "import ctypes; print(hex(ctypes.CDLL('libze_loader.so.1').zeInit(1)))"   # 期望 0x0
```

### 已验证的能力

- **采集**：宿主与节点容器内都能枚举到 B390，上报 `arch=level_zero`、`soc_model` 含 `Xe3`、`xmx=1`、`sg8=0`、`eus=96`、`total_vram_gb=25.36`（共享堆，平台按 13.85 GB 记账）、`driver_version=25.18.33578`，WSL 下 `render_node=/dev/dxg`
- **调度**：节点注册与卡名上报、部署预检的架构并集与显存/内存池计算、引擎与镜像目录下发
- **展示**：前端引擎（OpenVINO GenAI、llama.cpp）与 Intel / Level Zero 卡型展示
- **容器直通**：同时直通 `/dev/dxg` 与 `/dev/dri`、挂载整个 `/usr/lib/wsl` 后 `zeInit(1)=0`；只挂 `/usr/lib/wsl/lib` 会退到 `0x78000001`
- **NPU**：WSL2 下可枚举 `Intel(R) AI Boost`（`0xB03E`，Level Zero `type=5`），节点上报 `arch=npu`、**无独立显存**；OVMS `--target_device NPU` 加载 ResNet50-INT8 IR 并返回推理结果，与 GPU 混部同时运行正常（详见下方 [Intel NPU](#intel-npuai-boost)）
- **旁证**：同一套 Level Zero 栈上实测 INT8 121 TOPS（XMX，约为纸面 122.88 TOPS 的 98%），说明硬件与运行时本身正常

### 未验证（视为未知）

- **其他显卡**：Arc B580、Arc A 系列独显、Core Ultra 100V / 200V（Xe2）、其他 Xe3 型号，以及多卡、多节点、异构集群
- **原生 Linux 节点**：`xe` 内核 + `/dev/dri/renderD*` 这条路径只在代码和文档里写过，没有在真机上跑过
- **端到端推理**：Intel 上的分类模型 IR 推理（ResNet50-INT8，NPU 与 GPU）已实测；**LLM 对话的 token 输出未实测**——OVMS 的 GGUF 白名单外模型会被提前拦下（需转 OpenVINO IR），`server-intel` 的文本生成结果也还没有证据
- **版本组合**：kobuk PPA 的 `26.40` UMD 在 WSL 下 OpenCL 起不来（已实测失败）；Windows 驱动高于 `9033`、guest 运行时高于 `25.18` 的组合未测
- **大模型**：WSL 内可分配内存不足，35B 级（22.66 GB 权重）放不下，容器路线只适合 9B 及以下

### 环境限制

写这部分代码、或在别的机器上复现时，必须满足下面这些前提，否则采集器只会降级到 sysfs，拿不到驱动版本、XMX、sub-group 等字段：

- **目标系统必须是 Linux**：原生 Linux，或 WSL2 的 Linux guest。节点进程本身不跑 Windows，Windows 只提供宿主驱动
- **WSL2 不能用内核驱动判断 GPU**：guest 没有 `i915` / `xe`，GPU 由 Windows 驱动持有并经 `/dev/dxg` 转发；`/dev/dri/card0` 是 faux_driver，但 `renderD*` 是 UMD 真正打开的节点，必须一起给它
- **guest 运行时必须 >= 25.18**（含 `xe3_core`，`libze1 >= 1.18`）：Ubuntu 24.04 自带的 `23.43` 早于 Panther Lake，设备表里没有 B390
- **权限**：`/dev/dri/renderD*` 是 `root:render 660`，普通用户要在 `render` 组；容器要么 `--group-add render`，要么 privileged
- **容器镜像必须自带 Intel 运行时**：官方 Debian slim 节点镜像不带，容器内只能走 sysfs 降级；需要完整字段就用 `docker/Dockerfile.ubuntu-intel`
- **WSL 容器要挂整个 `/usr/lib/wsl`**：该目录同时含 `lib/` 与 `drivers/`，只挂 `lib/` 时 `libdxcore.so` 找不到驱动映射，枚举不到 GPU
- **显存语义**：核显的「显存」是共享内存，`total_vram_gb` 上报的是 Windows 物理内存总量；平台按 `min(共享堆, 节点内存 × 90%)` 折算成可分配容量（本机 25.36 → 13.85 GB），预检、账本、调度统一用这个值。它仍是估算，预检通过不等于一定装得下
- **代码约束**：`DeploySpec` 目前 `extra=forbid`，设备直通通过 `privileged=True` 加 `driver_mounts` 表达，新增设备不要往 `extra` 里塞字段

### Intel NPU（AI Boost）

同一套 Level Zero 栈上验证了 NPU 的**枚举与推理**：`zeInit(0)` 下能列出 `Intel(R) AI Boost`（`type=5`、device ID `0xB03E`、6 EU）；OVMS `--target_device NPU` 能加载 ResNet50-INT8 IR 并返回推理结果。这是这台机器上唯一验证过的 NPU 样本，其余型号（如 Core Ultra 200V 的 NPU）**未验证**。

| 项 | 结论 |
| --- | --- |
| 采集 | 节点上报 `arch=npu`、`soc_model` 含 `AI-Boost` / `dev=0xB03E` / `eu=6`、`total_vram_gb=0`；与 GPU 共用一次 `zeInit(0)`，按 `device.type` 分流（1=GPU、5=NPU），不依赖采集器注册顺序 |
| 容量 | 无独立显存，按节点内存 × 90% 折算（本机 15.39 → 13.85 GB）；显存预留同步扣节点内存账本，避免与 CPU 部署双记 |
| 部署 | OVMS 可用 `--target_device NPU` 部署 OpenVINO IR（镜像 `openvino/model_server:2026.5.0-gpu`，`-gpu` 标签才带 NPU 插件）；GGUF 会被拦下 |
| 设备路径 | WSL2 无 `/dev/accel`，走 Level Zero VPU，容器整目录挂 `/usr/lib/wsl` 并预载 `libze_intel_npu.so.1`；原生 Linux 需 `intel_vpu` 内核驱动暴露 `/dev/accel/accel0` 并直通 |
| 推理实测 | ResNet50-INT8 IR 在 NPU 上加载成功（日志 `Loading model ... with target device: NPU`、`Plugin config for device: NPU`、NPU 编译器库已加载），KServe v2 infer 返回 HTTP 200 / `[1,1000]` FP32；与 GPU 上的同一模型 Top-1 一致（均为 499） |
| 向量化实测 | OVMS `--task embeddings --target_device NPU` 加载 `OpenVINO/Qwen3-Embedding-0.6B-int8-ov` 成功：`/v3/embeddings` 返回 1024 维归一化向量（相似句 cos 0.80 vs 无关句 0.31）；`bge-m3`（8192 上下文）推理期报 Level Zero host 内存超限——短上下文小模型可用，长上下文不行 |
| 混部实测 | NPU 与 GPU 两个 OVMS 容器同时运行、各自推理均返回 200，未互相抢占 |
| 未验证 | 大模型 / LLM 文本生成在 NPU 上的吞吐、rerank 任务、其他 NPU 型号、原生 Linux `/dev/accel` 路径 |

> WSL2 下 NPU 的驱动库在 `/usr/lib/wsl/lib/libze_intel_npu.so.1`，容器 ldconfig 不含该目录，采集器会在首次 `zeInit` 前预载它；镜像/运行时版本不同这一步可能失效。

NPU 节点准备、容量口径、OVMS IR 部署与设备直通见 [Intel NPU 使用说明](docs/usage/intel-npu.md)。

详细排障步骤、驱动与运行时安装见 [WSL2 / Docker 下检测 Intel Arc](docs/usage/intel-arc-linux.md)。

## 快速开始

### 1. 安装平台

在目标 Linux 服务器上运行官方安装脚本，并按提示完成安装与初始化：

```bash
curl -fsSL https://llmpod.ai/src/download/install.sh -o install.sh && sudo bash install.sh
```

### 2. 接入算力并部署模型

1. 登录平台管理端，创建或选择集群。
2. 在节点管理中生成接入命令，在目标计算节点上执行，确认节点上线。
3. 从 Hugging Face、ModelScope 或本地文件导入模型，或直接引用节点上已有的模型目录，选择适配的推理镜像和计算资源，创建部署。
4. 等待实例就绪，确认自动创建的模型路由、发布别名和可用状态。
5. 创建租户并登录租户工作台，生成 API Key，按需设置模型访问范围与配额。调用计费模型时，需确保租户余额充足。

管理端负责平台配置，推理请求发送到独立的 API 网关。使用仓库中的 [Docker 配置模板](docker/.env.example) 时，管理端默认端口为 `18080`，API 网关为 `18090`；实际地址以部署配置为准。

## 文档

完整文档见[文档目录](docs/README.md)，包含部署指南、API 接入与后端开发环境。

## 交流反馈

欢迎加入 QQ 交流群，交流安装部署、模型适配和使用经验，也欢迎反馈问题、提出功能建议。

**QQ 交流群：836253774** · [点击加入交流群](https://qm.qq.com/q/o9aWnbPMnS)

## 参与贡献

欢迎提交问题、改进文档或贡献代码。

- **反馈问题**：提供版本、部署方式、复现步骤及相关日志；涉及模型部署时，附上设备、驱动与推理镜像信息。提交前请移除日志中的 API Key、密码及其他敏感数据。
- **提出功能建议**：说明使用场景、遇到的问题和期望行为；较大的变更建议先通过 Issue 讨论。
- **提交代码**：参考[开发与技术指南](docs/development/README.md)，围绕一个明确的问题修改，补充必要的测试和文档，运行相关检查，并在合并请求中说明变更与验证结果。

## 许可证

本项目采用 [GNU Affero General Public License v3.0（AGPL-3.0-only）](LICENSE)。第三方依赖、推理引擎、模型文件及其他外部组件遵循各自的许可条款。
