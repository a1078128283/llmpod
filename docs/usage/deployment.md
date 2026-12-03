# LLMPod Docker 部署

[文档目录](../README.md) · [API 接入](api.md)

推荐使用安装命令：

```bash
curl -fsSL https://llmpod.ai/src/download/install.sh -o install.sh && sudo bash install.sh
```

需要自行部署时，按下面的步骤操作。在 Linux 服务器上准备好 Docker Engine 和支持 `docker compose` 命令的 Compose 插件。使用发布包中的 Compose 文件部署 PostgreSQL、Redis、管理端和 API 网关，无需克隆源码或构建镜像。

```bash
docker info >/dev/null
docker compose version
```

## CPU 架构

部署目标为 Linux x86_64（`amd64`）和 ARM64（`aarch64`）。两种架构使用相同的镜像名与版本标签，由 Docker 根据本机架构选择镜像；ARM64 部署需要所选版本已发布 `linux/arm64` 镜像，历史版本不会自动获得 ARM64 支持。不需要给 Compose 添加 `platform` 或修改标签。

节点引导脚本识别并展示 CPU 架构，镜像名和 tag 原样交给 Docker 拉取、启动，不添加架构后缀或额外检查镜像架构。离线安装使用 `docker load` 导入目标机器对应的镜像；自动升级复用本地镜像或按需拉取，并沿用新节点就绪确认及失败回滚。

推理引擎仍需支持目标 CPU 架构和实际加速卡。QEMU 的 ARM64 环境可验证安装、管理端、API 网关和 CPU 节点的启动流程；GPU/NPU 驱动与推理性能需要在真实 ARM64 设备上验证。

## Intel Arc（Level Zero / OVMS）

LLMPod 通过 Intel Level Zero + OpenCL 采集 Arc GPU，并使用 OpenVINO Model Server（OVMS）提供 OpenAI 兼容推理。该路径不依赖 inferzero，也不把 inferzero 嵌入平台。

### 节点要求

| 运行形态 | 设备节点 | 驱动库挂载 | 说明 |
| --- | --- | --- | --- |
| 原生 Linux | `/dev/dri/renderD*` | 无需额外挂载 | 需要可用的 Intel 显卡驱动、Level Zero loader 和 OpenCL runtime |
| WSL2 | `/dev/dxg` | `/usr/lib/wsl:/usr/lib/wsl:ro` | 需要 Windows 侧 Intel 显卡驱动，并在 WSL 中启用 GPU 支持 |

节点容器必须能够枚举 Intel GPU。若管理端没有显示 Arc 卡，先检查节点日志中的 Level Zero/OpenCL 枚举结果，以及对应设备节点是否存在。架构在平台中显示为 `level_zero`，型号与 Xe2/Xe3、XMX、sub-group 等能力由采集器自动上报。

### 推荐：导入 OpenVINO IR

Qwen3.6 等模型应优先转换为 OpenVINO IR 后部署。IR 目录通常包含 `openvino_model.xml`、`openvino_model.bin` 以及 tokenizer/生成配置；平台按 `openvino` 格式识别，不会把同目录的 `.bin` 误判为 PyTorch 权重。

在转换机上准备 OpenVINO 导出环境并执行：

```bash
python -m venv .venv && source .venv/bin/activate
pip install "optimum-intel[openvino]"
optimum-cli export openvino \
  --model <model-id-or-local-model-dir> \
  --weight-format int4 \
  <output-dir>
```

具体模型是否支持该导出器、是否需要 `--trust-remote-code`，以 [OpenVINO 模型准备文档](https://docs.openvino.ai/2026/openvino-workflow-generative/genai-model-preparation.html) 和对应架构说明为准。将完整输出目录放入节点的模型目录，再在管理端选择该目录、`ovms` 引擎和 `openvino/model_server:2026.5.0-gpu` 镜像。

### 可选：GGUF

OVMS 2026.5 的 GGUF frontend 仅确认支持以下模型族：

- DeepSeek-R1-Distill-Qwen 1.5B / 7B
- Qwen2.5 Instruct 1.5B / 3B / 7B
- Llama 3.1 8B Instruct
- Llama 3.2 1B / 3B Instruct

GGUF 部署必须在启动参数中提供 `--source_model <Hugging Face 仓库名>`；`--gguf_filename` 默认取模型文件名，分片模型应指向第一片。平台会拒绝未确认支持的模型族，避免下载或启动到最后一步才失败。Qwen3.6 等不在白名单内的模型请使用 OpenVINO IR，或显式使用经过验证的自定义镜像。

### MTP 与投机解码

模型目录包含 `openvino_mtp_model.xml` 时，可在启动参数中添加：

```text
--draft_model_path /data/models/<model-dir>
```

该目录必须与主模型一起挂载进容器。MTP 头的布局和兼容性以 OpenVINO/OVMS 对应版本文档为准；没有 MTP 头时不要添加此参数。

### 容器权限与多卡边界

当前 OVMS 容器使用特权模式，以便在不破坏 Manager↔Node 既有 `DeploySpec` 契约的前提下访问 Intel 渲染设备。特权容器权限较大，生产环境应限制节点访问，并在后续版本引入 `group_add` 后迁移为非特权模式。

特权模式可能让容器看到节点上的全部 Intel GPU，而不能依赖 `--device` 完成严格的多卡隔离。在当前阶段，建议每个节点只分配一张 Arc GPU；多卡节点应先验证 Level Zero 的设备可见性，再用于生产调度。

## 1. 下载配置

```bash
mkdir -p ~/llmpod && cd ~/llmpod
curl -fsSL https://llmpod.ai/src/download/latest/docker-compose.yml -o docker-compose.yml
curl -fsSL https://llmpod.ai/src/download/latest/.env.example -o .env.example
cp .env.example .env
```

`latest` 是稳定版。需要固定版本时，将两条下载地址中的 `latest` 改为 `version/<版本号>`，并在 `.env` 中把 `LLMPOD_IMAGE_TAG` 设为该版本号。

## 2. 配置 `.env`

编辑刚创建的 `.env`。至少替换模板中的 PostgreSQL、Redis 密码，并填写节点能够访问的管理端地址。

| 变量 | 用途 |
| --- | --- |
| `POSTGRES_PASSWORD`、`REDIS_PASSWORD` | 分别设置不同的强密码；不要沿用模板示例值 |
| `LLMPOD_NODE_MANAGER_IP` | 节点访问管理端的 IP 或域名；使用 HTTPS 反向代理时可填完整的 `wss://` 地址 |
| `WEBSERVER_PORT`、`PROXY_PORT` | 管理端和 API 网关端口，宿主机与容器使用相同端口；模板默认 `18080`、`18090` |
| `HOST_IP` | 对外绑定地址，默认 `0.0.0.0` |
| `MODEL_HOST_DIR` | 宿主机模型目录，默认 `/data/models`；容器内固定为 `/data/models` |
| `LLMPOD_NODE_MANAGER_IP_LAN` | 可选，节点可直连的内网地址，多个地址用逗号分隔 |
| `LLMPOD_PROXY_ADVERTISE_URL` | 可选，通过固定域名或反向代理访问 API 网关时填写完整对外地址 |
| `LLMPOD_ADMIN_USER`、`LLMPOD_ADMIN_PASSWORD` | 可选，仅首次建库时生效；留空则自动生成账号 |
| `LLMPOD_IMAGE_TAG` | 可选，管理端与 API 网关使用的镜像标签，默认 `latest`；固定版本时设为对应版本号 |
| `LLMPOD_OFFICIAL_IMAGE` | 可选，覆盖默认镜像仓库地址（含节点引导与升级默认拉取的镜像）；拉取默认仓库缓慢或使用自建镜像仓库时填写 |

先创建 `MODEL_HOST_DIR` 指向的宿主机目录，并确认容器对它有读写权限。PostgreSQL 和 Redis 默认只在 Compose 网络内使用，不需要开放宿主机端口。

## 3. 启动

在 `~/llmpod` 目录执行：

```bash
docker compose --env-file .env config --quiet
docker compose --env-file .env pull
docker compose --env-file .env up -d --no-build
docker compose --env-file .env ps
```

确认管理端、API 网关状态为 `healthy`。如果未设置管理员账号，首次启动后查看自动生成的凭据：

```bash
docker compose --env-file .env exec -T webserver cat /app/data/admin_credentials
```

启动失败时查看日志：

```bash
docker compose --env-file .env logs -f webserver proxyserver
```

## 升级

升级到 WebSocket 请求头鉴权版本时，先在现有管理端运行期间更新所有节点容器，
确认它们使用新镜像重新上线，再升级管理端。更新节点时保留原数据卷中的
`data/node_id` 和共享节点令牌；旧节点缺少请求头，遇到新管理端会在
WebSocket 握手阶段被拒绝，无法再接收自动升级提议。新节点首次登记需要安装命令中
的短期引导令牌；安装时可逐项确认或修改领取时给出的默认参数。

先备份数据库和 `.env`，再下载新版 Compose 文件与配置模板。沿用现有 `.env`，对照新模板补充新增变量；不要用模板覆盖已有密码。

```bash
cd ~/llmpod
docker compose --env-file .env exec -T postgres \
  sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' \
  > llmpod-$(date +%Y%m%d).sql
cp .env .env.backup-$(date +%Y%m%d)
cp docker-compose.yml docker-compose.yml.backup-$(date +%Y%m%d)

curl -fsSL https://llmpod.ai/src/download/latest/docker-compose.yml -o docker-compose.yml
curl -fsSL https://llmpod.ai/src/download/latest/.env.example -o .env.example
# 对照 .env.example，将新增配置项补入 .env
docker compose --env-file .env config --quiet
docker compose --env-file .env pull webserver proxyserver
docker compose --env-file .env up -d --no-build
docker compose --env-file .env ps
```

数据库迁移会随管理端启动自动执行。数据库结构升级后，不要直接换回旧版镜像。需要固定版本时，升级时同样下载该版本的两份配置文件，并把 `LLMPOD_IMAGE_TAG` 设为相同版本号。

`docker compose --env-file .env down` 会停止并删除容器，但保留 PostgreSQL、Redis、管理端的数据卷。不要在需要保留数据时使用 `down -v`；重新部署也应保留原 `.env`，使数据库密码与现有数据卷一致。

## 运维须知：多机部署的互联地址在规划时写定

多机部署的 rendezvous 地址（worker 连 head 的 `master_addr`）在调度规划时写进
各实例的配置快照，续跑与重启不重新解析。因此**变更节点 IP 后，存量多机部署需
restart 触发重规划**（或先停再启动），否则 worker 仍按旧地址连 head，表现为
worker 起不来或互相等待超时。单机部署不受影响。
