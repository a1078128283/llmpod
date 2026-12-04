# WSL2 / Docker 下检测 Intel Arc

本文以当前机器只有 **WSL2 + Docker** 为前提，目标是让 llmpod 的 Intel 采集器
识别 Arc B390 / B580 / Xe2 / Xe3。原生 DRM 路径放在文末备查。

> 本文的结论只在 **Intel Arc B390 + WSL2 + Ubuntu 24.04 + Windows 驱动
> `32.0.101.9033`** 这一套环境上验证过，显卡样本仅此一种。其他型号、其他驱动/
> 运行时版本、原生 Linux 节点均未验证，详见 [README 的「Intel Arc 与 NPU 验证范围」](../../README.md#intel-arc-与-npu-验证范围)。

## 1. WSL2 前置条件（当前机器的关键项）

WSL2 里没有 Linux 内核 GPU 驱动：Windows 宿主驱动持有 GPU，通过 `/dev/dxg`
把 GPU 暴露给 guest；guest 只装 Intel 用户态计算运行库（UMD）。

Intel 官方文档对 WSL2 的要求：

- Windows 宿主驱动：Intel 的 WSL2 验证基线是 `101.9030`，本机 `32.0.101.9033` 已满足
- Core Ultra Mobile Series 3 / Arc B390 在 WSL2 验证硬件列表内
- WSL 本身保持最新；驱动变更后执行 `wsl --shutdown`
- guest 必须装 **Intel 官方仓库**的计算运行时（`libze-intel-gpu1 >= 25.18`、
  `libze1 >= 1.18`）；Ubuntu 24.04 自带的 23.43 不支持 Xe3
- guest 当前用户必须在 `render` 组（`/dev/dri/renderD128` 是 `root:render 660`）

```bash
# 加 Intel 官方 GPU 仓库（完整命令见第 8 节）
sudo apt-get install -y \
  libze-intel-gpu1 libze1 intel-opencl-icd intel-ocloc libigdgmm12 \
  ocl-icd-libopencl1 clinfo
sudo usermod -aG render,video "$USER"
```

验证判据是 **`zeInit(1)`（GPU-only）**，不是 `clinfo`：

```bash
python3 -c "import ctypes; print(hex(ctypes.CDLL('libze_loader.so.1').zeInit(1)))"   # 期望 0x0
```

注意两点：

- `zeInit` 在同一进程里只初始化一次，先调 `zeInit(0)` 再调 `zeInit(1)` 返回的是
  首次结果，**不能**作为 GPU 判据；必须单独进程只调 `zeInit(1)`。
- `clinfo` 输出 0 platforms 只表示 guest 没配 OpenCL ICD，不影响 Level Zero /
  OpenVINO GPU 插件，不能作为 GPU 是否可用的依据。

## 附录：原生 DRM 路径（仅备查，非本机方案）

采集器不是只读 PCI 表，它要同时拿到三层信息：

1. 内核 DRM 设备：`/dev/dri/card*` 与 `/dev/dri/renderD*`
2. Intel 用户态计算运行库：Level Zero loader/GPU UMD、OpenCL ICD
3. 可读的设备权限：节点进程对 `/dev/dri/renderD*` 有读写权限

三层缺一层，采集器只能降级到 sysfs，拿到型号和显存，拿不到驱动版本、XMX、
sub-group 等能力字段。

## 内核与固件

Arc B390 属于 Panther Lake / Xe3，需要较新的 `xe` 内核驱动与 `linux-firmware`。
先确认系统用的是 `xe`，不是老的 `i915`：

```bash
uname -r
for d in /sys/class/drm/card*/device; do
  [ -d "$d" ] || continue
  echo "$d vendor=$(cat "$d/vendor") device=$(cat "$d/device") driver=$(basename "$(readlink -f "$d/driver")")"
done
```

期望看到：

```text
vendor=0x8086
driver=xe
```

如果显示 `i915`，或 `dmesg` 里有 Xe3 固件加载失败，先升级内核与
`linux-firmware`，或改用自带新内核的发行版。Ubuntu 24.04 默认内核通常不够新，
不要指望只装用户态运行库就能支持 B390。

## 3. Intel 用户态运行库

Ubuntu 24.04 仓库里的 `intel-opencl-icd` / `libze-intel-gpu1` 是 2024 年的
23.43 版本，不支持 Xe3。用 **Intel 官方 GPU 仓库**（`libze-intel-gpu1 >= 25.18`）：

```bash
wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | \
  sudo gpg --yes --dearmor -o /usr/share/keyrings/intel-graphics.gpg
echo "deb [arch=amd64,i386 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
https://repositories.intel.com/gpu/ubuntu noble unified" | \
  sudo tee /etc/apt/sources.list.d/intel-gpu-noble.list
sudo apt-get update
sudo apt-get install -y \
  intel-opencl-icd \
  libze-intel-gpu1 \
  libze1 \
  libze-dev \
  intel-ocloc \
  ocl-icd-libopencl1 \
  clinfo
```

注意 `ppa:kobuk-team/intel-graphics` 的 `26.40`（`libze_intel_gpu.so.1.18.40196`、
loader `1.34`）在本机 WSL 下 `clinfo` 只出 `Number of platforms 0`，
容器内同样起不来，因此统一用官方仓库的 `25.18`，与宿主版本保持一致。

安装后确认文件存在：

```bash
ls -l /usr/lib/x86_64-linux-gnu/libze_loader.so.1
ls -l /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1
ls -l /etc/OpenCL/vendors/intel.icd
```

## 4. 设备权限

```bash
ls -l /dev/dri
sudo usermod -aG render,video "$USER"
```

重新登录后确认：

```bash
id
test -r /dev/dri/renderD128 && test -w /dev/dri/renderD128 && echo render-ok
```

节点进程如果以容器方式运行，通常由 root 或 `--device /dev/dri` 解决权限；
如果以普通用户原生运行，必须加入 `render` 组。

## 5. 运行时验证

```bash
python3 - <<'PY'
import ctypes
z = ctypes.CDLL("libze_loader.so.1")
print("zeInit(GPU) =", hex(z.zeInit(1)))   # 期望 0x0
PY
clinfo -l   # 可选；guest 未装 OpenCL ICD 时为空属正常
```

`zeInit(1)` 返回 `0` 即通过。若失败，先查：

```bash
sudo dmesg | grep -Ei 'xe|i915|firmware|gpu' | tail -50
ls -l /dev/dri
```

`clinfo` 正常但 llmpod 仍不识别时，直接调用采集器：

```bash
cd /path/to/llmpod-git
uv sync --extra node
uv run python - <<'PY'
from llmpod.apps.node.collectors.gpu.intel import IntelCollector

collector = IntelCollector()
print("available:", collector.probe_available())
for gpu in collector.collect():
    print(gpu.model_dump_json(indent=2))
PY
```

正常结果应类似：

```json
{
  "vendor": "intel",
  "arch": "level_zero",
  "name": "Intel(R) Arc(TM) B390 GPU",
  "soc_model": "Xe3|xmx=1|sg8=0|b2d=1|tpe=8|eus=96|igpu=1",
  "render_node": "/dev/dri/renderD128",
  "driver_version": "...",
  "total_vram_gb": 16.0
}
```

关键字段：

- `arch` 必须是 `level_zero`
- `soc_model` 里应有 `Xe3`、`xmx=1`、`sg8=0`
- `render_node`：WSL2 下是 `/dev/dxg`，原生 Linux 下是 `/dev/dri/renderD*`，不能为空

## 6. 让 llmpod 节点运行在 Linux 上

推荐先以原生进程运行节点，采集器直接使用宿主机的 Level Zero/OpenCL，
不存在容器缺库或 glibc 不兼容的问题：

```bash
cd /path/to/llmpod-git
uv sync --extra node

export LLMPOD_NODE_MANAGER_URL="ws://<manager-ip>:8080/ws/node"
export LLMPOD_NODE_CLUSTER_ID="1"
export LLMPOD_NODE_NAME="arc-b390"
export LLMPOD_NODE_ADVERTISE_IP="<本机-LAN-IP>"
export LLMPOD_MODEL_STORE_DIR="/data/models"
# 首次注册用 bootstrap token；已注册节点用 node_token
export LLMPOD_NODE_BOOTSTRAP_TOKEN="<manager 签发>"
# export LLMPOD_NODE_TOKEN="<已有节点 token>"

uv run python -m llmpod node
```

节点进程需要访问 Docker socket 才能创建推理容器：

```bash
sudo usermod -aG docker "$USER"
```

重新登录后以普通用户运行即可；不要把 Docker socket 暴露给不受信任的用户。

## 7. Docker 节点方式的限制

llmpod 官方 node 镜像基于 Debian slim，**不自带** Intel Level Zero/OpenCL
运行库。用 `--privileged` 启动时，容器能看到 `/dev/dri`，采集器会降级到 sysfs：

- 能识别 Arc 型号、`arch=level_zero`、显存、render_node
- 拿不到驱动版本、XMX、sub-group 等运行时能力

如果要在容器内拿到完整字段，仓库已提供 `docker/Dockerfile.ubuntu-intel`：
它基于 Ubuntu 24.04，从 **Intel 官方 GPU 仓库**安装计算运行时并**固定版本**，
而不是把宿主机的 `libze*` 直接挂进 Debian 容器（两套 glibc 版本不同，容易加载失败）。

版本选择有实测依据（见 `Dockerfile` 的 `INTEL_COMPUTE_VERSION` 注释）：

- `25.18.33578.15` 是首个带 `xe3_core` 的可用版本，覆盖 Arc B390 / Panther Lake
- kobuk-team PPA 的 `26.40` 在两台机器上都只出 `Number of platforms 0`（OpenCL 起不来），
  因此不用它；版本要与宿主保持一致，避免「宿主能跑、容器不能」的错位

```bash
cd /path/to/llmpod-git
docker build -f docker/Dockerfile.ubuntu-intel \
  -t llmpod/node-ubuntu-intel:local .
```

原生 Linux 节点启动时要显式直通 `/dev/dri`：

```bash
docker run -d \
  --name llmpod-node \
  --privileged \
  --network host \
  --device /dev/dri \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v llmpod-node-data:/app/data \
  -v /data/models:/data/models \
  -e LLMPOD_NODE_MANAGER_URL="ws://<manager-ip>:8080/ws/node" \
  -e LLMPOD_NODE_CLUSTER_ID="1" \
  -e LLMPOD_NODE_TOKEN="<token>" \
  llmpod/node-ubuntu-intel:local node
```

WSL2 节点要**同时**直通 `/dev/dxg` 与 `/dev/dri`：前者是 GPU-PV 转发通道，
后者是 Level Zero UMD 实际打开的 DRM render 节点。只挂 `/dev/dxg` 时
`zeInit(1)` 返回 `UNINITIALIZED`，容器内只能枚举到 NPU。
`/dev/dri/card0` 属于 faux_driver、不参与显卡识别，但 `renderD*` 是必需的。

```bash
docker run -d \
  --name llmpod-node \
  --privileged \
  --network host \
  --device /dev/dxg:/dev/dxg \
  --device /dev/dri:/dev/dri \
  -v /usr/lib/wsl:/usr/lib/wsl:ro \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v llmpod-node-data:/app/data \
  -v /data/models:/data/models \
  -e LLMPOD_NODE_MANAGER_URL="ws://<manager-ip>:8080/ws/node" \
  -e LLMPOD_NODE_CLUSTER_ID="1" \
  -e LLMPOD_NODE_TOKEN="<token>" \
  llmpod/node-ubuntu-intel:local node
```

非特权的容器方式至少需要：

```bash
docker run -d \
  --name llmpod-node \
  --network host \
  --device /dev/dri \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v llmpod-node-data:/app/data \
  -v /data/models:/data/models \
  -e LLMPOD_NODE_MANAGER_URL="ws://<manager-ip>:8080/ws/node" \
  -e LLMPOD_NODE_CLUSTER_ID="1" \
  -e LLMPOD_NODE_TOKEN="<token>" \
  docker.cnb.cool/btpanel/llmpod:latest node
```

注意：当前 `scripts/addnode_template.sh` 只显式处理 NVIDIA、Ascend、AMD；
Intel 机器会因为脚本统一的 `--privileged` 而拿到设备节点，但没有 Intel
分支的日志与能力提示。生产环境建议补一个 `0x8086` 检测分支，显式追加
`--device /dev/dri` 并输出 `DEVICE_SUMMARY=Intel Arc`。

## 8. WSL2 GPU 可用性的两个前提（实测）

判据只有一个：**单独进程调用 `zeInit(1)` 必须返回 `0`**。

```bash
python3 -c "import ctypes; print(hex(ctypes.CDLL('libze_loader.so.1').zeInit(1)))"
```

本机从失败到通过遇到两个独立障碍，**两个都必须满足**：

| # | 前提 | 失败表现 | 检查方式 |
|---|---|---|---|
| 1 | 用户属于 `render` 组 | `open('/dev/dri/renderD128')` → `PermissionError 13` | `id`、`ls -l /dev/dri/renderD128` |
| 2 | guest UMD >= 25.18（含 `xe3_core`） | `zeInit(1)` → `0x78000001`，`zeDriverGet=0` | `readlink /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1` |

### 前提 1：render 组权限

```text
crw-rw---- 1 root render 226, 128 /dev/dri/renderD128
crw-rw-rw- 1 root root   10, 258 /dev/dxg      <- 666，所以 NPU 一直能被枚举
```

`/dev/dxg` 谁都能读写，NPU 因此一直可用；Intel GPU 的 UMD 要打开
`renderD*`，节点是 `root:render 660`，不在组里就打不开。

```bash
sudo usermod -aG render,video "$USER"
# 退出 WSL 重进（或 PowerShell 执行 wsl --shutdown）
id          # 应出现 render
```

### 前提 2：UMD 版本 >= 25.18

Ubuntu 24.04 自带的 `libze-intel-gpu1` 是 `23.43.27642`（2024-04-17），
早于 Panther Lake 发布，设备表里没有 B390，加载后 `zeDriverGet` 返回 0。
必须换 Intel 官方 GPU 仓库的版本：

```bash
wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | \
  sudo gpg --yes --dearmor -o /usr/share/keyrings/intel-graphics.gpg
echo "deb [arch=amd64,i386 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
https://repositories.intel.com/gpu/ubuntu noble unified" | \
  sudo tee /etc/apt/sources.list.d/intel-gpu-noble.list
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libze-intel-gpu1 libze1 intel-opencl-icd intel-ocloc libigdgmm12 \
  ocl-icd-libopencl1 clinfo
```

本机升级后的实际版本：

```text
libze_intel_gpu.so.1 -> libze_intel_gpu.so.1.6.33578    (25.18, 2025-06-27)
libze_loader.so.1    -> libze_loader.so.1.21.9          (Level Zero 1.21.9)
```

通过后的输出：

```text
zeInit(GPU)=0x00000000  drivers=1
clinfo: Platform #0: Intel(R) OpenCL Graphics
        Device #0: Intel(R) Graphics [0xb080]
```

`0xb080` 就是 Arc B390。回滚旧版本：

```bash
sudo apt install --allow-downgrades \
  libze-intel-gpu1=23.43.27642.40-1ubuntu3 \
  libze1=1.16.1-1build1 \
  intel-opencl-icd=23.43.27642.40-1ubuntu3
```

### 容器侧

容器必须同时满足三项：

```bash
--device /dev/dxg --device /dev/dri \
-v /usr/lib/wsl:/usr/lib/wsl:ro \
--group-add render
```

- `/dev/dxg` 是 GPU-PV 转发通道，`/dev/dri/renderD*` 是 UMD 打开的节点，
  缺一个都只能枚举到 NPU
- **必须挂载整个 `/usr/lib/wsl`，不能只挂 `lib`**：`libdxcore.so` 要去同级的
  `drivers/` 枚举 GPU（该目录下是 `acpi.inf_amd64_*` 这类 Windows 驱动映射）。
  实测只挂 `lib` 时 `zeInit(1)` 返回 `0x78000001`、`clinfo` 报 0 platforms；
  改成挂整个目录后立刻变成 `zeInit=0` 并列出 `[0xb080]`
- 用 `--privileged` 的容器不需要 `--group-add render`，但两个设备节点和上面的
  挂载仍然必须给

### 关于 `zeInit` 的坑

`zeInit` 在一个进程里只初始化一次，之后重复调用返回首次结果。先调
`zeInit(0)` 再调 `zeInit(1)` 会拿到 `0x0` 的假象（实际只初始化了 NPU）。
任何探针脚本都必须 **单独进程、只调 `zeInit(1)`**。

### Windows 驱动版本与错误 1000

Intel `compute-runtime` 26.44 的质量表标注 Panther Lake 的 WSL 支持为 **Yes**，
且测试所用宿主驱动是 **`101.9030`**。本机 `32.0.101.9033` 已高于该基线，
**不需要升级到 9175**，也不需要 DDU。

驱动安装报「错误代码 1000」是 IDSA 与 Windows Update 的回滚循环
（Intel 文章 000101584），与本问题无关。桌面脚本
`Run-Fix-Intel-Driver-Error1000.cmd` / `Run-Restore-Intel-Driver-Policy.cmd`
只作为以后确实需要升级驱动时的备用手段；若已经运行过修复脚本，建议用恢复
脚本把 `SearchOrderConfig` 与三个 Intel 服务的启动类型改回原值。

## 9. 常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `clinfo` 显示 0 platforms | guest 没装 OpenCL ICD | 不算故障；用 `zeInit(1)` 判断 GPU，或装 `intel-opencl-icd` |
| WSL 内 `zeInit(1)` 返回 `0x78000001` | ①不在 `render` 组 ②UMD 低于 25.18 ③容器没挂 `/dev/dri` | 逐项查：`id`、`readlink /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1`、设备直通 |
| `/sys/class/drm/card0/device/vendor` 为空 | 是 WSL 的 faux_driver，不是真显卡 | 正常；识别用 `renderD*`，不要用 `card0` |
| `driver=i915` | 内核太旧，未启用 `xe` | 升级内核/固件 |
| `probe_available()` 为 False | WSL 缺 `/dev/dxg`；原生 Linux 缺 `/dev/dri` 或权限不足 | 检查设备直通与 `render` 组 |
| `render_node` 为空 | 只看 `card*`，没有 `renderD*` | 检查内核 DRM 节点 |
| 采集到卡但部署失败 | 推理镜像里没有 Intel 用户态运行时 | `llamacpp` 用 `ghcr.io/ggml-org/llama.cpp:server-intel`；`ovms` 用 `openvino/model_server:*-gpu` |

## 10. Intel 卡上的两条推理路径

| 引擎 | 权重格式 | 适用 | 限制 |
|---|---|---|---|
| `llamacpp`（`arch=level_zero`） | **GGUF 原生** | 任意 GGUF，含 MoE、VLM（带 `mmproj`） | SYCL 版 llama-server；MTP 需配 draft 模型走 speculative |
| `ovms`（`arch=level_zero`） | OpenVINO IR 优先 | 官方 `*-ov` IR 模型 | **GGUF 只放行白名单几族**（Qwen2.5 / DeepSeek-R1-Distill / Llama-3.x）；其它族必须 `optimum-cli` 转 IR |

判断口诀：**手上是 GGUF 就走 llama.cpp；手上有 IR（或愿意转）就走 OVMS。**

OVMS 2026.5 的发布说明里，LLM 推理已全面支持 MTP（含前缀缓存与并发），
VLM 端点也能收视频输入，所以「MTP 只有 inferzero 能跑」这个前提只在 GGUF 上成立。

两个引擎的设备直通是同一份实现（`engine/base.py::intel_device_config`）：
`--device /dev/dxg --device /dev/dri` + `-v /usr/lib/wsl:/usr/lib/wsl:ro` + 特权，
WSL2 上缺任何一项都会退回「只看到 NPU」。

## 11. iGPU 的共享内存上限（大模型跑不动时先看这里）

Arc B390 是核显，**它没有独立显存，所谓「显存」就是 Windows 物理内存**。这带来两个后果：

**1. `device memory` 的读数会骗人。** Level Zero 报的是宿主共享内存总量
（本机 25.36 GiB），容器/WSL 里看到的是同一个数字，但实际能不能分配出来取决于
**Windows 当前可用的物理内存**。模型权重超过这个值，引擎会在第一个 GEMM 上报
`device lost`，看起来像驱动崩溃，实际是分配失败。

**2. WSL VM 内存越大，GPU 能拿到的越少。** 两者抢同一块物理内存：

| 物理内存 31.5 GB | Windows 可用 | 结果 |
|---|---|---|
| WSL 默认（`memory` 未设，约 15 GB） | 约 4.5 GB | 12.4 GiB 的 9B 模型加载即 `device lost` |
| `memory=8GB` | 约 19 GB | 9B 可跑；20.3 GiB 的 35B 仍不够（20.3+8+5 > 31.5） |

所以想在大模型上跑容器，`~/.wslconfig` 要给 WSL **更少**内存，不是更多：

```ini
[wsl2]
memory=8GB
```

改完必须 `wsl --shutdown` 才生效。**估算公式**：
`模型权重 GiB + WSL 内存 + Windows 系统开销(约 5 GB) ≤ 物理内存`。

本机实测结论：**35B-A3B 这类 20 GiB 以上的模型在 32 GB 机器的 WSL/容器里跑不了**，
只能走 Windows 原生推理（如 inferzero）；容器路线适用于 9B 及以下。

另注：`llmpod` 的预检按 `total_vram_gb` 判断装得下，而 iGPU 的这个值来自宿主共享内存，
所以预检绿灯不代表容器里真能分配——部署后 OOM/`device lost` 时回到本节查。

