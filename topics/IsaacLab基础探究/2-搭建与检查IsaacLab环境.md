# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上用 uv 创建环境，装好 Isaac Sim 和 Isaac Lab。命令都从第 2 步创建的工作目录里执行。

## 1. 服务器配置

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 LTS（x86_64），GLIBC 2.35 |
| GPU | 8 张 NVIDIA RTX 3090，每张 24 GB 显存 |
| 驱动 | 580.173.02，支持 CUDA 13.0 |
| 内存 | 376 GB |

驱动和 GPU 用 `nvidia-smi` 查看：

```bash
nvidia-smi
```

输出的第一行信息（GPU 列表较长，只摘表头）：

```text
| NVIDIA-SMI 580.173.02             Driver Version: 580.173.02     CUDA Version: 13.0     |
```

`CUDA Version: 13.0` 表示这个驱动最高能运行 CUDA 13.0 编译的程序，不表示装了 CUDA 13.0 工具包。PyTorch 的预编译包自带 CUDA 运行库，本例的 `torch 2.11.0+cu130` 是 CUDA 13.0 构建，只看驱动支持的 CUDA 版本，与系统里另装的 CUDA 工具包无关（本例服务器 `/usr/local` 下是 CUDA 12.x，不影响）。GPU 列表还显示各卡的显存占用，运行 GPU 任务前先看负载，选空闲的卡。

## 2. 要安装的软件和版本

Isaac Lab v3.0.0 决定了它依赖的其余软件版本。我们只选定 Isaac Lab 的版本，Isaac Sim、PyTorch、RSL-RL、Viser 等由安装时按它的配置装入，不用自己选。“由哪一步装入”指第 3 节的步骤。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| uv | 0.12.10 | Python 的包和环境管理工具：创建环境、解析并安装依赖、运行命令 | 第 1 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 2 步 |
| 根配置 `pyproject.toml` | 自己编写 | 声明要装什么、从哪里装 | 第 3 步 |
| Python | 3.12 | 解释器，由 uv 按配置自动下载并放进 `.venv` | 第 4 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 4 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL、Viser 等 | 跟随 Isaac Lab | 环境与任务框架、官方任务；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练；浏览器查看器 | 第 4 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`。本例的安装配置引用的就是这个可选依赖，所以装哪个版本跟着 Isaac Lab 走。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 3. 安装

官方推荐用 uv 管理环境。下面四步装好环境，第 5 步说明之后怎样运行命令。

### 第 1 步：安装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装脚本把 `uv` 放到 `~/.local/bin`。重新打开终端后，用 `uv --version` 确认能找到它。

### 第 2 步：创建工作目录并取得 Isaac Lab 源码

```bash
mkdir isaaclab_ws && cd isaaclab_ws
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

工作目录的名字自取，本教程叫 `isaaclab_ws`，后文称为工作区根目录，环境和之后的工程都放在这里，以后的命令也都从这里执行。`git clone` 把官方仓库复制到工作目录下的 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。下一步的配置里写的就是这个位置。

### 第 3 步：编写根配置 `pyproject.toml`

uv 按 `pyproject.toml` 决定装什么、从哪里装。在工作区根目录新建这个文件，内容如下：

```toml
# 工作目录根：用 uv 管理一个共享环境（本目录下的 .venv 和 uv.lock）。

[project]
name = "isaaclab-ws"
version = "0.1.0"
description = "Isaac Lab workspace: one shared uv environment."
requires-python = ">=3.12,<3.13"
# isaacsim：PhysX 物理与渲染运行时；rsl-rl：训练库；viser：浏览器查看器；video：录制视频用的 moviepy。
dependencies = [
    "isaaclab-dev[isaacsim,rsl-rl,viser,video]",
]

[tool.uv]
# 根项目只是环境的入口，不是要构建的包。
package = false
index-strategy = "unsafe-best-match"
prerelease = "allow"
environments = [
    "sys_platform == 'linux' and platform_machine == 'x86_64'",
]
# 以下覆盖版本与 Isaac Lab v3.0.0 的根 pyproject.toml 保持一致。
override-dependencies = [
    "numpy>=2",
    "mujoco~=3.12.0",
    "mujoco-warp~=3.12.0",
    "newton[sim]==1.6.1",
    "newton-usd-schemas>=0.5.0",
    "usd-exchange==3.0.1",
    "usd-optimize~=1.3.1",
    "torch==2.11.0",
    "torchvision==0.26.0",
    "fsspec>=2026.6.0",
    "packaging>=20,<27",
    "urllib3>=2.8.0",
]

[tool.uv.sources]
"isaaclab" = { path = "IsaacLab/source/isaaclab", editable = true }
"isaaclab-assets" = { path = "IsaacLab/source/isaaclab_assets", editable = true }
"isaaclab-contrib" = { path = "IsaacLab/source/isaaclab_contrib", editable = true }
"isaaclab-dev" = { path = "IsaacLab", editable = true }
"isaaclab-experimental" = { path = "IsaacLab/source/isaaclab_experimental", editable = true }
"isaaclab-mimic" = { path = "IsaacLab/source/isaaclab_mimic", editable = true }
"isaaclab-newton" = { path = "IsaacLab/source/isaaclab_newton", editable = true }
"isaaclab-ov" = { path = "IsaacLab/source/isaaclab_ov", editable = true }
"isaaclab-physx" = { path = "IsaacLab/source/isaaclab_physx", editable = true }
"isaaclab-ppisp" = { path = "IsaacLab/source/isaaclab_ppisp", editable = true }
"isaaclab-rl" = { path = "IsaacLab/source/isaaclab_rl", editable = true }
"isaaclab-tasks" = { path = "IsaacLab/source/isaaclab_tasks", editable = true }
"isaaclab-tasks-experimental" = { path = "IsaacLab/source/isaaclab_tasks_experimental", editable = true }
"isaaclab-teleop" = { path = "IsaacLab/source/isaaclab_teleop", editable = true }
"isaaclab-visualizers" = { path = "IsaacLab/source/isaaclab_visualizers", editable = true }
"omniverseclient" = { index = "pypi-public" }
"ovphysx" = { index = "pypi-public" }
"ovrtx" = { index = "pypi-public" }
"ovstage" = { index = "pypi-public" }
"torch" = { index = "pytorch-cu130" }
"torchvision" = { index = "pytorch-cu130" }

[[tool.uv.index]]
url = "https://pypi.nvidia.com"
explicit = false

[[tool.uv.index]]
name = "pypi-public"
url = "https://pypi.org/simple"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
```

逐段说明：

- **`[project]`**：一个名为 `isaaclab-ws` 的“空壳”项目，本身不构建，只负责声明依赖。`requires-python` 限定 Python 3.12。`dependencies` 写明要装什么：`isaaclab-dev[isaacsim,rsl-rl,viser,video]` 是 Isaac Lab 仓库根项目（名为 `isaaclab-dev`）的四个可选依赖，分别引入 Isaac Sim、RSL-RL、Viser 和录制视频用的 moviepy，具体版本由 `IsaacLab/pyproject.toml` 固定。以后需要别的功能（例如 `rerun` 查看器），就在方括号里加上对应名称。
- **`[tool.uv]`**：`package = false` 表示根项目只作为环境入口；`environments` 把解析范围限定在 Linux x86_64；`override-dependencies` 是一批覆盖版本，例如 Isaac Sim 6.2 钉住了旧版的 `fsspec`、`urllib3`，由它覆盖成 Isaac Lab 测试过的版本。
- **`[tool.uv.sources]`**：说明有些包不从 PyPI 取：`isaaclab` 等名字指向本地的 `IsaacLab/source/...`（可编辑安装，改源码立即生效），`isaaclab-dev` 指向 `IsaacLab/` 本身，`torch` 指向 PyTorch 的 CUDA 13.0 源。
- **`[[tool.uv.index]]`**：三个下载源，NVIDIA 的 `pypi.nvidia.com`（Isaac Sim 发布在这里）、PyPI 和 PyTorch 的 CUDA 13.0 源。

这份配置的内容都取自 Isaac Lab 仓库自己的 `IsaacLab/pyproject.toml` 里 `[tool.uv]` 部分：覆盖版本、下载源、`index-strategy`、`prerelease` 原样照搬；`sources` 的路径加上了 `IsaacLab/` 前缀（那份文件在仓库内部，写的是 `source/...`），并增加了 `isaaclab-dev` 指向仓库本身一条；官方的 `environments` 列了 Linux x86_64、Linux aarch64 和 Windows 三个平台，这里只保留 Linux x86_64。升级 Isaac Lab 版本时，对照新标签的 `IsaacLab/pyproject.toml` 更新这几部分。

### 第 4 步：创建环境并安装

```bash
uv sync
```

`uv sync` 读取上一步的 `pyproject.toml`，在同一目录创建 `.venv`，并按它安装全部依赖：Isaac Lab 核心包（来自 `IsaacLab/`）、Isaac Sim、PyTorch（CUDA 13.0 构建）、Warp、Newton、RSL-RL、Viser 和 moviepy。

安装完成后，根目录多出 `.venv/`（环境本身，不提交 Git）和 `uv.lock`（锁定的全部依赖版本，要提交）。第一次安装要下载 PyTorch 和 Isaac Sim，本例用了约 30 分钟，`.venv` 约 25 GB，磁盘空间要留够。

### 第 5 步：运行命令

装好之后，在命令前加 `uv run`，命令就在 `.venv` 里运行，不需要激活环境，例如第 3 章的 `uv run isaaclab list_envs`。如果想在当前终端里直接写 `isaaclab ...`，可以先激活环境：

```bash
source .venv/bin/activate
```

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [uv 官方文档](https://docs.astral.sh/uv/)
