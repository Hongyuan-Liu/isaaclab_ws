# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上用 uv 创建环境，装好 Isaac Sim、Isaac Lab 和本例工程。命令都从工作区根目录执行。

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
| Python | 3.12 | 解释器，由 uv 按配置自动下载并放进 `.venv` | 第 3 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 3 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL、Viser 等 | 跟随 Isaac Lab | 环境与任务框架、官方任务；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练；浏览器查看器 | 第 3 步 |
| `g1_locomotion` | 0.1.0 | 本例工程：G1 资产与速度任务 | 第 3 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`。本例的安装配置引用的就是这个可选依赖，所以装哪个版本跟着 Isaac Lab 走。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 3. 安装

官方推荐用 uv 管理环境。下面三步装好环境，第 4 步说明之后怎样运行命令。

### 第 1 步：安装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装脚本把 `uv` 放到 `~/.local/bin`。重新打开终端后，用 `uv --version` 确认能找到它。

### 第 2 步：取得 Isaac Lab 源码

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

`git clone` 把官方仓库复制到当前目录下的 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。在工作区根目录执行，源码落在 `IsaacLab/`，与 `projects/` 并列，下一步的安装配置依赖这个位置。

### 第 3 步：创建环境并安装

```bash
uv sync
```

`uv sync` 读取工作区根目录的 [pyproject.toml](../../pyproject.toml)，在同一目录创建 `.venv`，并按它安装全部依赖。这份配置主要做三件事：

- 把 `projects/*` 登记为 workspace 成员，所有工程共用这一个环境；以后新增工程，在 `dependencies` 里加上它的包名即可。
- `dependencies` 写明要装什么：`isaaclab-dev[isaacsim,rsl-rl,viser,video]` 引入 Isaac Lab 核心包（来自 `IsaacLab/`，可编辑安装）、Isaac Sim、PyTorch、Warp、Newton、RSL-RL、Viser 和录制视频用的 moviepy，再加上本例工程 `g1_locomotion`。
- `[project]` 的 `requires-python` 限定 Python 3.12；`[tool.uv]` 部分指定 Isaac Lab 各个包的本地路径、PyTorch 的 CUDA 13.0 下载源和一批覆盖版本，与 Isaac Lab v3.0.0 自己的配置保持一致。

安装完成后，根目录多出 `.venv/`（环境本身，不提交 Git）和 `uv.lock`（锁定的全部依赖版本，要提交）。第一次安装要下载 PyTorch 和 Isaac Sim，本例用了约 30 分钟，`.venv` 约 25 GB，磁盘空间要留够。之后修改工程的 `pyproject.toml`（例如插件入口），下一次 `uv run` 会自动更新环境，不需要手动重装。

### 第 4 步：运行命令

装好之后，在命令前加 `uv run`，命令就在 `.venv` 里运行，不需要激活环境，例如第 3 章的 `uv run isaaclab list_envs`。如果想在当前终端里直接写 `isaaclab ...`，可以先激活环境：

```bash
source .venv/bin/activate
```

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [uv 官方文档](https://docs.astral.sh/uv/)
