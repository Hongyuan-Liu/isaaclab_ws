# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上用 uv 搭好 Isaac Lab 的运行环境，并检查它能正常工作。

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

## 2. 环境怎么组织

官方推荐的做法是：**Isaac Lab 源码只提供框架和命令，你自己的代码放进一个独立的 uv 工程，每个工程有自己的环境。** 这个工程用 `isaaclab --new` 生成，里面的 `pyproject.toml` 把 Isaac Lab 当作一个依赖，以本地路径、可编辑方式引用 `IsaacLab/` 源码。工程目录里有三样东西：

| 文件或目录 | 作用 |
| --- | --- |
| `pyproject.toml` | 声明这个工程要什么：依赖哪些包、怎样找到 Isaac Lab 源码、任务怎样注册 |
| `uv.lock` | 把每个包的确切版本锁定下来 |
| `.venv/` | 这个工程自己的虚拟环境 |

加新依赖就是改 `pyproject.toml`（用 `uv add`），环境和锁文件跟着更新，所以不存在“后装的包被冲掉”的问题。官方生成器把这种工程标为 “External (recommended)”，安装文档也把 uv 路线标为 recommended。

一个工程一个环境听起来占空间，实际不是：uv 把包缓存在全局目录里，安装时用硬链接，不复制文件。本例在同一块磁盘上再建一个带 Isaac Sim 的环境，只用了 15 秒，环境独占的磁盘约 0.04 GB（环境里的约 25 GB 文件都和缓存共用同一份数据）。**前提是 uv 缓存（默认 `~/.cache/uv`）和工程在同一个文件系统上**，否则 uv 退回成复制，每个环境都是完整的 25 GB。

## 3. 要安装的软件和版本

Isaac Lab v3.0.0 决定了它依赖的其余软件版本。我们只选定 Isaac Lab 的版本，其余都由 uv 按它的 `pyproject.toml` 解析、并记进工程的 `uv.lock`，不用自己选。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| uv | 0.12.10 | Python 的包和环境管理工具：创建环境、解析并安装依赖 | 第 1 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 2 步 |
| Python | 3.12 | 解释器，由 uv 自动下载 | 第 5 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 5 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL 等 | 跟随 Isaac Lab | 环境与任务框架；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练 | 第 5 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 4. 安装

下面六步从空目录开始，得到一个能运行 Isaac Lab 任务的工程环境。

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

工作目录的名字自取，本教程叫 `isaaclab_ws`，后文称为工作区根目录，Isaac Lab 源码和你的工程都放在这里。`git clone` 把官方仓库复制到 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。

### 第 3 步：生成你的工程

```bash
cd IsaacLab
uv run --locked isaaclab --new --non_interactive \
    --project_path .. --name my_project --author "你的名字"
cd ../my_project
```

`isaaclab --new` 是 Isaac Lab 自带的工程生成器。`uv run` 会先在 `IsaacLab/` 里为它建一个只含核心依赖的 `.venv`（不含 Isaac Sim，只用来运行生成器，几秒到几分钟，取决于缓存），然后执行命令：

| 选项 | 含义 |
| --- | --- |
| `--locked` | 严格按 Isaac Lab 自带的 `uv.lock` 安装，不改写它 |
| `--non_interactive` | 不进入交互提问，用命令行参数生成 |
| `--project_path ..` | 工程的父目录，这里是工作区根目录，不要放进 `IsaacLab/` 里 |
| `--name my_project` | 工程名，必须是合法的 Python 包名 |
| `--author` | 作者，写入 `pyproject.toml` 和许可证 |

不带 `--non_interactive` 时（`uv run isaaclab --new`），生成器逐项提问：工程类型选 External、初始内容、任务族和机器人名、工作流、RL 库等。这里没有写出的选项取默认值：Cartpole 示例、Manager-based 单智能体工作流、RSL-RL 和 PPO。生成的工程里有一个可直接运行的示例任务，任务 ID 是 `MyProject-Balance-Cartpole`。

### 第 4 步：把 Isaac Sim 加进工程依赖

生成的工程默认只依赖 Isaac Lab 和 RSL-RL，不装 Isaac Sim（默认走 Newton 物理后端）。本教程用 Isaac Sim 的 PhysX 引擎，所以打开 `my_project/pyproject.toml`，把 `dependencies` 里的 Isaac Lab 一行改成：

```toml
dependencies = [
    "isaaclab-dev[rsl-rl,isaacsim]",
]
```

`isaaclab-dev` 就是 Isaac Lab 源码仓库登记的包名，方括号里是它的可选依赖：`rsl-rl` 是 RSL-RL 训练库，`isaacsim` 是 Isaac Sim 6.2.0.0。它们都在 `IsaacLab/pyproject.toml` 里定义。把 `isaacsim` 写进依赖后，`uv sync` 和 `uv run` 都不用再补 `--extra isaacsim`。如果只把它当可选依赖，每次 `uv sync` 都要带上这个选项，漏写时 `uv sync` 会把 Isaac Sim 从环境里卸掉。

### 第 5 步：创建环境

```bash
uv sync
```

`uv sync` 在当前工程里创建 `.venv`，按 `pyproject.toml` 解析依赖并安装，同时写出 `uv.lock`。第一次安装要下载 PyTorch 和 Isaac Sim，本例用了约 30 分钟，磁盘要留够；这些包都存进 uv 的全局缓存，以后别的工程再装就很快。

### 第 6 步：运行命令

在工程目录里，用 `uv run` 运行命令，例如：

```bash
uv run isaaclab list_envs
```

`uv run` 每次先检查环境和 `pyproject.toml` 是否一致，不一致就先同步，再运行命令。也可以先激活环境，之后直接写 `isaaclab …`、`python …`：

```bash
source .venv/bin/activate
```

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

## 5. 以后怎么加依赖

需要新的 Python 包时，在工程目录里：

```bash
uv add 包名
```

它把包写进 `pyproject.toml` 的 `dependencies` 并更新 `uv.lock`，环境同步安装。去掉用 `uv remove 包名`。长期要用的包用 `uv add`，不要用 `uv pip install`：后者只改环境、不写进任何文件，下次 `uv sync` 会把它清掉，换一台机器重建环境也不会带上它。

## 6. 检查环境

按由浅到深的顺序检查三件事，前一项不通过就不用往下做。下面的命令都在 `my_project/` 里执行。

### 6.1 Isaac Sim 是否装上

```bash
uv pip list | grep isaacsim
```

```text
isaacsim                        6.2.0.0
```

能看到 `isaacsim 6.2.0.0`，说明包已装入。

**有远程桌面时**，可以再启动一次 Isaac Sim 的图形界面。在桌面里打开终端，进入 `my_project/`，然后运行：

```bash
uv run isaacsim
```

`isaacsim` 命令是装包时放进 `.venv/bin/` 的启动命令，不带参数时启动完整版 Isaac Sim（`isaacsim.exp.full`）。第一次启动要加载并缓存扩展，可能要几分钟，终端会持续打印日志。启动成功的标志是弹出 Isaac Sim 窗口，里面有 3D 视口和菜单栏，没有报错后退出。检查完直接关闭窗口，进程随之结束。

窗口迟迟不出现、或终端报显示或显卡相关的错误，多半是桌面环境的问题（例如没有可用的 OpenGL/Vulkan 显示），而不是安装的问题，这时用 6.3 的无头训练仍可验证 Isaac Sim 是否可用。

没有桌面时这一步跳过，6.3 的训练同样会启动 Isaac Sim（无头方式），能证明它可用。

### 6.2 Isaac Lab 是否识别到任务

```bash
uv run isaaclab list_envs
```

输出一张任务表，其中有 `MyProject-Balance-Cartpole` 这一行，是第 3 步生成的示例任务。能列出这张表，说明 Isaac Lab 各包已装好，工程的任务注册也正常。在 `my_project/` 目录里，表里只列出本目录下工程的任务；在别的目录执行则列出全部 140 项官方任务。这条命令不启动仿真。

### 6.3 能否训练

用第 3 步生成的示例任务（Cartpole 小车摆杆，最简单的任务）跑一次很短的训练：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
uv run isaaclab train --rl_library rsl_rl --task MyProject-Balance-Cartpole --num_envs 32 --max_iterations 3 --viz none
```

| 部分 | 含义 |
| --- | --- |
| `OMNI_KIT_ACCEPT_EULA=yes` | 接受 Isaac Sim 许可协议（见第 4 节第 6 步） |
| `CUDA_VISIBLE_DEVICES=7` | 只让这次运行看到第 7 号 GPU；先用 `nvidia-smi` 选一张空闲的卡 |
| `uv run isaaclab train` | 在工程环境里运行官方的训练命令 |
| `--rl_library rsl_rl` | 选择训练库 RSL-RL。`train` 必须指定它 |
| `--task MyProject-Balance-Cartpole` | 任务 ID，可在 6.2 的任务表里查到 |
| `--num_envs 32` | 并行环境数，检查只需要很少的环境 |
| `--max_iterations 3` | 只训练 3 轮 |
| `--viz none` | 不开查看器，适合没有桌面的服务器 |

本例启动加训练约 80 秒（第一次运行因要下载扩展会更久）。命令退出码为 0，并且屏幕上依次打印 `Learning iteration 0/3`、`1/3`、`2/3`，最后出现 `Training time`，说明从启动仿真、构造环境、采样到策略更新的整条链路都能运行。训练只有 3 轮，奖励数值没有意义，不用看。

有远程桌面时，把 `--viz none` 换成 `--viz kit`，训练过程中会在 Isaac Sim 窗口里看到 32 个小车摆杆同时在动。

训练会在当前目录下生成 `logs/rsl_rl/cartpole_direct/<时间戳>/`，里面是检查点和配置，检查完可以删掉。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [Isaac Lab 工程生成器说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/developer-tools/template_generator.html)：`isaaclab --new` 的全部选项
- [uv 官方文档](https://docs.astral.sh/uv/)
