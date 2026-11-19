# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上用 uv 搭好 Isaac Lab 的运行环境，检查它能正常工作，再说明开发自己的任务时怎样建工程环境。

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

Isaac Lab v3.0.0 决定了它依赖的其余软件版本。我们只选定 Isaac Lab 的版本，其余都由 uv 按它自带的 `pyproject.toml` 和 `uv.lock` 安装，不用自己选。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| uv | 0.12.10 | Python 的包和环境管理工具：创建环境、解析并安装依赖 | 第 1 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 2 步 |
| Python | 3.12 | 解释器，由 uv 自动下载 | 第 3 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 3 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL 等 | 跟随 Isaac Lab | 环境与任务框架；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练 | 第 3 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 3. 安装

官方推荐用 uv。先在 Isaac Lab 源码目录里建好环境，用它运行官方自带的任务。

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

工作目录的名字自取，本教程叫 `isaaclab_ws`，后文称为工作区根目录，Isaac Lab 源码和你自己的工程都放在这里。`git clone` 把官方仓库复制到 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。

### 第 3 步：创建环境

```bash
cd IsaacLab
uv sync --locked --extra isaacsim
cd ..
```

`uv sync` 读取 `IsaacLab/` 里自带的 `pyproject.toml` 和 `uv.lock`，在 `IsaacLab/.venv` 里创建虚拟环境，并安装 Isaac Lab 源码（可编辑方式）和全部依赖。选项的含义：

- `--locked`：严格按锁文件里的版本安装；如果锁文件与 `pyproject.toml` 不一致，就报错，而不是悄悄改写锁文件。
- `--extra`：选择要安装的可选依赖。`IsaacLab/pyproject.toml` 把依赖分成两类：默认依赖（Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL 等）总是会装；可选依赖只有用 `--extra 名字` 选了才装，它们定义在 `[project.optional-dependencies]` 里，如 `isaacsim`、`viser`（浏览器查看器）、`video`（录视频用的 moviepy）、`skrl` 等其他训练库。这里只选 `isaacsim`，也就是 Isaac Sim 6.2.0.0。不选它就没有 PhysX，只能用默认的 Newton 物理后端。`all` 不是“全部”，只是几项的组合，不含 `isaacsim`。

第一次安装要下载 PyTorch 和 Isaac Sim，本例用了约 30 分钟，`.venv` 约 25 GB，磁盘空间要留够；这些包都存进 uv 的全局缓存，以后别的环境再装就很快（见第 5 节）。

### 第 4 步：运行命令

环境建好后，有两种运行方式，用的是同一个 `.venv`。

激活环境，之后在这个终端里直接写 `isaaclab …`、`python …`。从工作区根目录激活，后面的命令也都从工作区根目录执行：

```bash
source IsaacLab/.venv/bin/activate
isaaclab list_envs
```

每次新开终端，都要重新激活一次。不激活时，也可以在 `IsaacLab/` 目录里用 `uv run`，每条命令前加上它，例如 `uv run isaaclab list_envs`。`uv run` 每次先检查环境是否和 `pyproject.toml` 一致，一致就直接运行，不会重新创建环境（本例第二次运行只花 0.09 秒）。

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

## 4. 检查环境

按由浅到深的顺序检查三件事，前一项不通过就不用往下做。下面的命令在工作区根目录执行，环境已按第 4 步激活。

### 4.1 Isaac Sim 是否装上

```bash
uv pip list | grep isaacsim
```

```text
isaacsim                        6.2.0.0
```

能看到 `isaacsim 6.2.0.0`，说明包已装入。

**有远程桌面时**，可以再启动一次 Isaac Sim 的图形界面。在桌面里打开终端，进入工作区根目录并激活环境，然后运行：

```bash
isaacsim
```

`isaacsim` 命令是装包时放进 `.venv/bin/` 的启动命令，不带参数时启动完整版 Isaac Sim（`isaacsim.exp.full`）。第一次启动要加载并缓存扩展，可能要几分钟，终端会持续打印日志。启动成功的标志是弹出 Isaac Sim 窗口，里面有 3D 视口和菜单栏，没有报错后退出。检查完直接关闭窗口，进程随之结束。

窗口迟迟不出现、或终端报显示或显卡相关的错误，多半是桌面环境的问题（例如没有可用的 OpenGL/Vulkan 显示），而不是安装的问题，这时用 4.3 的无头训练仍可验证 Isaac Sim 是否可用。

没有桌面时这一步跳过，4.3 的训练同样会启动 Isaac Sim（无头方式），能证明它可用。

### 4.2 Isaac Lab 是否识别到任务

```bash
isaaclab list_envs
```

输出一张任务表，Isaac Lab v3.0.0 自带的官方任务共 139 项。能列出这张表，说明 Isaac Lab 各包已装好，任务注册也正常。这条命令不启动仿真。

### 4.3 能否训练

用官方自带的最简单任务 Cartpole（小车摆杆）跑一次很短的训练：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --num_envs 32 --max_iterations 3 --viz none
```

| 部分 | 含义 |
| --- | --- |
| `OMNI_KIT_ACCEPT_EULA=yes` | 接受 Isaac Sim 许可协议（见第 3 节第 4 步） |
| `CUDA_VISIBLE_DEVICES=7` | 只让这次运行看到第 7 号 GPU；先用 `nvidia-smi` 选一张空闲的卡 |
| `train` | 训练强化学习策略 |
| `--rl_library rsl_rl` | 选择训练库 RSL-RL。`train` 必须指定它 |
| `--task Isaac-Cartpole` | 任务 ID，可在 4.2 的任务表里查到 |
| `--num_envs 32` | 并行环境数，检查只需要很少的环境 |
| `--max_iterations 3` | 只训练 3 轮 |
| `--viz none` | 不开查看器，适合没有桌面的服务器 |

本例启动加训练约 80 秒（第一次运行因要下载扩展会更久）。命令退出码为 0，并且屏幕上依次打印 `Learning iteration 0/3`、`1/3`、`2/3`，最后出现 `Training time`，说明从启动仿真、构造环境、采样到策略更新的整条链路都能运行。训练只有 3 轮，奖励数值没有意义，不用看。

有远程桌面时，把 `--viz none` 换成 `--viz kit`，训练过程中会在 Isaac Sim 窗口里看到 32 个小车摆杆同时在动。

训练会在当前目录（工作区根目录）下生成 `logs/rsl_rl/cartpole/<时间戳>/`，里面是检查点和配置，检查完可以删掉。

## 5. 开发自己的任务：外部工程

上面的环境只能运行官方自带的任务。要写自己的任务、奖励和资产，就要有自己的工程。官方推荐把它做成**外部工程**：放在 `IsaacLab/` 之外，是一个独立的 uv 工程，有自己的 `pyproject.toml`、`uv.lock` 和 `.venv`，**每个工程一个环境**。官方生成器把这种工程标为 “External (recommended)”。

工程用 Isaac Lab 自带的生成器 `isaaclab --new` 创建。在工作区根目录、已激活环境的终端里：

```bash
isaaclab --new --non_interactive --project_path . --name my_project --author "你的名字"
cd my_project
```

| 选项 | 含义 |
| --- | --- |
| `--non_interactive` | 不进入交互提问，用命令行参数生成；不带它时生成器逐项提问 |
| `--project_path .` | 工程的父目录，这里是工作区根目录；不要放进 `IsaacLab/` 里 |
| `--name my_project` | 工程名，必须是合法的 Python 包名 |
| `--author` | 作者，写入 `pyproject.toml` 和许可证 |

没有写出的选项取默认值：Cartpole 示例、Manager-based 单智能体工作流、RSL-RL 和 PPO。生成的工程里有一个能直接运行的示例任务，任务 ID 是 `MyProject-Balance-Cartpole`。生成器的全部选项见文末链接。

工程目录里有三样东西：

| 文件或目录 | 作用 |
| --- | --- |
| `pyproject.toml` | 声明这个工程要什么：依赖哪些包、怎样找到 Isaac Lab 源码（用相对路径指向 `IsaacLab/`，可编辑方式）、任务怎样注册 |
| `uv.lock` | 把每个包的确切版本锁定下来（第一次 `uv sync` 时生成） |
| `.venv/` | 这个工程自己的虚拟环境 |

生成的工程默认只依赖 Isaac Lab 和 RSL-RL，不装 Isaac Sim（默认走 Newton 物理后端）。本教程用 Isaac Sim 的 PhysX 引擎，所以打开 `pyproject.toml`，把 `dependencies` 里的 Isaac Lab 一行改成：

```toml
dependencies = [
    "isaaclab-dev[rsl-rl,isaacsim]",
]
```

`isaaclab-dev` 是 Isaac Lab 源码仓库登记的包名，方括号里是它的可选依赖，含义同第 3 步的 `--extra`（`rsl-rl` 本来就是默认依赖，模板显式写上而已）。把 `isaacsim` 写进依赖后，`uv sync` 和 `uv run` 都不用再补 `--extra isaacsim`；如果只把它当可选依赖，每次 `uv sync` 都要带上这个选项，漏写时 `uv sync` 会把 Isaac Sim 从环境里卸掉。然后在工程目录里创建环境并运行：

```bash
uv sync
uv run isaaclab list_envs
```

`uv sync` 创建工程自己的 `.venv`，把工程、`IsaacLab/` 源码和全部依赖装进去，并写出 `uv.lock`。`list_envs` 能看到 `MyProject-Balance-Cartpole` 这一行；在工程目录里执行时，表里只列出本工程的任务。需要新的 Python 包时，在工程目录里 `uv add 包名`，它写进 `pyproject.toml` 并更新 `uv.lock`；长期要用的包不要用 `uv pip install`，它不写进任何文件，下次 `uv sync` 会把它清掉。

**会不会很占磁盘？** 不会。uv 把包缓存在全局目录（默认 `~/.cache/uv`），安装时用硬链接而不是复制。本例在同一块磁盘上给工程建一个带 Isaac Sim 的环境，只用了十几秒，环境独占的磁盘约 0.04 GB，环境里约 25 GB 的文件和缓存共用同一份数据。**前提是缓存和工程在同一个文件系统上**，否则 uv 退回成复制，每个环境都是完整的 25 GB。

后面第 3 章起使用的 `g1_locomotion` 就是这样一个外部工程，第 3 章会给它建环境。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [Isaac Lab 工程生成器说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/developer-tools/template_generator.html)：`isaaclab --new` 的全部选项
- [uv 官方文档](https://docs.astral.sh/uv/)
