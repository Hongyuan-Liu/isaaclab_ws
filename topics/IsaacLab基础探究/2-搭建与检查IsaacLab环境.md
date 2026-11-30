# 搭建与检查 Isaac Lab 环境

![第 2 章封面：搭建与检查 Isaac Lab 环境](images/2-00-封面.svg)

在一台 Ubuntu 服务器上用 uv 搭好 Isaac Lab 的运行环境，检查它能正常工作，并说明以后怎样补装别的依赖。

第 1、2 节确认机器配置和要装的软件版本，第 3 节分四步安装，第 4 节分三层检查环境，第 5、6 节说明以后怎样补装依赖、这个环境用来做什么。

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

`CUDA Version: 13.0` 是这个驱动最高支持的 CUDA 版本，不表示装了 CUDA 工具包。PyTorch 自带 CUDA 运行库，驱动支持 CUDA 13.0 就够了。运行 GPU 任务前，先看各卡的显存占用，选空闲的卡。

## 2. 要安装的软件和版本

Isaac Lab v3.0.0 决定了它依赖的其余软件版本。我们只选定 Isaac Lab 的版本，其余都由 uv 按它自带的 `pyproject.toml` 和 `uv.lock` 安装，不用自己选。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| uv | 0.12.10 | Python 的包和环境管理工具：创建环境、解析并安装依赖 | 第 1 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 2 步 |
| Python | 3.12 | 解释器，由 uv 自动下载 | 第 3 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 3 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL 等 | 跟随 Isaac Lab | 环境与任务框架；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练 | 第 3 步 |
| 查看器、录视频工具、其他训练库等 | 跟随 Isaac Lab | Viser 与 Rerun 查看器；moviepy；skrl、Stable-Baselines3、rl_games；不依赖 Isaac Sim 的 ovphysx、ovrtx | 第 3 步 |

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
uv sync --locked --extra all --extra isaacsim --extra video
cd ..
```

`uv sync` 读取 `IsaacLab/` 里自带的 `pyproject.toml` 和 `uv.lock`，在 `IsaacLab/.venv` 里创建虚拟环境，并安装 Isaac Lab 源码（可编辑方式：环境直接使用 `IsaacLab/` 里的源码，改了源码不用重新安装）和依赖。

`IsaacLab/pyproject.toml` 把依赖分成两类：

- **默认依赖**：Isaac Lab 各核心包、PyTorch、Warp、Newton、Gymnasium、TensorBoard、RSL-RL 等，不写任何选项也会装。
- **可选依赖**：定义在 `[project.optional-dependencies]` 里，每一项要用 `--extra 名字` 点名才装。

这条命令点了三项：

| 选项 | 装什么 |
| --- | --- |
| `--extra all` | 官方准备的常用组合：训练库 skrl、Stable-Baselines3、rl_games、RSL-RL，查看器 Viser 和 Rerun，以及不依赖 Isaac Sim 的 PhysX 和 RTX 渲染（`ovphysx`、`ovrtx`） |
| `--extra isaacsim` | Isaac Sim 6.2.0.0。不装它，就不能用 Isaac Sim 里的 PhysX，只能改用 Newton 或 `ovphysx` 后端；本教程的任务用 Isaac Sim 的 PhysX，所以要装 |
| `--extra video` | 录视频用的 moviepy |

![默认依赖总会安装，可选依赖要用 --extra 点名；all 是常用组合，不含 isaacsim 和 video](images/2-01-依赖分类.svg)

`all` 是常用组合，不是全部：Viser 已经包含在里面，但 `isaacsim` 和 `video` 不在，所以要另外写上。uv 的 `--all-extras` 会装上全部可选依赖，包括遥操作、模仿学习等一般用不到的功能，不推荐。

`--locked` 表示严格按 `uv.lock` 里的版本安装；锁文件与 `pyproject.toml` 不一致时直接报错，而不是改写锁文件。

安装完的环境约 30 GB，磁盘空间要留够。

### 第 4 步：运行命令

环境建好后，有两种运行方式，用的是同一个 `.venv`。

第一种是激活环境：

```bash
source IsaacLab/.venv/bin/activate
isaaclab list_envs
```

每次新开终端，都要重新激活一次。

第二种不激活，在 `IsaacLab/` 目录里给每条命令加上 `uv run`，例如 `uv run isaaclab list_envs`。

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。

## 4. 检查环境

按由浅到深的顺序检查三件事，前一项不通过就不用往下做。下面的命令在工作区根目录执行，环境已按第 4 步激活。

![三层检查分别验证什么](images/2-02-三层检查.svg)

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

弹出带 3D 视口和菜单栏的 Isaac Sim 窗口，终端没有报错，就说明正常，关闭窗口即退出。窗口不出现、或报显示和显卡相关的错误，多半是桌面环境的问题。没有桌面时跳过这一步，4.3 的训练同样会启动 Isaac Sim。

### 4.2 Isaac Lab 是否识别到任务

```bash
isaaclab list_envs
```

输出一张任务表，Isaac Lab v3.0.0 自带的官方任务共 139 项。能列出这张表，说明 Isaac Lab 各包已装好，任务注册也正常。这条命令不启动仿真。

### 4.3 能否训练

用官方自带的最简单任务 Cartpole（小车摆杆）跑一次很短的训练：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=0 \
isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --num_envs 32 --max_iterations 3 --viz none
```

| 部分 | 含义 |
| --- | --- |
| `OMNI_KIT_ACCEPT_EULA=yes` | 接受 Isaac Sim 许可协议（见第 3 节第 4 步） |
| `CUDA_VISIBLE_DEVICES=0` | 只让这次运行看到第 0 号 GPU；多卡服务器先用 `nvidia-smi` 选一张空闲的卡 |
| `train` | 训练强化学习策略 |
| `--rl_library rsl_rl` | 选择训练库 RSL-RL。`train` 必须指定它 |
| `--task Isaac-Cartpole` | 任务 ID，可在 4.2 的任务表里查到 |
| `--num_envs 32` | 并行环境数，检查只需要很少的环境 |
| `--max_iterations 3` | 只训练 3 轮 |
| `--viz none` | 不开查看器，适合没有桌面的服务器 |

命令退出码为 0，屏幕上依次打印 `Learning iteration 0/3` 到 `2/3`，最后出现 `Training time`，说明启动仿真、构造环境、采样和策略更新都能运行。只训练 3 轮，奖励数值不用看。

有远程桌面时，把 `--viz none` 换成 `--viz kit`，训练过程中会在 Isaac Sim 窗口里看到 32 个小车摆杆同时在动。

训练会在当前目录（工作区根目录）下生成 `logs/rsl_rl/cartpole/<时间戳>/`，里面是检查点和配置，检查完可以删掉。

## 5. 安装其他依赖

环境建好后，还要装别的东西，分两种情况。

**Isaac Lab 列出的其他可选功能。** 在 `IsaacLab/` 里重新执行 `uv sync`，在原来的组合后面加上新的 `--extra`。例如要用 Weights & Biases 记录实验：

```bash
cd IsaacLab
uv sync --locked --extra all --extra isaacsim --extra video --extra wandb
cd ..
```

`uv sync` 会让环境和这次给的组合**完全一致**，组合里没有的可选依赖会被卸掉，所以每次都要把完整组合写全；只写 `--extra wandb`，Isaac Sim 等都会被卸掉。可选依赖的完整列表在 `IsaacLab/pyproject.toml` 的 `[project.optional-dependencies]` 里，常见的还有：

| 名字 | 作用 |
| --- | --- |
| `torchrl` | 训练库 TorchRL |
| `skrl-jax` | skrl 的 JAX 后端 |
| `mimic` | 模仿学习的数据生成（含 robomimic） |
| `teleop` | 遥操作和演示录制 |
| `importers` | 把 URDF、MJCF 等格式的机器人模型导入成 USD |

**Isaac Lab 没有列出的第三方包，临时试用。** 在已激活的终端里用 `uv pip install`：

```bash
uv pip install 包名
```

它只装进当前环境，不写进任何文件，下一次执行 `uv sync` 时会被卸掉（给 `uv sync` 加 `--inexact` 可以保留）。不要在 `IsaacLab/` 里用 `uv add`，它会改写官方的 `pyproject.toml` 和 `uv.lock`。

## 6. 这个环境的用途

这个环境装的是 Isaac Lab 源码和它的依赖，用来运行 Isaac Lab 自带的官方任务、学习官方命令。开发自己的任务时，任务代码放在 `IsaacLab/` 之外的独立工程里，那个工程会有自己的环境，长期要用的第三方包也写进那个工程自己的依赖文件；`IsaacLab/` 本身保持官方原样，不往里写自己的代码，也不改它的依赖文件。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [uv 官方文档](https://docs.astral.sh/uv/)
