# 搭建与检查 Isaac Lab 环境

要在 Ubuntu 上训练 G1 速度跟踪，需要一个 Python 环境同时装好四层软件：Isaac Sim 负责物理和渲染运行时，Isaac Lab 负责环境与任务框架，PyTorch 和 RSL-RL 负责张量计算与强化学习，`g1_locomotion` 工程提供 G1 的速度任务。本文把它们装进同一个名为 `isaaclab-3.0` 的 Conda 环境，最后用四项检查确认：解释器对、版本对、GPU 能算、Isaac Lab 能找到 G1 任务。

先说明本机的情况。工作区这台服务器的 `isaaclab-3.0` 环境已经装好，安装记录保存在 `~/.isaaclab/install_profile.yaml`。文中的六步安装命令用于在新机器上复现，它们按 Isaac Lab v3.0.0 的安装器源码和官方安装说明核对过，但没有在本机重新执行；重装会重新解析整套依赖，可能改动已经固定的版本。第 4 节的检查命令和输出摘录来自本机实际运行。

路径是这样的：第 1 节先列出要装出哪些组件、各自版本；第 2 节确认机器满足条件，并弄清驱动、PyTorch 和 Isaac Sim 的版本由谁决定；第 3 节按顺序执行六步安装，每一步说明命令来自哪个工具、选项是什么、装完多了什么；第 4 节逐项检查。所有命令从工作区根目录执行。

## 1. 要装出什么

下表是装完后的环境组成，版本是本机实测值。表中“由哪一步装入”指按本文六步在新机器上安装时，该组件来自第 3 节的哪一步。

| 组件 | 负责什么 | 本机版本 | 由哪一步装入 |
| --- | --- | --- | --- |
| Ubuntu | 操作系统 | 22.04.5 LTS，GLIBC 2.35 | 安装前已有 |
| NVIDIA 驱动 | 让程序使用 GPU；决定能运行的最高 CUDA 版本 | 580.173.02（支持 CUDA 13.0） | 安装前已有 |
| Conda 环境 `isaaclab-3.0` | 隔离的 Python 解释器和包目录 | Python 3.12.16 | 第 1、2 步 |
| Isaac Sim（`isaacsim`） | 物理引擎 PhysX、USD 场景、渲染，以及承载它们的 Omniverse Kit 应用运行时 | 6.2.0.0 | 第 3 步 |
| Isaac Lab 源码 | 框架源码仓库，固定在官方标签 | v3.0.0（提交 e3f7d9ff） | 第 4 步 |
| Isaac Lab 核心包 | `isaaclab`、`isaaclab_tasks`、`isaaclab_rl` 等 12 个包，提供环境与任务框架、官方任务和学习库接口 | `isaaclab` 28.0.0，`isaaclab_rl` 1.5.1 等 | 第 5 步 |
| PyTorch | 张量计算与神经网络；CUDA 13.0 构建 | torch 2.11.0+cu130，torchvision 0.26.0+cu130 | 第 5 步自动安装 |
| Warp、Newton | GPU 计算内核库，以及 Isaac Lab 3.0 的另一套物理引擎，随核心依赖安装 | warp-lang 1.17.0，newton 1.6.1 | 第 5 步自动安装 |
| RSL-RL（`rsl-rl-lib`） | PPO 算法与训练循环 | 5.5.1 | 第 5 步（核心依赖已含；`rl[rsl-rl]` 再次声明同一版本） |
| Viser 与 `isaaclab-visualizers` | 浏览器三维查看器及 Isaac Lab 的查看器接口 | viser 1.1.1，isaaclab-visualizers 2.1.0 | 第 5 步 `visualizer[viser]` |
| `g1_locomotion` | 本例工程：G1 资产与速度任务 | 0.1.0（可编辑安装） | 第 6 步 |

这张表里有两种“版本”容易混在一起。`isaaclab` 28.0.0 是 Python 包自己的版本号，v3.0.0 是整个 Isaac Lab 仓库的发布标签；说“Isaac Lab 3.0”指的是后者。同样，Isaac Sim 6.2.0.0 是 pip 包版本，也就是官方说的 Isaac Sim 6.2。

## 2. 安装前：机器条件与版本对应

### 2.1 机器要满足什么

Isaac Lab v3.0.0 官方安装说明给出的要求如下，右列是本机情况：

| 项目 | 官方要求 | 本机 |
| --- | --- | --- |
| 操作系统 | Ubuntu 22.04 及以上（x86_64）；Isaac Sim 的 Linux 包需要 GLIBC 2.35+ | Ubuntu 22.04.5，GLIBC 2.35 |
| Python | 3.12 | 3.12.16 |
| GPU | 支持 CUDA 的 NVIDIA GPU；默认的 CUDA 13 软件栈要求 Turing 或更新架构（计算能力 7.5+）；使用 Isaac Sim 时需要受支持的 RTX GPU | 8 张 RTX 3090（Ampere 架构，24 GB 显存） |
| NVIDIA 驱动 | Linux 下 580.65.06 及以上 | 580.173.02 |
| 内存与显存 | 使用 Isaac Sim 的 x86_64 工作站建议至少 32 GB 内存、16 GB 显存；实际需求随任务、并行环境数和相机负载变化 | 376 GB 内存 |

### 2.2 用 `nvidia-smi` 看驱动

驱动版本和 GPU 状态用 `nvidia-smi` 查看。它是 NVIDIA 驱动自带的命令行工具，不需要激活任何 Python 环境，直接运行即可：

```bash
nvidia-smi
```

本机输出的第一行信息如下（GPU 列表较长，只摘表头）：

```text
| NVIDIA-SMI 580.173.02             Driver Version: 580.173.02     CUDA Version: 13.0     |
```

`Driver Version` 要和 2.1 节的驱动要求比较。`CUDA Version: 13.0` 容易误读，它的意思是“这个驱动最高能运行 CUDA 13.0 编译的程序”，不表示机器上装了 CUDA 13.0 工具包。

PyTorch 的 CUDA 版本是另一回事。pip 安装的 PyTorch 自带编译时使用的 CUDA 运行库，版本写在包名后缀里：`torch 2.11.0+cu130` 表示用 CUDA 13.0 构建。它能否运行，取决于驱动支持的 CUDA 版本是否不低于 13.0，与系统里另装的 CUDA 工具包无关；本机 `/usr/local` 下装着 CUDA 12.x 工具包，并不妨碍运行 cu130 构建的 PyTorch。所以安装前只需确认一件事：`nvidia-smi` 报告的 CUDA 版本不低于 13.0。

`nvidia-smi` 的 GPU 列表还显示每张卡的显存占用和利用率。本机有 8 张卡，运行 GPU 任务前先看一眼负载，选空闲的卡。

### 2.3 Isaac Sim 的版本由 Isaac Lab 标签决定

先选 Isaac Lab 版本，再按它装 Isaac Sim，顺序不能反过来。Isaac Lab 每个发布标签都固定了配套的 Isaac Sim 和 PyTorch 版本：v3.0.0 支持 Isaac Sim 6.2.0，Isaac Sim 5.1 及更早版本不受支持；GPU 训练栈固定为 PyTorch 2.11.0、torchvision 0.26.0 的 CUDA 13.0 构建。本例用 v3.0.0，因此第 3 步装 `isaacsim==6.2.0.0`，PyTorch 则交给第 5 步的安装器按固定版本安装。

## 3. 六步安装

完整命令如下。它们按依赖顺序排列：先有 Python 环境，再装仿真运行时，然后取得框架源码并安装框架，最后装本例工程。

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
python -m pip install --no-deps -e projects/g1_locomotion
```

这条路线对应官方安装说明中的“在 Python 环境中用 pip 安装 Isaac Sim”方式，环境管理选 Conda。官方还提供 uv 自动配置、Docker 等方式；本工作区已有的环境就是按 Conda 路线装的，所以沿用它。官方说明在这条路线里另列了一条 PyTorch 安装命令；第 5 步的安装器同样会安装固定版本的 PyTorch，所以本文省略这一条。下面逐步说明。

### 第 1 步：创建 Conda 环境

```bash
conda create -n isaaclab-3.0 python=3.12
```

`conda` 来自 Miniconda 或 Anaconda，要先装好其中之一。`create` 新建一个独立环境，环境里有自己的 Python 解释器和包目录，和系统 Python 互不影响。`-n isaaclab-3.0` 给环境起名，之后的激活命令和本教程所有命令都用这个名字。`python=3.12` 指定解释器版本：Isaac Lab 3.0 要求 Python 3.12，本例工程也声明只接受 3.12（`>=3.12,<3.13`）。

执行后得到一个空环境，本机位于 `/home/liuhongyuan/miniconda3/envs/isaaclab-3.0`。

### 第 2 步：激活环境

```bash
conda activate isaaclab-3.0
```

激活做两件事：把环境的 `bin/` 目录放到 `PATH` 最前面，使 `python`、`pip` 以及后面装出的 `isaaclab` 命令都指向这个环境；然后执行环境里 `etc/conda/activate.d/` 目录下的激活钩子脚本。之后的每一步，以及以后每次打开新终端运行本教程命令，都要先激活。

> **本机注：激活钩子注入 `.runtime/` 图形库。** 本机环境的 `activate.d/` 里有一个本地钩子 `zz_isaaclab3_runtime.sh`，它把工作区 `.runtime/` 下的 Vulkan、EGL/OpenGL 图形库加到 `LD_LIBRARY_PATH` 前面，并设置 `VK_ICD_FILENAMES` 等驱动描述变量，退出环境时再恢复原值。钩子只在 `conda activate` 时生效，直接用绝对路径调用环境里的 `python` 会跳过它，启动 Isaac Sim 时就找不到这套图形库。这是为这台无桌面服务器补充的本地文件，不是官方安装器生成的；新机器按官方流程装好驱动即可，不需要它。

### 第 3 步：安装 Isaac Sim

```bash
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

Isaac Sim 以 pip 包的形式发布在 NVIDIA 自己的软件源上，所以要用 `--extra-index-url https://pypi.nvidia.com` 在默认的 PyPI 之外再加这个源。方括号里是附加组件：`all` 装入 Isaac Sim 的全部组件包，`extscache` 附带一批预先缓存的 Kit 扩展。`==6.2.0.0` 精确固定版本，理由见 2.3 节。整串用双引号括起来，防止 shell 把方括号当成通配符。

为什么要单独装这一步？第 5 步的 Isaac Lab 安装器只有在安装选项里显式写了 `isaacsim` 时才会装 Isaac Sim，本例的选项里没有它，所以按官方 pip 路线先装好。

装完后，环境里有了物理、USD 和渲染运行时，但还没有 Isaac Lab。Isaac Sim 第一次启动时会要求接受 NVIDIA Omniverse 软件许可协议；在脚本或 SSH 这类无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`，表示接受这份 NVIDIA 软件许可。官方说明还提醒，首次启动可能要花十分钟以上准备扩展。

### 第 4 步：取得 Isaac Lab 源码

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

`git clone` 把官方仓库复制到当前目录下的 `IsaacLab/`。在工作区根目录执行，源码就落在 `IsaacLab/`，与 `projects/` 并列，后两步的相对路径都依赖这个位置。`--branch v3.0.0` 检出发布标签 v3.0.0，而不是仍在变化的主分支。

> **背景：工作区用子模块固定 v3.0.0。** 本工作区的仓库把 `IsaacLab/` 登记为 Git 子模块，记录的是一个确定的提交 e3f7d9ff，也就是标签 v3.0.0。如果新机器是从本工作区仓库开始的，`IsaacLab/` 目录已经登记好，只是内容为空，这时不用 `git clone`，而是在工作区根目录执行 `git submodule update --init --recursive`：它按记录的提交取回源码，结果与上面的 `git clone --branch v3.0.0` 相同。不要加 `--remote`，那会把子模块移到远程分支的最新提交，离开 v3.0.0。第 4 节会检查源码确实停在这个标签上。

### 第 5 步：安装 Isaac Lab 及所需功能

```bash
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

`isaaclab.sh` 是 Isaac Lab 仓库根目录下的 shell 入口。它先找 Python：Conda 环境已激活时使用 `$CONDA_PREFIX/bin/python`，然后把参数交给 Isaac Lab 自带的命令行程序。v3.0.0 中这个脚本会先打印一条警告，说它已被弃用、将在 3.1 移除，建议改用 `uv run isaaclab`；在本例的 Conda 路线下它仍然可用，看到这条警告不影响安装。

`--install`（短写 `-i`）的值是逗号分隔的安装项，可以用 `IsaacLab/isaaclab.sh --help` 查看完整说明。无论写什么，12 个核心包总会安装；逗号分隔的各项再决定额外装什么：

| 选项及本例取值 | 作用 |
| --- | --- |
| `rl[rsl-rl]` | 安装强化学习库的依赖。方括号选择具体的库，可选 `rsl-rl`、`skrl`、`sb3`、`rl-games`，不写方括号时装全部四个。RSL-RL 本身已在核心依赖里，写 `rl[rsl-rl]` 是为了明确本例使用的库，并排除另外三个学习库。第 1 章提到的 TorchRL 不在这个安装选项里，本例用不到 |
| `visualizer[viser]` | 安装查看器依赖。帮助列出 `kit`、`rerun`、`viser`；本例在 SSH 下用浏览器查看，只装 Viser。Kit 查看器由 Isaac Sim 提供，不需要额外安装 |
| 不给值（`-i`） | 等于 `all`：核心包，加可选子包 `mimic`、`teleop`，加全部学习库和查看器依赖 |
| `core` | 只装核心包，不装任何额外功能 |

方括号在 bash 里有通配符含义，所以整串要用单引号括起来。

这一步做的事比“装几个包”多。按 v3.0.0 安装器源码，它主要做这几件事：

1. 检查系统里有没有 `cmake`；没有就用 `apt-get` 安装 `cmake` 和 `build-essential`，非 root 用户会被要求输入 sudo 密码。也可以按官方说明，事先手动执行 `sudo apt install cmake build-essential`。
2. 升级 pip，并把 `setuptools` 限制在 82.0.0 以下。
3. 安装固定版本的 PyTorch：如果当前的 torch 不是 `2.11.0+cu130`，先卸载已有的 torch、torchvision、torchaudio，再从 `https://download.pytorch.org/whl/cu130` 安装 torch 2.11.0 和 torchvision 0.26.0。这就是第 1 节说 PyTorch“自动安装”的含义，不需要另写一条 PyTorch 安装命令。
4. 逐个以可编辑方式安装 12 个核心包，然后安装它们共同需要的第三方依赖。
5. 安装 `rl[rsl-rl]`、`visualizer[viser]` 对应的依赖，并把 Newton 固定到 1.6.1、再确认一次 PyTorch 版本。

最后还有若干一致性修补，例如检查 Isaac Sim 自带的预装包是否被破坏。

装完后环境里多了 Isaac Lab 的全部核心包，以及一个新命令 `isaaclab`。这个命令由 `isaaclab` 包注册，是 Isaac Lab 3.0 的官方命令行入口，第 4 节会用它列出任务。

> **背景：可编辑安装。** 普通安装把包的文件复制进环境的 `site-packages`；可编辑安装只在环境里登记源码目录的位置，`import isaaclab` 时直接读取 `IsaacLab/source/isaaclab/` 下的源码。因此修改源码立即生效，不用重装；反过来，移动源码目录后登记的位置就失效了，必须重新安装。第 6 步的工程也采用这种方式。

### 第 6 步：安装本例工程

```bash
python -m pip install --no-deps -e projects/g1_locomotion
```

`python -m pip` 用当前环境的解释器运行 pip，确保包装进 `isaaclab-3.0`，而不是 `PATH` 上别的 pip。`-e` 表示可编辑安装，含义见上一步的背景注。`projects/g1_locomotion` 是工程目录，其中的 `pyproject.toml` 描述包名、版本和依赖。

安装后，Python 能导入 `g1_locomotion`，Isaac Lab 也能通过工程在 `pyproject.toml` 中登记的插件入口（entry point，一种让别的程序按约定名称发现本包的元数据）找到它提供的任务，第 4 节的最后一项检查就验证这一点。修改工程里的普通源码不需要重装；移动工程目录或修改 `pyproject.toml` 中的包元数据（例如插件入口）后，要重新执行这条命令。

> **背景：为什么必须加 `--no-deps`。** 工程的 `pyproject.toml` 把依赖写成 Isaac Lab 仓库根项目的名字 `isaaclab-dev`。只有 uv 能通过 `[tool.uv.sources]` 把这个名字指向本地的 `IsaacLab/`；pip 不读这段配置，会到软件源里找 `isaaclab-dev`，找不到就安装失败。`--no-deps` 让 pip 只登记本工程，不解析依赖；工程运行所需的包已由第 3、5 步装好。

## 4. 检查环境

装完要确认四件事：用的是哪个解释器，关键包版本是否与第 1 节一致，PyTorch 能否在 GPU 上计算，Isaac Lab 能否找到 G1 任务。这四项都不启动仿真，所以合格只说明环境装对了，不能证明 Isaac Sim 能创建场景、推进物理或渲染画面。

先激活环境：

```bash
conda activate isaaclab-3.0
```

### 4.1 解释器与 Python 版本

`which` 是 shell 自带的命令，打印某个命令实际对应的文件路径；`python --version` 打印解释器版本：

```bash
which python
python --version
```

本机输出：

```text
/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python
Python 3.12.16
```

应看到路径位于 `envs/isaaclab-3.0/` 下，版本为 3.12。这证明环境已激活，后面的 `python` 和 `pip` 都作用于这个环境。如果路径是 `/usr/bin/python` 或别的环境，说明没有激活，后续检查都没有意义。它不证明包装得对，那是下一项的事。

### 4.2 关键包版本与源码标签

`python -m pip list` 列出环境中所有已安装的包，`grep -iE` 按正则表达式筛出关心的几项：

```bash
python -m pip list | grep -iE "^(isaacsim|isaaclab|isaaclab-visualizers|rsl-rl-lib|torch|viser|g1_locomotion) "
```

本机输出：

```text
g1_locomotion                   0.1.0                   /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/projects/g1_locomotion
isaaclab                        28.0.0                  /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/IsaacLab/source/isaaclab
isaaclab-visualizers            2.1.0                   /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/IsaacLab/source/isaaclab_visualizers
isaacsim                        6.2.0.0
rsl-rl-lib                      5.5.1
torch                           2.11.0+cu130
viser                           1.1.1
```

逐项对照第 1 节的版本表。第三列只在可编辑安装的包上出现，显示登记的源码目录：`isaaclab` 指向工作区的 `IsaacLab/source/isaaclab`，`g1_locomotion` 指向 `projects/g1_locomotion`，说明它们读取的就是工作区里的源码。`torch` 的后缀必须是 `+cu130`；如果是没有后缀的版本或别的 CUDA 后缀，说明 PyTorch 被其他安装覆盖了。

包版本对，不等于源码在 v3.0.0。`git -C IsaacLab` 让 git 在 `IsaacLab/` 目录里执行，`describe --tags` 打印当前提交对应的标签：

```bash
git -C IsaacLab describe --tags
```

本机输出 `v3.0.0`。如果输出带有 `-数字-g哈希` 之类的后缀，说明源码已经离开标签提交。

最后用 `python -m pip check` 检查已装包之间的依赖声明是否互相满足：

```bash
python -m pip check
```

本机输出两行冲突：

```text
isaacsim-core 6.2.0.0 has requirement fsspec==2026.2.0, but you have fsspec 2026.9.0.
isaacsim-kernel 6.2.0.0 has requirement urllib3==2.7.0, but you have urllib3 2.8.0.
```

> **背景：这两行冲突是有意的，不要“修复”。** Isaac Sim 6.2 的两个子包把 `fsspec` 和 `urllib3` 钉在旧版本上，Isaac Lab v3.0.0 在根 `pyproject.toml` 的 `[tool.uv].override-dependencies` 里有意覆盖了它们。按它的注释，`fsspec>=2026.6.0` 是因为 PyTorch 2.11 需要这个版本；`urllib3>=2.8.0` 是因为 Isaac Sim 钉住的旧版本受一项安全公告影响。`pip check` 只比对各包的声明，不知道这层覆盖，于是报冲突。按提示降级反而会违背这两条要求。

新机器上的 `pip check` 输出可能与本机不同，有三点：

- 第 5 步只安装根项目声明的依赖列表（剔除了 Isaac Lab 自身的包和 torch），不安装根项目 `isaaclab-dev` 本身。因此新机器通常还会多一行，大意是 g1-locomotion 需要 `isaaclab-dev` 但它没有安装。工程实际需要的包都已装好，这一行可以忽略。本机没有这一行，是因为另外登记过根项目。
- `fsspec` 的覆盖只写在 uv 的配置里，pip 路线不一定会把它升级，所以新机器上 `fsspec` 那一行可能不出现。
- 根项目的核心依赖里直接写了 `urllib3>=2.8.0`，所以 `urllib3` 那一行仍会出现。

除上述几行以外的冲突才需要追查。

### 4.3 CUDA 计算

这一项确认 PyTorch 能真正在 GPU 上执行计算。先运行 `nvidia-smi` 看负载，本例选空闲的 7 号卡：

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=7 python -c "
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
x = torch.ones(1000, 1000, device='cuda:0')
print((x @ x).sum().item())
"
```

`CUDA_VISIBLE_DEVICES=7` 是写在命令前的环境变量，只对这一条命令生效。CUDA 读取它后，进程只能看到物理上的 7 号 GPU，并在进程内把它编号为 `cuda:0`，所以代码里写 `cuda:0`。`python -c` 直接执行引号里的几行代码：打印 PyTorch 版本、它构建时的 CUDA 版本、CUDA 是否可用，然后打印可见的 GPU 数和名称，最后在 GPU 上创建 1000×1000 的全 1 矩阵，自乘后求和。

本机输出：

```text
2.11.0+cu130 13.0 True
1 NVIDIA GeForce RTX 3090
1000000000.0
```

逐行看：`13.0` 是 PyTorch 构建用的 CUDA 版本，不高于驱动支持的 13.0，`True` 表示驱动和 PyTorch 配合正常；可见 GPU 只有 1 张，说明 `CUDA_VISIBLE_DEVICES` 生效。最后一行可以手算：全 1 矩阵自乘，每个元素都是 1000 个 1×1 之和，等于 1000；100 万个元素再求和，得到 10⁹。结果完全吻合，说明计算真的在 GPU 上完成且结果正确。

这项检查只覆盖 PyTorch 的 CUDA 计算，不涉及 PhysX 物理和 Vulkan 渲染，它们由 Isaac Sim 在仿真启动时初始化。

### 4.4 Isaac Lab 找到 G1 任务

最后确认工程已经接入 Isaac Lab。用的是第 5 步装出的 `isaaclab` 命令，它的子命令 `list_envs` 列出已注册的任务，`--keyword` 只保留任务 ID 中包含指定字符串的行。可以先用 `isaaclab list_envs --help` 看选项说明。

```bash
isaaclab list_envs --keyword G1Locomotion
```

这个子命令只导入任务包、读取注册信息，不启动 Isaac Sim，本机约 3 秒完成，所以不需要选择 GPU，也不需要 `OMNI_KIT_ACCEPT_EULA`。本机输出：

```text
+-----------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                            Available Environments in Isaac Lab                                                            |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
| S. No. | Task Name                     | Entry Point                     | Config                                                          | RL Libraries |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
|   1    | G1Locomotion-Velocity-Flat-G1 | isaaclab.envs:ManagerBasedRLEnv | g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg | rsl_rl       |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
```

应看到恰好一行，任务 ID 为 `G1Locomotion-Velocity-Flat-G1`。`Config` 列指向 `g1_locomotion` 包里的环境配置类，说明 Isaac Lab 是通过第 6 步登记的工程找到这个任务的；`RL Libraries` 列为 `rsl_rl`，说明任务同时登记了 RSL-RL 的算法配置。如果表格为空，先检查第 6 步是否执行过，以及执行后是否移动了工程目录。

这项检查证明的是“能找到”：任务已注册，配置入口的字符串写对了包和类名。它没有构造环境，因此不能证明配置能实例化、G1 模型能加载，或者物理能运行。

四项都合格，环境就搭好了：解释器是 `isaaclab-3.0` 的 Python 3.12，关键包版本与第 1 节一致，PyTorch 能在指定 GPU 上正确计算，Isaac Lab 能按 ID 找到 G1 速度任务。

## 5. 练习

1. 在你自己的机器上运行 `nvidia-smi`，读出 `Driver Version` 和 `CUDA Version`，判断它能否运行 `torch 2.11.0+cu130`。如果 `CUDA Version` 显示 12.8，但机器上装着 CUDA 13 工具包，结论是什么？为什么？
2. 在本机不激活环境，直接运行 `"$(conda info --base)/envs/isaaclab-3.0/bin/python" -c "import os; print(os.environ.get('VK_ICD_FILENAMES'))"`，再激活后用 `python -c` 执行同一行代码。两次输出有什么不同？据此说明为什么本机运行前必须先 `conda activate isaaclab-3.0`。（没有这个钩子的环境两次都输出 `None`。）
3. 不实际执行，回答：如果去掉第 6 步的 `--no-deps`，安装会在哪一步出错？为什么同一个工程交给 uv 安装就不会出这个错？

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)
