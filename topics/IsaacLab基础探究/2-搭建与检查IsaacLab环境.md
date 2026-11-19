# 搭建与检查 Isaac Lab 环境

训练 G1 速度跟踪，需要在一个 Conda 环境里装齐四层软件：Isaac Sim（物理与渲染运行时）、Isaac Lab（环境与任务框架）、PyTorch 和 RSL-RL（张量计算与强化学习）、`g1_locomotion`（本例工程）。本文用六步安装，再用四项检查确认环境可用。命令都从工作区根目录执行。

本机的 `isaaclab-3.0` 已装好，记录在 `~/.isaaclab/install_profile.yaml`。六步命令按 v3.0.0 安装器源码和官方安装说明核对，没有在本机重新执行（重装会重新解析依赖，可能改动已固定的版本）；第 4 节的检查命令和输出来自本机实际运行。

## 1. 组件与版本

版本是本机实测值；“由哪一步装入”指按第 3 节六步在新机器上安装时的来源。

| 组件 | 负责什么 | 本机版本 | 由哪一步装入 |
| --- | --- | --- | --- |
| Ubuntu | 操作系统 | 22.04.5 LTS，GLIBC 2.35 | 安装前已有 |
| NVIDIA 驱动 | 让程序使用 GPU，决定能运行的最高 CUDA 版本 | 580.173.02（支持 CUDA 13.0） | 安装前已有 |
| Conda 环境 `isaaclab-3.0` | 隔离的 Python 解释器和包目录 | Python 3.12.16 | 第 1、2 步 |
| Isaac Sim（`isaacsim`） | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 6.2.0.0 | 第 3 步 |
| Isaac Lab 源码 | 框架源码仓库，固定在官方标签 | v3.0.0（提交 e3f7d9ff） | 第 4 步 |
| Isaac Lab 核心包 | `isaaclab`、`isaaclab_tasks`、`isaaclab_rl` 等 12 个包 | `isaaclab` 28.0.0，`isaaclab_rl` 1.5.1 等 | 第 5 步 |
| PyTorch | 张量计算与神经网络，CUDA 13.0 构建 | torch 2.11.0+cu130，torchvision 0.26.0+cu130 | 第 5 步自动安装 |
| Warp、Newton | GPU 计算内核库，以及 Isaac Lab 3.0 的另一套物理引擎 | warp-lang 1.17.0，newton 1.6.1 | 第 5 步自动安装 |
| RSL-RL（`rsl-rl-lib`） | PPO 算法与训练循环 | 5.5.1 | 第 5 步（核心依赖已含） |
| Viser 与 `isaaclab-visualizers` | 浏览器三维查看器及 Isaac Lab 的查看器接口 | viser 1.1.1，isaaclab-visualizers 2.1.0 | 第 5 步 `visualizer[viser]` |
| `g1_locomotion` | 本例工程：G1 资产与速度任务 | 0.1.0（可编辑安装） | 第 6 步 |

注意两种版本：`isaaclab` 28.0.0 是 Python 包自己的版本号，v3.0.0 是整个仓库的发布标签，说“Isaac Lab 3.0”指后者；`isaacsim` 6.2.0.0 是 pip 包版本，即官方所说的 Isaac Sim 6.2。

## 2. 安装前确认

### 2.1 机器要求

Isaac Lab v3.0.0 官方安装说明的要求，右列是本机：

| 项目 | 官方要求 | 本机 |
| --- | --- | --- |
| 操作系统 | Ubuntu 22.04 及以上（x86_64），GLIBC 2.35+ | Ubuntu 22.04.5，GLIBC 2.35 |
| Python | 3.12 | 3.12.16 |
| GPU | 支持 CUDA 的 NVIDIA GPU，Turing 及更新架构（计算能力 7.5+）；使用 Isaac Sim 需受支持的 RTX GPU | 8 张 RTX 3090（Ampere，24 GB） |
| NVIDIA 驱动 | Linux 下 580.65.06 及以上 | 580.173.02 |
| 内存与显存 | 建议至少 32 GB 内存、16 GB 显存，随任务规模增加 | 376 GB 内存 |

### 2.2 查看驱动

```bash
nvidia-smi
```

本机输出的第一行信息（GPU 列表较长，只摘表头）：

```text
| NVIDIA-SMI 580.173.02             Driver Version: 580.173.02     CUDA Version: 13.0     |
```

`Driver Version` 对照上表的驱动要求。`CUDA Version: 13.0` 表示这个驱动最高能运行 CUDA 13.0 编译的程序，不表示装了 CUDA 13.0 工具包。pip 版 PyTorch 自带 CUDA 运行库，`torch 2.11.0+cu130` 只要求这个数字不低于 13.0，与系统里另装的 CUDA 工具包无关（本机 `/usr/local` 下是 CUDA 12.x，不影响）。GPU 列表还显示各卡的显存占用，本机有 8 张卡，运行 GPU 任务前先看负载，选空闲的卡。

### 2.3 Isaac Sim 版本由 Isaac Lab 标签决定

先选 Isaac Lab 版本，再按它装 Isaac Sim。v3.0.0 支持 Isaac Sim 6.2.0，不支持 5.1 及更早版本；GPU 训练栈固定为 PyTorch 2.11.0、torchvision 0.26.0 的 CUDA 13.0 构建。所以第 3 步装 `isaacsim==6.2.0.0`，PyTorch 由第 5 步的安装器按固定版本安装。

## 3. 六步安装

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
python -m pip install --no-deps -e projects/g1_locomotion
```

这对应官方安装说明中“在 Python 环境中用 pip 安装 Isaac Sim”的路线，环境管理用 Conda。官方在这条路线里另列了一条 PyTorch 安装命令，第 5 步的安装器会装固定版本的 PyTorch，所以这里省略。

### 第 1 步：创建 Conda 环境

`conda create -n isaaclab-3.0 python=3.12` 新建一个独立环境，`-n` 指定名称，`python=3.12` 指定解释器版本：Isaac Lab 3.0 要求 3.12，本例工程声明只接受 `>=3.12,<3.13`。本机的环境位于 `/home/liuhongyuan/miniconda3/envs/isaaclab-3.0`。

### 第 2 步：激活环境

`conda activate isaaclab-3.0` 把环境的 `bin/` 放到 `PATH` 最前面，并执行 `etc/conda/activate.d/` 下的激活钩子。后续每一步，以及以后每次开新终端运行本教程的命令，都要先激活。

> **本机注：** 本机 `activate.d/` 里有一个本地钩子 `zz_isaaclab3_runtime.sh`，把工作区 `.runtime/` 下的 Vulkan、EGL/OpenGL 图形库加到 `LD_LIBRARY_PATH`，并设置 `VK_ICD_FILENAMES` 等变量。它只在 `conda activate` 时生效，直接用绝对路径调用环境里的 `python` 会跳过它，启动 Isaac Sim 就找不到图形库。这是为这台无桌面服务器补充的本地文件，不是官方安装器生成的，新机器不需要。

### 第 3 步：安装 Isaac Sim

Isaac Sim 的 pip 包发布在 NVIDIA 自己的源上，所以用 `--extra-index-url https://pypi.nvidia.com` 在默认 PyPI 之外再加这个源。方括号里是附加组件：`all` 装全部组件包，`extscache` 附带预缓存的 Kit 扩展；`==6.2.0.0` 固定版本，理由见 2.3 节。整串用双引号括起来，防止 shell 把方括号当通配符。

要单独装这一步，是因为第 5 步的安装器只有在选项里显式写了 `isaacsim` 才会装它。

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

### 第 4 步：取得 Isaac Lab 源码

`git clone` 把官方仓库复制到当前目录下的 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。在工作区根目录执行，源码落在 `IsaacLab/`，后两步的相对路径依赖这个位置。

> **本工作区：** `IsaacLab/` 已登记为 Git 子模块，固定在提交 e3f7d9ff（即 v3.0.0）。从本工作区仓库开始的新机器不用 `git clone`，在根目录执行 `git submodule update --init --recursive` 即可，结果相同。不要加 `--remote`，它会把子模块移到远程分支的最新提交，离开 v3.0.0。

### 第 5 步：安装 Isaac Lab 及所需功能

`isaaclab.sh` 是仓库根目录下的 shell 入口，Conda 环境已激活时使用 `$CONDA_PREFIX/bin/python`。v3.0.0 中它会先打印一条警告，说自己已弃用、将在 3.1 移除，建议改用 `uv run isaaclab`；在本例的 Conda 路线下仍可用，警告不影响安装。

`--install`（短写 `-i`）的值是逗号分隔的安装项，完整说明见 `IsaacLab/isaaclab.sh --help`。12 个核心包总会安装，各项再决定额外装什么：

| 选项及本例取值 | 作用 |
| --- | --- |
| `rl[rsl-rl]` | 安装强化学习库的依赖。方括号选具体的库，可选 `rsl-rl`、`skrl`、`sb3`、`rl-games`，不写方括号装全部四个。RSL-RL 已在核心依赖里，写它是为了明确本例用的库，并排除另外三个。第 1 章提到的 TorchRL 不在这个安装选项里，本例用不到 |
| `visualizer[viser]` | 安装查看器依赖，可选 `kit`、`rerun`、`viser`。本例在 SSH 下用浏览器查看，只装 Viser；Kit 查看器由 Isaac Sim 提供，不需要额外安装 |
| 不给值（`-i`） | 等于 `all`：核心包，加可选子包 `mimic`、`teleop`，加全部学习库和查看器依赖 |
| `core` | 只装核心包 |

方括号在 bash 里是通配符，整串要用单引号括起来。按 v3.0.0 安装器源码，这一步主要做：

1. 没有 `cmake` 时用 `apt-get` 安装 `cmake` 和 `build-essential`（非 root 用户会被要求输入 sudo 密码，也可事先手动安装）。
2. 升级 pip，把 `setuptools` 限制在 82.0.0 以下。
3. 当前 torch 不是 `2.11.0+cu130` 时，卸载已有的 torch、torchvision、torchaudio，再从 `https://download.pytorch.org/whl/cu130` 安装 torch 2.11.0 和 torchvision 0.26.0。
4. 以可编辑方式逐个安装 12 个核心包及其第三方依赖，再安装所选功能的依赖，并把 Newton 固定到 1.6.1。

装完多了 Isaac Lab 的全部核心包，以及官方命令行入口 `isaaclab`（第 4 节用它列出任务）。

> **可编辑安装：** 普通安装把包文件复制进 `site-packages`；可编辑安装只登记源码目录，`import isaaclab` 直接读 `IsaacLab/source/isaaclab/` 下的源码。修改源码立即生效，不用重装；移动源码目录后登记失效，必须重装。第 6 步的工程也这样安装。

### 第 6 步：安装本例工程

`python -m pip` 用当前环境的解释器运行 pip，确保装进 `isaaclab-3.0`；`-e` 是可编辑安装。安装后 Python 能导入 `g1_locomotion`，Isaac Lab 也能通过工程 `pyproject.toml` 里登记的插件入口（让别的程序按约定名称发现本包的元数据）找到它提供的任务。修改普通源码不需要重装；移动工程目录或修改 `pyproject.toml` 的包元数据（如插件入口）后，要重新执行这条命令。

> **为什么必须加 `--no-deps`：** 工程的 `pyproject.toml` 把依赖写成 Isaac Lab 仓库根项目的名字 `isaaclab-dev`。只有 uv 能通过 `[tool.uv.sources]` 把它指向本地的 `IsaacLab/`；pip 不读这段配置，会去软件源找 `isaaclab-dev`，找不到就安装失败。`--no-deps` 让 pip 只登记本工程、不解析依赖，工程需要的包已由第 3、5 步装好。

## 4. 检查环境

四项检查：解释器、关键包版本、GPU 计算、Isaac Lab 能否找到 G1 任务。它们都不启动仿真，所以合格只说明环境装对了，不能证明 Isaac Sim 能创建场景、推进物理或渲染。先激活环境：

```bash
conda activate isaaclab-3.0
```

### 4.1 解释器与 Python 版本

```bash
which python
python --version
```

本机输出：

```text
/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python
Python 3.12.16
```

路径应在 `envs/isaaclab-3.0/` 下，版本为 3.12。如果是 `/usr/bin/python` 或别的环境，说明没有激活，后面的检查都没有意义。

### 4.2 关键包版本与源码标签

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

对照第 1 节的版本表。第三列只出现在可编辑安装的包上，显示登记的源码目录，说明读取的是工作区里的源码。`torch` 的后缀必须是 `+cu130`，否则说明 PyTorch 被别的安装覆盖了。

包版本对，不等于源码在 v3.0.0，再查源码标签：

```bash
git -C IsaacLab describe --tags
```

本机输出 `v3.0.0`。输出带 `-数字-g哈希` 后缀，说明源码已离开标签提交。

最后用 `pip check` 检查已装包之间的依赖声明是否互相满足：

```bash
python -m pip check
```

本机输出两行冲突：

```text
isaacsim-core 6.2.0.0 has requirement fsspec==2026.2.0, but you have fsspec 2026.9.0.
isaacsim-kernel 6.2.0.0 has requirement urllib3==2.7.0, but you have urllib3 2.8.0.
```

> **这两行是有意的，不要“修复”。** Isaac Sim 6.2 的两个子包把 `fsspec` 和 `urllib3` 钉在旧版本，Isaac Lab v3.0.0 在根 `pyproject.toml` 的 `[tool.uv].override-dependencies` 里有意覆盖：`fsspec>=2026.6.0` 因为 PyTorch 2.11 需要，`urllib3>=2.8.0` 因为旧版本受一项安全公告影响。`pip check` 只比对声明，不知道这层覆盖。按提示降级反而违背这两条要求。

新机器上的 `pip check` 输出可能不同：

- 第 5 步不安装根项目 `isaaclab-dev` 本身，所以通常还会多一行“g1-locomotion 需要 `isaaclab-dev` 但未安装”。工程需要的包都已装好，这一行可以忽略。本机没有它，是因为另外登记过根项目。
- `fsspec` 的覆盖只写在 uv 配置里，pip 路线不一定会升级它，这一行可能不出现。
- 根项目核心依赖里直接写了 `urllib3>=2.8.0`，所以 `urllib3` 那一行仍会出现。

除这几行以外的冲突才需要追查。

### 4.3 CUDA 计算

先用 `nvidia-smi` 看负载，本例选空闲的 7 号卡：

```bash
CUDA_VISIBLE_DEVICES=7 python -c "
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
x = torch.ones(1000, 1000, device='cuda:0')
print((x @ x).sum().item())
"
```

写在命令前的 `CUDA_VISIBLE_DEVICES=7` 只对这一条命令生效：进程只能看到物理 7 号 GPU，并把它编号为 `cuda:0`，所以代码里写 `cuda:0`。本机输出：

```text
2.11.0+cu130 13.0 True
1 NVIDIA GeForce RTX 3090
1000000000.0
```

`13.0` 是 PyTorch 构建用的 CUDA 版本，不高于驱动支持的 13.0，`True` 表示驱动和 PyTorch 配合正常；可见 GPU 只有 1 张，说明 `CUDA_VISIBLE_DEVICES` 生效。全 1 矩阵自乘，每个元素是 1000，100 万个元素求和得 10⁹，结果吻合，说明计算在 GPU 上完成且正确。这项只覆盖 PyTorch 的 CUDA 计算，不涉及 PhysX 和 Vulkan 渲染，它们在仿真启动时才由 Isaac Sim 初始化。

### 4.4 Isaac Lab 找到 G1 任务

用第 5 步装出的 `isaaclab` 命令，它的子命令 `list_envs` 列出已注册的任务，`--keyword` 只保留任务 ID 含指定字符串的行：

```bash
isaaclab list_envs --keyword G1Locomotion
```

这个子命令只导入任务包、读取注册信息，不启动 Isaac Sim，本机约 3 秒完成，不需要选 GPU，也不需要 `OMNI_KIT_ACCEPT_EULA`。本机输出：

```text
+-----------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                            Available Environments in Isaac Lab                                                            |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
| S. No. | Task Name                     | Entry Point                     | Config                                                          | RL Libraries |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
|   1    | G1Locomotion-Velocity-Flat-G1 | isaaclab.envs:ManagerBasedRLEnv | g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg | rsl_rl       |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
```

应恰好一行，任务 ID 为 `G1Locomotion-Velocity-Flat-G1`。`Config` 列指向 `g1_locomotion` 包里的环境配置类，说明 Isaac Lab 是通过第 6 步登记的工程找到它的；`RL Libraries` 为 `rsl_rl`，说明任务同时登记了 RSL-RL 的算法配置。表格为空时，先检查第 6 步是否执行过、执行后是否移动了工程目录。

这项只证明“能找到”：任务已注册，配置入口的包名和类名写对了。它没有构造环境，不能证明配置能实例化、G1 模型能加载或物理能运行。

四项都合格，环境就搭好了。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)
