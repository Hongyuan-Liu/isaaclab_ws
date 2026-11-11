# 搭建与检查Isaac Lab环境

## 1. 本节目标与操作选择

本节介绍环境的组成、安装顺序和基本检查方法。

本文使用Conda环境`isaaclab-3.0`，其中安装Python 3.12、Isaac Sim 6.2和Isaac Lab v3.0.0，物理后端为PhysX。

- **当前服务器已经配置完成**：阅读安装原理，直接执行第5节的检查，不重复安装。
- **在新机器上配置**：确认系统条件，取得源码，再按第4节顺序安装。

## 2. 软件装在哪里

Conda环境包含独立的Python解释器和存放软件包的`site-packages`目录。激活后，当前终端会优先使用该环境的Python和命令。

`python -m pip`使用当前Python运行pip。先激活目标环境，再执行安装命令，包就会安装到该环境中。

| 内容 | 存放位置 | 安装/使用方式 |
| --- | --- | --- |
| Python解释器 | Conda环境的`bin/python` | 创建并激活`isaaclab-3.0` |
| Isaac Sim运行时 | 该环境的site-packages | pip安装Isaac Sim 6.2 |
| Isaac Lab源码 | 工作区`IsaacLab/` | Git子模块取得固定源码，再可编辑安装 |
| 框架包的安装记录 | 该环境的site-packages | 将包名、入口与源码位置接入Python环境 |
| 驱动及系统图形库 | 操作系统与本机配置 | 为CUDA、Vulkan和EGL提供运行条件 |

**可编辑安装**让Python直接使用源码目录中的代码，普通代码修改后无需重装。移动源码目录或修改包入口声明后，需重新安装对应包，更新路径和入口记录。

Git克隆只取得源码文件，不会自动安装Python包或Isaac Sim运行时。

## 3. 安装前需要什么

以下步骤适用于Linux x86_64，要求已安装Conda，且当前终端能够执行`conda activate`。

- Python使用3.12；Isaac Sim的Linux pip包要求GLIBC 2.35或更新版本。
- 需要受支持的NVIDIA GPU和驱动。本标签使用CUDA 13.0版PyTorch，驱动要求以[本标签官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)为准。
- 系统需具备所用后端需要的图形运行条件；远程桌面能打开普通窗口，不代表Isaac Sim图形加速已经可用。
- 已取得工作区及其固定的IsaacLab子模块。若子模块为空，在工作区根目录执行`git submodule update --init --recursive`。

`nvidia-smi`是NVIDIA驱动提供的状态工具，显示物理GPU编号、显存和负载。安装或运行前先检查：

```bash
nvidia-smi
```

正常输出说明驱动状态可查询。其中的CUDA版本表示驱动支持的版本；PyTorch自身使用的CUDA构建版本需在Python中查看。

## 4. 新机器首次安装

以下命令用于新机器首次安装，均从工作区根目录执行。当前服务器已经配好环境，直接进行第5节的检查。

### 4.1 创建环境并确认解释器

先用`conda create`创建环境，其中`-n`指定环境名称，`python=3.12`指定Python版本。随后激活环境，查看解释器路径并更新pip：

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
python -c "import sys; print(sys.executable)"
python -m pip install --upgrade pip
```

输出的解释器路径应指向`envs/isaaclab-3.0/bin/python`。若仍是系统Python，先确认环境是否正确激活，再继续安装。

### 4.2 安装Isaac Sim

Isaac Sim提供仿真运行时。下面通过pip安装固定的6.2版本，并添加NVIDIA包索引以获取相关依赖：

```bash
python -m pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

`all`选择完整功能依赖，`extscache`安装扩展缓存。采用这种pip安装方式后，无需另外下载独立Isaac Sim安装包或建立`_isaac_sim`链接。

### 4.3 安装Isaac Lab源码与训练依赖

`IsaacLab/isaaclab.sh`是本标签提供的官方入口脚本。`--install`安装框架核心子包并选择额外依赖：

```bash
bash IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

脚本使用已激活的Conda环境，将`IsaacLab/source/`中的核心子包可编辑安装，并安装固定版本的PyTorch及公共依赖。`rl[rsl-rl]`选择RSL-RL训练库，`visualizer[viser]`补齐Viser浏览器查看器依赖。

v3.0.0使用PyTorch 2.11.0/cu130、TorchVision 0.26.0/cu130和RSL-RL 5.5.1。安装器检测到uv时，可能通过`uv pip`安装包，目标仍是当前Conda环境。

`isaaclab.sh`在v3.0.0仍可使用，但官方已标记将在更新版本移除。本文按v3.0.0提供安装命令。

### 4.4 复现本机依赖组合

本服务器还固定了以下依赖版本。需要复现相同环境时，在上述安装完成后执行；其他环境应按自身的兼容要求选择版本：

```bash
python -m pip install "numba==0.64.0" "llvmlite==0.46.0" "click==8.3.3" "huggingface-hub==1.16.1"
python -m pip install "fsspec==2026.9.0" "urllib3==2.8.0"
```

其中，fsspec和urllib3采用Isaac Lab的依赖覆盖要求，与Isaac Sim声明的固定版本不同，因此`python -m pip check`会报告这两项冲突。排查时需保留这一区别，避免为消除提示而重新解析全部依赖，改变已验证的版本组合。

### 4.5 确认官方入口已经安装

安装完成后，当前环境会提供官方`isaaclab`命令。执行`--help`查看帮助，确认命令入口可用：

```bash
isaaclab --help
```

正常打印帮助后，再检查包的安装信息和CUDA计算能力。

## 5. 安装后的基本检查

先激活已有环境：

```bash
conda activate isaaclab-3.0
```

### 5.1 确认解释器与包的安装位置

直接使用Python和pip查看信息。`python -c`执行引号内的Python语句，`pip show`读取已安装包的版本及位置：

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
python -m pip show isaacsim isaaclab isaaclab-physx isaaclab-rl torch torchvision rsl-rl-lib
```

检查以下结果：

- 解释器位于`envs/isaaclab-3.0/bin/python`，Python版本为3.12。
- 包版本与本文安装组合一致。
- Isaac Lab相关包的`Editable project location`指向当前源码位置。`Location`是安装元数据的位置，两者可以不同。

整体发行版本是v3.0.0，核心`isaaclab`包的版本是28.0.0。子包分别发布版本号，不能只看一个子包数字判断发行标签。

### 5.2 用PyTorch实际执行CUDA

`CUDA_VISIBLE_DEVICES=7`使本进程只使用物理GPU7，并将它编号为`cuda:0`。运行前按实际负载选择物理GPU；只选一块时，进程内编号始终为0。

下面通过PyTorch在GPU上创建一个值为1的张量，再将结果读回，以检查CUDA是否可用：

```bash
CUDA_VISIBLE_DEVICES=7 python -c "import torch; x = torch.ones(1, device='cuda:0'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), x.item())"
```

正常输出应包含PyTorch版本、CUDA构建版本、GPU名称和`1.0`，说明当前Python环境能够完成这项GPU计算。

本节检查覆盖解释器、包信息、命令入口和CUDA计算；完整仿真及训练仍需实际运行任务验证。

## 6. 常见安装问题

| 现象 | 先检查什么 |
| --- | --- |
| 包没有找到，或版本与记录不同 | 当前Python路径、Conda激活结果、该环境的pip元数据 |
| 源码路径仍指向旧工作区 | 对应包的可编辑安装记录；移动目录后重新安装该包 |
| CUDA张量创建失败 | GPU可见编号、驱动与PyTorch的CUDA构建、实际错误信息 |
| `isaaclab`命令找不到 | 是否激活目标环境、Isaac Lab安装是否完成 |
| `pip check`报告冲突 | 具体包和版本约束；区分本文已说明的覆盖项与其他冲突 |

当前服务器通过Conda激活/退出钩子补充Vulkan/EGL/NVIDIA用户态库。这些是本机配置，不随Git分发；新机器应准备自己的驱动与图形运行环境。

检查失败时，记录首条错误、运行命令、包版本和设备编号，再按上表定位原因。直接升级多个包会改变环境，增加排查难度。

## 7. 完成标准

- 能区分Conda环境、Isaac Sim运行时与Isaac Lab源码的职责和安装位置。
- 能说明安装顺序：创建并激活环境 → 安装Isaac Sim → 可编辑安装Isaac Lab及所需依赖。
- 能用命令确认当前解释器、包版本、可编辑源码路径和CUDA计算结果。

## 8. 官方参考资料

- [Isaac Lab v3.0.0安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：系统要求、Python环境与安装方式。
- [Isaac Lab v3.0.0官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)：本文所用安装脚本和依赖配置的版本依据。
