# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上创建 Conda 环境，依次装好 Isaac Sim、Isaac Lab 和本例工程。命令都从工作区根目录执行。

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

`CUDA Version: 13.0` 表示这个驱动最高能运行 CUDA 13.0 编译的程序，不表示装了 CUDA 13.0 工具包。pip 版 PyTorch 自带 CUDA 运行库，本例的 `torch 2.11.0+cu130` 是 CUDA 13.0 构建，只看驱动支持的 CUDA 版本，与系统里另装的 CUDA 工具包无关（本例服务器 `/usr/local` 下是 CUDA 12.x，不影响）。GPU 列表还显示各卡的显存占用，运行 GPU 任务前先看负载，选空闲的卡。

## 2. 要安装的软件

Isaac Lab v3.0.0 决定了它依赖的其余软件版本，所以只需要选三个版本：Python 3.12、Isaac Sim 6.2.0.0、Isaac Lab v3.0.0。PyTorch、RSL-RL、Viser 等不用自己选，由第 5 步的安装器随 Isaac Lab 装入。“由哪一步装入”指第 3 节的六步。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| Python（Conda 环境 `isaaclab-3.0`） | 3.12 | 隔离的解释器和包目录 | 第 1、2 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 3 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 4 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL、Viser 等 | 跟随 Isaac Lab | 环境与任务框架、官方任务；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练；浏览器查看器 | 第 5 步自动安装 |
| `g1_locomotion` | 0.1.0 | 本例工程：G1 资产与速度任务 | 第 6 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，所以先选 Isaac Lab 版本，再按它装 Isaac Sim。这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`，也就是第 3 步命令里的那一串。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 3. 六步安装

下面六步对应官方安装说明中“在 Python 环境中用 pip 安装 Isaac Sim”的路线，环境管理用 Conda。官方在这条路线里另列了一条 PyTorch 安装命令，第 5 步的安装器会装固定版本的 PyTorch，所以这里省略。每一步先给命令，再说明。

### 第 1 步：创建 Conda 环境

```bash
conda create -n isaaclab-3.0 python=3.12
```

`conda create` 新建一个独立环境，`-n` 指定名称，`python=3.12` 指定解释器版本：Isaac Lab 3.0 要求 3.12，本例工程声明只接受 `>=3.12,<3.13`。

### 第 2 步：激活环境

```bash
conda activate isaaclab-3.0
```

激活把环境的 `bin/` 放到 `PATH` 最前面，并执行 `etc/conda/activate.d/` 下的激活钩子。后续每一步，以及以后每次开新终端运行本教程的命令，都要先激活。

> **注：工作区的激活钩子。** 本工作区的 Conda 环境里有一个本地钩子 `zz_isaaclab3_runtime.sh`，把工作区 `.runtime/` 下的 Vulkan、EGL/OpenGL 图形库加到 `LD_LIBRARY_PATH`，并设置 `VK_ICD_FILENAMES` 等变量。它只在 `conda activate` 时生效，直接用绝对路径调用环境里的 `python` 会跳过它，启动 Isaac Sim 就找不到图形库。这是为无桌面服务器补充的本地文件，不是官方安装器生成的；按官方流程装好驱动的机器不需要它。

### 第 3 步：安装 Isaac Sim

```bash
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

Isaac Sim 的 pip 包发布在 NVIDIA 自己的源上，所以用 `--extra-index-url https://pypi.nvidia.com` 在默认 PyPI 之外再加这个源。方括号里是附加组件：`all` 装全部组件包，`extscache` 附带预缓存的 Kit 扩展；`==6.2.0.0` 是 Isaac Lab v3.0.0 配套的版本，见第 2 节。整串用双引号括起来，防止 shell 把方括号当通配符。

要单独装这一步，是因为第 5 步的安装器只有在选项里显式写了 `isaacsim` 才会装它。

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

### 第 4 步：取得 Isaac Lab 源码

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

`git clone` 把官方仓库复制到当前目录下的 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。在工作区根目录执行，源码落在 `IsaacLab/`，后两步的相对路径依赖这个位置。

### 第 5 步：安装 Isaac Lab 及所需功能

```bash
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

安装项说明：

| 选项及本例取值 | 作用 |
| --- | --- |
| `rl[rsl-rl]` | 安装强化学习库的依赖。方括号选具体的库，可选 `rsl-rl`、`skrl`、`sb3`、`rl-games`，不写方括号装全部四个。RSL-RL 已在核心依赖里，写它是为了明确本例用的库，并排除另外三个。第 1 章提到的 TorchRL 不在这个安装选项里，本例用不到 |
| `visualizer[viser]` | 安装查看器依赖，可选 `kit`、`rerun`、`viser`。本例在 SSH 下用浏览器查看，只装 Viser；Kit 查看器由 Isaac Sim 提供，不需要额外安装 |

### 第 6 步：安装本例工程

```bash
pip install --no-deps -e projects/g1_locomotion
```

`-e` 是可编辑安装。安装后 Python 能导入 `g1_locomotion`，Isaac Lab 也能通过工程 `pyproject.toml` 里登记的插件入口（让别的程序按约定名称发现本包的元数据）找到它提供的任务。修改普通源码不需要重装；移动工程目录或修改 `pyproject.toml` 的包元数据（如插件入口）后，要重新执行这条命令。

> **为什么必须加 `--no-deps`：** 工程的 `pyproject.toml` 把依赖写成 Isaac Lab 仓库根项目的名字 `isaaclab-dev`。只有 uv 能通过 `[tool.uv.sources]` 把它指向本地的 `IsaacLab/`；pip 不读这段配置，会去软件源找 `isaaclab-dev`，找不到就安装失败。`--no-deps` 让 pip 只登记本工程、不解析依赖，工程需要的包已由第 3、5 步装好。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
