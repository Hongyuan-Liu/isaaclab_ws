# 搭建与检查Isaac Lab环境

## 1. 本节目标

本节带你从零搭建Isaac Lab运行环境，并逐项验证安装结果。流程是：认识安装环境与方式（第2节）→ 创建并激活虚拟环境（第3节）→ 安装Isaac Sim（第4节）→ 下载并安装Isaac Lab源码（第5节）→ 检查（第6节）。

本文安装的目标版本组合如下，第6节按此表比对：

| 组件 | 版本 |
| --- | --- |
| Python | 3.12 |
| Isaac Sim（isaacsim） | 6.2.0.0 |
| Isaac Lab发行标签 | v3.0.0 |
| isaaclab核心包 | 28.0.0 |
| isaaclab-physx | 8.0.0 |
| isaaclab-rl | 1.5.1 |
| PyTorch（torch） | 2.11.0+cu130 |
| TorchVision（torchvision） | 0.26.0+cu130 |
| RSL-RL（rsl-rl-lib） | 5.5.1 |

子包分别发布版本号，不能只看一个子包数字判断发行标签。Isaac Sim版本随Isaac Lab标签确定，方法见第4节。

## 2. 安装环境与方式

本文记录在一台Linux服务器上的安装过程，所用机器配置为：

| 项目 | 本机情况 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 LTS（x86_64），内核5.15 |
| GLIBC | 2.35 |
| GPU | 8×NVIDIA GeForce RTX 3090 |
| 驱动 | 595.99.02（驱动支持CUDA 13.2） |

`nvidia-smi`是NVIDIA驱动提供的状态工具，显示物理GPU编号、显存、驱动版本和负载。安装前先检查驱动与GPU可见：

```bash
nvidia-smi
```

正常输出说明驱动状态可查询。其中的CUDA版本是驱动支持的版本；PyTorch实际使用的CUDA构建版本在第6节查看，两者可以不同。

**安装方式选择Conda**：Conda环境提供独立的Python解释器和依赖隔离，与系统Python互不影响。环境由三部分配合：

- **Conda环境**：提供Python 3.12解释器和包管理，本文创建名为`isaaclab-3.0`的环境。
- **Isaac Sim**：仿真运行时，通过pip安装到Conda环境中。
- **Isaac Lab**：框架源码，提供任务配置、训练和策略演示等接口，以可编辑方式安装到Conda环境。

Git克隆只取得源码文件，不会自动安装Python包或Isaac Sim运行时，因此后面要分别安装。

## 3. 创建并激活虚拟环境

用`conda create`创建环境，`-n`指定环境名称，`python=3.12`指定Python版本；随后激活：

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
```

激活后，后续安装命令都在该环境中执行。解释器路径与包版本在第6节统一检查。

## 4. 安装Isaac Sim

**先确定与Isaac Lab匹配的Isaac Sim版本**。Isaac Sim版本必须与Isaac Lab版本对应，不能随意选择：打开[官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)，页首徽章和安装命令中标明了该Isaac Lab版本支持的Isaac Sim版本。本文的Isaac Lab v3.0.0对应**Isaac Sim 6.2.0.0**（官方明确5.1及更早版本不支持）。换用其他Isaac Lab标签时，按同样方式重新确认对应版本，不要沿用本文数字。

通过pip安装该版本，并添加NVIDIA包索引获取相关依赖：

```bash
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

`all`选择完整功能依赖，`extscache`安装扩展缓存。采用pip方式后，无需另外下载独立Isaac Sim安装包或建立`_isaac_sim`链接。首次启动Isaac Sim需接受NVIDIA软件许可；无交互环境可设置`OMNI_KIT_ACCEPT_EULA=yes`表示接受。

## 5. 下载并安装Isaac Lab源码

取得Isaac Lab v3.0.0源码。可以直接克隆官方仓库并检出标签：

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

本工作区已用Git子模块将源码固定在`IsaacLab/`目录；若子模块为空，在工作区根目录执行`git submodule update --init --recursive`取得。源码放在哪个目录由你决定，下面以`IsaacLab/`为例。

进入源码目录，运行官方入口脚本`isaaclab.sh`安装。`--install`（简写`-i`）安装框架核心子包并选择额外依赖：

```bash
cd IsaacLab
bash isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

脚本使用已激活的Conda环境，将核心子包**可编辑安装**，并安装第1节表中的CUDA 13.0版PyTorch及公共依赖；Isaac Sim已在上一步装好，不会重装。`rl[rsl-rl]`选择RSL-RL训练库，`visualizer[viser]`补齐Viser浏览器查看器依赖。安装器检测到uv时可能通过`uv pip`安装，目标仍是当前Conda环境。`isaaclab.sh`在v3.0.0仍可使用，官方已标记将在更新版本移除。

可编辑安装让Python直接使用源码目录中的代码，普通代码修改后无需重装；移动源码目录或修改包入口声明后，需重新安装对应包。

完成上述安装后，还需固定以下依赖版本：

```bash
pip install "numba==0.64.0" "llvmlite==0.46.0" "click==8.3.3" "huggingface-hub==1.16.1"
pip install "fsspec==2026.9.0" "urllib3==2.8.0"
```

fsspec和urllib3是Isaac Lab的有意覆盖，与Isaac Sim声明的固定版本不同，`pip check`会报告这两项冲突；不要为消除提示重新解析全部依赖，改变已验证的版本组合。

## 6. 安装后的检查

先确认环境已激活（`conda activate isaaclab-3.0`）。

### 6.1 确认解释器、包版本与命令入口

`python -c`执行引号内的Python语句，`pip show`读取已安装包的版本及位置；`isaaclab`是安装后提供的官方命令入口，用于发现任务、训练和策略演示，`--help`查看帮助：

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
pip show isaacsim isaaclab isaaclab-physx isaaclab-rl torch torchvision rsl-rl-lib
isaaclab --help
```

检查以下结果：

- 解释器位于`envs/isaaclab-3.0/bin/python`，Python版本为3.12。
- 各包`Version`与第1节版本表一致。
- Isaac Lab相关包的`Editable project location`指向当前源码位置；`Location`是安装元数据的位置，两者可以不同。
- `isaaclab --help`正常打印帮助，说明命令入口可用。

### 6.2 用PyTorch实际执行CUDA

`CUDA_VISIBLE_DEVICES=7`使本进程只使用物理GPU7，并将它编号为`cuda:0`。下面示例使用GPU7，运行前按实际负载选择物理GPU；只选一块时，进程内编号始终为0。通过PyTorch在GPU上创建一个值为1的张量再读回，检查CUDA是否可用：

```bash
CUDA_VISIBLE_DEVICES=7 python -c "import torch; x = torch.ones(1, device='cuda:0'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), x.item())"
```

正常输出应包含PyTorch版本、CUDA构建版本、GPU名称和`1.0`。`torch.version.cuda`是PyTorch的CUDA构建版本（本文为13.0），与`nvidia-smi`显示的驱动支持版本可以不同。

本节检查覆盖解释器、包版本、命令入口和CUDA计算；完整仿真及训练仍需实际运行任务验证。

## 7. 常见安装问题

| 现象 | 先检查什么 |
| --- | --- |
| 包没有找到，或版本与记录不同 | 当前Python路径、Conda激活结果、该环境的pip元数据 |
| 源码路径仍指向旧目录 | 对应包的可编辑安装记录；按第5节重新安装该包 |
| CUDA张量创建失败 | GPU可见编号、驱动与PyTorch的CUDA构建、实际错误信息 |
| `isaaclab`命令找不到 | 是否激活目标环境、Isaac Lab安装是否完成 |
| `pip check`报告冲突 | 具体包和版本约束；区分第5节已说明的覆盖项与其他冲突 |

检查失败时，记录首条错误、运行命令、包版本和设备编号，再按上表定位原因。直接升级多个包会改变环境，增加排查难度。

## 8. 完成标准

- 能说明安装顺序：创建并激活环境 → 按Isaac Lab版本确定并安装Isaac Sim → 下载源码并可编辑安装Isaac Lab。
- 能区分Conda环境、Isaac Sim运行时与Isaac Lab源码的职责。
- 能用命令确认当前解释器、包版本、可编辑源码路径和CUDA计算结果。

## 9. 官方参考资料

- [Isaac Lab v3.0.0安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：系统要求、Isaac Sim版本对应、安装方式与验证。
- [Isaac Lab v3.0.0官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)：本文所用安装脚本和依赖配置的版本依据。