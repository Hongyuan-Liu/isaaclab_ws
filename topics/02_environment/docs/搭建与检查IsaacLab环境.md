# 搭建与检查Isaac Lab环境

## 1. 本节目标与操作选择

本节解决两个问题：软件分别装在哪里，以及怎样逐层判断环境是否可用。

- **当前服务器已经配置完成**：阅读安装原理，直接执行第5节的检查，不重复安装。
- **在新机器上配置**：确认系统条件，取得源码，再按第4节顺序安装。

本章提供两个检查工具，不创建训练工程、不注册学习任务。检查分别覆盖解释器与包、CUDA、PhysX启动、显示连接；某一层通过，只能证明这一层的结果。

## 2. 软件装在哪里

Conda创建一个独立的Python环境，环境中有自己的解释器和site-packages目录。激活环境会改变当前终端使用的Python与命令路径。

`python -m pip`表示使用这个Python运行pip。因此先激活环境，再安装包，才能把包装进目标环境。

| 内容 | 存放位置 | 安装/使用方式 |
| --- | --- | --- |
| Python解释器 | Conda环境的`bin/python` | 创建并激活`isaaclab-3.0` |
| Isaac Sim运行时 | 该环境的site-packages | pip安装Isaac Sim 6.2 |
| Isaac Lab源码 | 工作区`IsaacLab/` | Git子模块取得固定源码，再可编辑安装 |
| 框架包的安装记录 | 该环境的site-packages | 将包名、入口与源码位置接入Python环境 |
| 训练工程 | 例如`projects/g1_locomotion/` | 框架就绪后，再安装这个工程包 |
| 驱动及系统图形库 | 操作系统与本机配置 | 为CUDA、Vulkan和EGL提供运行条件 |

**可编辑安装**保留源码位置，Python直接使用该目录中的代码；普通代码修改无需重新安装。目录移动或包入口元数据改变后，要重新安装对应包，更新路径或入口。

Git克隆只取得文件。安装训练工程包也不等于安装整个仿真环境。本课程先安装仿真运行时和框架，再接入任务工程。

## 3. 安装前需要什么

以下安装步骤针对Linux x86_64，假设Conda已安装，且当前终端可以执行`conda activate`。

- Python使用3.12；Isaac Sim的Linux pip包要求GLIBC 2.35或更新版本。
- 需要受支持的NVIDIA GPU和驱动。本标签使用CUDA 13.0版PyTorch，驱动要求以[本标签官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)为准。
- 系统需具备所用后端需要的图形运行条件；远程桌面能打开普通窗口，不代表Isaac Sim图形加速已经可用。
- 已取得本仓库及固定的IsaacLab子模块，方法见[根README](../../../README.md#获取仓库与官方源码)。

`nvidia-smi`是NVIDIA驱动提供的状态工具，显示物理GPU编号、显存和负载。安装或运行前先检查：

```bash
nvidia-smi
```

它能工作，表示驱动状态可查询；还需要用当前Python实际运行CUDA和仿真检查。它显示的CUDA版本也不能代替当前环境中PyTorch的CUDA构建版本。

## 4. 新机器首次安装

所有命令从工作区根目录执行。以下命令只用于首次安装，当前服务器跳到第5节。

### 4.1 创建环境并确认解释器

`conda create`创建环境，`-n`指定名称，`python=3.12`指定Python版本；激活后再安装软件：

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
python -c "import sys; print(sys.executable)"
python -m pip install --upgrade pip
```

解释器路径应位于`envs/isaaclab-3.0/bin/python`。路径仍指向系统Python时，先处理激活问题，不继续安装。

### 4.2 安装Isaac Sim

Isaac Sim提供本课程的仿真运行时。固定版本后，使用NVIDIA包索引安装：

```bash
python -m pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

`all`选择完整功能依赖，`extscache`安装扩展缓存，额外索引用于取得NVIDIA发布的包。这里使用pip版，不另外下载独立Isaac Sim安装包，也不建立`_isaac_sim`链接。

### 4.3 安装Isaac Lab源码与训练依赖

`IsaacLab/isaaclab.sh`是本标签提供的官方入口脚本。`--install`安装框架核心子包并选择额外依赖：

```bash
bash IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

安装目标是已激活的Conda环境。它将`IsaacLab/source/`中的核心子包可编辑安装到环境，并处理固定版本的PyTorch与公共依赖；两个选择项分别补齐RSL-RL和Viser。

本标签使用PyTorch 2.11.0/cu130、TorchVision 0.26.0/cu130和RSL-RL 5.5.1。安装器如果检测到uv，会使用`uv pip`操作当前环境，不会因此切换为另一个Python环境。

该脚本在v3.0.0仍可用，但官方已标记后续将移除。此处按固定源码使用；官方CLI各项功能在专题03介绍。

### 4.4 复现本机依赖组合

本服务器安装后还固定过下面的兼容组合。复现本机环境时，在前面步骤完成后执行；这些值不是所有Isaac Lab工程的通用要求：

```bash
python -m pip install "numba==0.64.0" "llvmlite==0.46.0" "click==8.3.3" "huggingface-hub==1.16.1"
python -m pip install "fsspec==2026.9.0" "urllib3==2.8.0"
```

本机记录位于`/home/liuhongyuan/.isaaclab/install_profile.yaml`。其中fsspec、urllib3采用Isaac Lab覆盖要求，与Isaac Sim元数据中的固定版本不同，`python -m pip check`会报告相应声明冲突。不能通过重新安装全部依赖来消除提示，再假定框架版本仍保持不变。

### 4.5 确认官方入口已经安装

安装完成后，环境中会出现`isaaclab`命令。这里仅查看帮助，确认入口可以运行：

```bash
isaaclab --help
```

出现帮助不代表物理或显示已验证。先完成下面的分层检查，工程生成和任务使用留到后续专题。

## 5. 当前环境分层检查

先激活已有环境：

```bash
conda activate isaaclab-3.0
```

### 5.1 解释器、包版本和源码位置

运行本章的[元数据检查工具](../environment_check/check_environment.py)：

```bash
python topics/02_environment/environment_check/check_environment.py
```

工具使用Python标准库读取安装元数据，不导入Isaac Sim运行时、不访问GPU。它检查：

- Python为3.12，当前环境名为`isaaclab-3.0`。
- Isaac Sim、核心Isaac Lab/PhysX/RL包、PyTorch/TorchVision和RSL-RL的课程版本。
- 三个框架包是可编辑安装，并指向当前工作区的源码目录。
- 官方框架提交与本课程固定提交一致。

每项输出`PASS`或`FAIL`。全部通过时退出码为0，否则为1；它没有检查全部依赖、GPU、物理或显示。

整体发行版本是v3.0.0，核心`isaaclab`包的版本是28.0.0。子包分别发布版本号，不能只看一个子包数字判断发行标签。

### 5.2 用PyTorch实际执行CUDA

`CUDA_VISIBLE_DEVICES=7`让该进程只看到物理GPU7，因此进程内使用`cuda:0`。测试前按实际负载选择GPU；改变物理编号后，进程内仍可使用0。

下面创建一个GPU张量，再把结果读回。它会实际初始化CUDA，但不启动仿真：

```bash
CUDA_VISIBLE_DEVICES=7 python -c "import torch; x = torch.ones(1, device='cuda:0'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), x.item())"
```

应输出当前PyTorch版本、CUDA构建版本、所选GPU名称和`1.0`。能分配并读回这个张量，才证明当前Python与CUDA路径可执行这项计算。

### 5.3 初始化PhysX并运行限定步数

[物理检查工具](../environment_check/check_simulation.py)固定创建Isaac Sim PhysX空场景，默认运行10个物理步后退出。它是本章检查工具，不是训练入口：

```bash
export OMNI_KIT_ACCEPT_EULA=yes
CUDA_VISIBLE_DEVICES=7 python topics/02_environment/environment_check/check_simulation.py --device cuda:0 --viz none
```

许可变量表示**接受NVIDIA软件许可**，允许无交互启动。`--device cuda:0`选择进程内设备，`--viz none`关闭查看器；Isaac Sim PhysX运行时仍会启动。

完整运行应打印完成`10/10`步，退出码为0；限定步数未完成则返回1。物理步长为0.005秒，因此推进0.05秒仿真时间；实际启动和运行耗时不是0.05秒。

本工具没有机器人，不测试关节、接触或策略表现。脚本只负责配置后端、启动、reset和有限步step；这些仿真接口在场景专题展开。

### 5.4 分别检查显示连接

显示沿用同一个物理检查脚本。`--steps`为物理步数，默认10；设置为0则持续运行，便于人工观察和连接浏览器，负数会在启动前报错。按Ctrl+C中断会退出并返回130，区别于自动运行完成的0。

**远程桌面Kit窗口**：在支持GPU图形加速的远程桌面终端运行：

```bash
CUDA_VISIBLE_DEVICES=7 python topics/02_environment/environment_check/check_simulation.py --device cuda:0 --viz kit --steps 0
```

看到空视口只验证窗口与当前空场景显示，不证明机器人资源能加载。此项需要在远程桌面实际观察；普通SSH终端不能代替该桌面会话。

**Viser浏览器**：在服务器启动：

```bash
CUDA_VISIBLE_DEVICES=7 python topics/02_environment/environment_check/check_simulation.py --device cuda:0 --viz viser --steps 0
```

Viser是运行在服务器上的浏览器三维查看器，默认端口8080，以终端打印的实际URL为准。再在本地电脑建立SSH隧道：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 24022 liuhongyuan@120.224.26.55
```

浏览器打开[http://127.0.0.1:8080](http://127.0.0.1:8080)。若终端打印了其他端口，将隧道两端和浏览器端口一起修改。本章为空场景，页面连接与场景坐标显示不等于机器人可视化已验证。结束时在服务器按Ctrl+C，关闭浏览器不会停止物理程序。

## 6. 两个检查工具怎样实现

工具放在`environment_check/`，无需pip安装。它们分别检查元数据和运行时；本章没有训练任务，因此不生成空的src工程。

| 工具 | 实现职责 | 不包含的检查 |
| --- | --- | --- |
| check_environment.py | 通过sys读取解释器，通过importlib.metadata读取版本与direct_url.json，通过Git核对提交 | 不执行GPU计算，不证明所有依赖兼容 |
| check_simulation.py | 用PhysxCfg声明后端、launch_simulation启动运行时，SimulationContext执行reset与限定步数的step | 不加载机器人，不创建学习算法 |

元数据工具根据自身文件位置计算工作区路径，再检查包记录的源码位置。因此，换位置克隆但仍沿用旧可编辑安装时，它会报告源码不匹配。

物理工具使用官方`add_launcher_args`提供设备和查看器参数，示例自己只增加步数选项；所有导入位于文件头部。默认关闭查看器，Kit和Viser不另建一套物理循环。

## 7. 常见问题按层定位

| 现象 | 先检查什么 |
| --- | --- |
| 包没有找到，或版本与记录不同 | 当前Python路径、Conda激活结果、该环境的pip元数据 |
| 源码路径仍指向旧工作区 | 对应包的可编辑安装记录；移动目录后重新安装该包 |
| CUDA张量创建失败 | GPU可见编号、驱动与PyTorch的CUDA构建、实际错误信息 |
| 包与CUDA通过，Isaac Sim启动失败 | 第一处致命错误、图形库/插件路径、许可和运行时依赖 |
| PhysX空场景通过，Kit没有窗口 | 是否在远程桌面终端、桌面GPU加速与显示配置 |
| 物理程序运行，浏览器连不上 | 程序是否已退出、服务器端口、SSH隧道和浏览器地址 |

当前服务器的`.runtime/`及Conda激活/退出钩子用于补充Vulkan/EGL/NVIDIA用户态库。它们含本机绝对路径，不随Git分发；保留现有文件，不重建setup目录。新机器应准备自己的驱动与图形运行环境。

检查失败时保留首次错误、命令、版本和设备编号，先定位所属层。不要通过连续升级包尝试消除所有提示。

## 8. 本次实际验证

本次沿用现有环境，使用物理GPU7（RTX 3090），未执行安装命令。

| 检查 | 实际结果 | 能说明什么 |
| --- | --- | --- |
| 当前Conda元数据 | 核心版本、源码路径、框架提交通过，退出0 | 所查项目符合课程基线 |
| 系统Python对照 | Python 3.10及缺失包被报告，退出1 | 能识别用错解释器的情况 |
| 非法步数 | `--steps -1`报错，退出2 | 参数在仿真启动前被拒绝 |
| 退出码回归 | 模拟Kit快速退出的3项检查通过 | 未完成限定步数返回1，完成或持续模式正常关闭返回0 |
| CUDA张量 | PyTorch 2.11.0+cu130、CUDA 13.0，读回1.0 | 当前Python可以执行这项GPU计算 |
| 无显示PhysX | 完成10/10步、推进0.050秒，退出0 | 运行时初始化与空场景步进通过 |
| Viser | HTTP 200，收到WebSocket初始消息，主动中断后退出130 | 页面/消息连接及本次退出流程通过 |
| Kit窗口 | 未人工验证 | 仍需在远程桌面观察 |

Viser连接测试没有代替人工画面检查。启动日志中仍有Protobuf重复注册、无X显示、Ujitso接口版本及Fabric变换更新回退CPU等提示，原因未逐项定位；本次检查完成不代表这些提示已解决。

新机器全量安装、机器人动力学、训练与策略效果不在本次验收范围。详细证据见[本章验证记录](../../../work_records/02_environment/VALIDATION.md)。

## 9. 练习与验收

1. 找出当前Python解释器路径和Isaac Lab实际源码目录，说明二者为何不在同一个位置。
2. 说明克隆仓库、安装框架、安装任务包分别完成什么。
3. 若元数据全部通过但CUDA分配失败，应先检查哪一层？
4. 若无显示物理检查通过，是否已证明Kit窗口、Viser连接和G1运动正常？

参考要点：可编辑安装保留源码位置；Git取得文件、框架安装提供运行接口、任务包提供任务定义与入口；CUDA失败先查设备/驱动/构建；物理、显示连接和机器人行为各自验证。

完成本章后，应能说明安装顺序并定位上述问题。下一章学习[官方命令及Manager-based/Direct工作流](../../03_cli_workflows/docs/使用官方命令并认识任务工作流.md)。

## 10. 核对依据

- [官方安装说明源码](../../../IsaacLab/docs/source/isaaclab/installation.rst)与[安装器](../../../IsaacLab/source/isaaclab/isaaclab/cli/commands/install.py)：安装顺序与依赖选择。
- [根依赖配置](../../../IsaacLab/pyproject.toml)：PyTorch、RSL-RL和覆盖要求。
- [官方空场景示例](../../../IsaacLab/scripts/tutorials/00_sim/create_empty.py)：启动与步进方式；本章检查另设有限步数并显式选择PhysX。
- 本机`/home/liuhongyuan/.isaaclab/install_profile.yaml`：既有安装与兼容组合；具体API以固定v3.0.0源码为准。
