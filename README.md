# Isaac Lab 3.0 学习工作区

循序渐进学习机器人仿真与机器人学习：从创建工程、加载和控制G1，到编写强化学习任务、PPO训练、评估和演示。教程使用中文，结合可运行代码与必要的源码阅读，以Manager-based为主线。

## 学习与工程入口

- [专题目录](topics/README.md)：14个专题及各自工程，覆盖框架与环境、Manager-based任务实现、训练分析、策略演示和独立扩展。从[专题01：认识Isaac Lab 3.0](topics/01_isaaclab_overview/docs/认识IsaacLab3.0.md)开始顺序学习；实际运行范围见[课程验收](work_records/course_completion/VALIDATION.md)。
- [G1平地速度跟踪工程](projects/g1_locomotion/README.md)：独立训练工程，包含训练、续训、策略演示、Kit/Viser可视化和录制命令。
- [专题编写规范](topics/专题编写规范.md)：教程组织、接口讲解和代码约定。
- [工作记录](work_records/README.md)：专题规划、验收结论与维护工具。

专题训练与短验证用于学习和检查流程，不能据此认定机器人已经学会稳定站立或行走。具体能力与验证范围以各专题和工程文档为准。

## 目录与版本

```text
isaaclab_ws/
├── IsaacLab/       # 官方框架Git子模块，固定v3.0.0
├── topics/         # 专题教程及各自独立工程
├── projects/       # 独立机器人学习工程
├── work_records/   # 规划、可读验证记录、图表与工具
└── AGENTS.md       # 工作区开发约定
```

需要代码的专题在`topics/NN_主题/`下并列放置`docs/`与按用途命名的工程；概念章节以文档为主。工程沿用官方External、可编辑安装和`src`布局；机器人配置与模型位于工程包的`assets/`，任务定义位于`tasks/`。

| 组件 | 当前使用版本 |
| --- | --- |
| Isaac Lab | 官方`v3.0.0`，提交`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` |
| Isaac Sim / 物理后端 | pip安装的Isaac Sim 6.2 / PhysX |
| Python / 环境 | Python 3.12 / Conda `isaaclab-3.0` |

发行版本以IsaacLab的标签和`VERSION`文件为准；子包有独立版本号，例如本标签核心`isaaclab`包为`28.0.0`。

## 获取仓库与官方源码

`IsaacLab/`引用[官方仓库](https://github.com/isaac-sim/IsaacLab)，主仓库只记录其提交位置。克隆时同时获取子模块：

```bash
git clone --recurse-submodules https://gitee.com/liu_hongyuan/isaaclab_ws.git
```

若已克隆主仓库，在工作区根目录补齐：

```bash
git submodule update --init --recursive
git submodule status
```

子模块会检出主仓库记录的固定提交。日常同步主仓库后也执行`git submodule update --init --recursive`，使官方源码与记录一致；不要用`git submodule update --remote`代替固定版本同步。

G1 USD模型随使用它的工程保存，保留来源说明与清单，采用普通Git二进制文件，不需要Git LFS。相同模型内容由Git复用对象，各专题仍可独立运行。

## 新机器首次安装环境

首次学习先看[专题02：搭建与检查环境](topics/02_environment/docs/搭建与检查IsaacLab环境.md)，了解安装关系和分层检查；本节保留安装命令速查。

Git克隆只取得源码，不会安装Conda环境或Isaac Sim。下面按Linux x86_64说明安装顺序；先准备Conda、受支持的NVIDIA驱动与Vulkan/EGL环境。Isaac Sim的Linux pip包要求GLIBC 2.35或更新版本，当前框架使用CUDA 13.0版PyTorch。系统要求详见[官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html#installation-method-python-env)。

**当前服务器已完成安装，跳过本节，直接使用下一节。** 新机器在取得子模块后，从工作区根目录执行以下步骤。

### 1. 创建并激活Conda环境

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
python -m pip install --upgrade pip
```

后续安装均在该环境内执行。可用`python -c "import sys; print(sys.executable)"`确认解释器位于`envs/isaaclab-3.0/bin/python`。

### 2. 安装Isaac Sim

Isaac Sim提供仿真运行时。本工作区使用pip版6.2，不需要另外下载独立安装包或创建`_isaac_sim`链接：

```bash
python -m pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

`all`选择完整功能依赖，`extscache`安装扩展缓存，额外索引用于取得NVIDIA发布的包。它们安装到当前Conda环境，尚未安装本仓库的Isaac Lab源码。

### 3. 可编辑安装Isaac Lab及训练依赖

使用本地v3.0.0提供的官方安装入口：

```bash
bash IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
```

该脚本使用已激活Conda环境的Python，将`IsaacLab/source/`中的核心子包可编辑安装到环境中，同时按固定源码配置安装PyTorch和公共依赖。`rl[rsl-rl]`选择RSL-RL，`visualizer[viser]`补齐浏览器查看器依赖；本标签使用PyTorch 2.11.0/cu130、TorchVision 0.26.0/cu130和RSL-RL 5.5.1。

`isaaclab.sh`在本标签仍可使用，但官方已标记为后续版本将移除的入口。安装器若检测到`uv`，内部可能使用`uv pip`，目标仍是当前Conda环境；这里不切换到`uv run`管理的新环境。

### 4. 对照本机验证版本并检查安装

本服务器安装后还固定了下面的依赖组合。新机器复现本机组合时，在上述安装完成后执行；它不是所有Isaac Lab工程的通用依赖清单：

```bash
python -m pip install "numba==0.64.0" "llvmlite==0.46.0" "click==8.3.3" "huggingface-hub==1.16.1"
python -m pip install "fsspec==2026.9.0" "urllib3==2.8.0"
```

其中`fsspec`、`urllib3`沿用本标签Isaac Lab的覆盖要求，与Isaac Sim元数据中的固定版本不同，因此`pip check`仍可能报告这两项冲突。本机已完成短仿真/训练验证；新机器仍需实际运行检查，不能只凭包安装成功判断环境可用。

先检查包版本与CLI是否存在：

```bash
python -m pip show isaacsim isaaclab rsl-rl-lib
isaaclab --help
```

完成框架安装后，再按下一节接入训练工程；需要视频录制时，另外按工程README安装录制依赖。

## 日常使用与工程安装

以下命令均从工作区根目录执行。当前服务器环境已经配置完成，先激活：

```bash
conda activate isaaclab-3.0
```

首次接入某个工程时，只安装对应工程包。例如：

```bash
python -m pip install --no-deps -e projects/g1_locomotion
```

`--no-deps`不重新处理既有框架依赖，`-e`直接使用源码；普通源码修改无需重装，目录或包入口元数据变化后需重新安装。各专题与工程README提供各自的运行命令。

现有服务器的详细安装记录在`/home/liuhongyuan/.isaaclab/install_profile.yaml`。不要在已有环境中重复执行首次安装命令或重新解析全部依赖。

本机`.runtime/`保存Vulkan/EGL/NVIDIA图形运行库，由Conda环境自身的激活/退出钩子配置，保留在本机并排除版本控制；新机器需准备自己的驱动和图形运行环境，不能靠克隆取得这些文件。`OMNI_KIT_ACCEPT_EULA=yes`明确表示接受NVIDIA软件许可，G1工程的Shell入口已设置该变量。

## 版本控制与同步

根仓库统一管理专题与训练工程，只有`IsaacLab/`是子模块。`.gitignore`排除本机运行库、安装缓存、开发缓存、凭据及训练日志、权重、导出网络、视频等生成文件；可读工作记录、源码、教程、图表和必要USD模型纳入版本控制。

教程中已有实验的日志、权重及报告路径是本机验证样例，不随仓库同步。新机器需按章节训练和评估生成自己的文件；需要迁移已有策略时，另行传输检查点及相邻的配置和运行元数据，勿仅拷贝网络文件。

完成修改后检查并提交，再推送到Gitee：

```bash
git status --short
git add README.md .gitignore .gitattributes .gitmodules AGENTS.md topics projects work_records
git diff --cached --stat
git commit -m "Update Isaac Lab tutorials and projects"
git push -u origin main
```

以上命令不会主动升级官方框架。只有明确升级Isaac Lab时，才在子模块中检出目标版本，再在根仓库执行`git add IsaacLab`并提交新的子模块引用。
