# Isaac Lab 3.0 学习工作区

循序渐进学习机器人仿真与机器人学习：从创建工程、加载和控制G1，到编写强化学习任务、PPO训练、评估和演示。教程使用中文，结合可运行代码与必要的源码阅读，以Manager-based为主线。

## 学习与工程入口

- [专题目录](topics/README.md)：10个专题及各章独立工程，从[创建工程并运行第一个任务](topics/01_project/docs/创建工程并运行第一个任务.md)开始。
- [G1平地速度跟踪工程](projects/g1_locomotion/README.md)：独立训练工程，包含训练、续训、回放、Kit/Viser可视化和录制命令。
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

每个专题在`topics/NN_主题/`下并列放置`docs/`与按用途命名的工程。工程沿用官方External、可编辑安装和`src`布局；机器人配置与模型位于工程包的`assets/`，任务定义位于`tasks/`。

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

## 使用已有环境

以下命令均从工作区根目录执行。当前服务器环境已经配置完成，先激活：

```bash
conda activate isaaclab-3.0
```

首次接入某个工程时，只安装对应工程包。例如：

```bash
python -m pip install --no-deps -e projects/g1_locomotion
```

`--no-deps`不重新处理既有框架依赖，`-e`直接使用源码；普通源码修改无需重装，目录或包入口元数据变化后需重新安装。各专题与工程README提供各自的运行命令。

Git仓库不包含Conda环境和Isaac Sim安装包；克隆到新机器不会自动完成环境安装，应先按[Isaac Lab官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)配置对应运行环境。现有服务器的记录在`/home/liuhongyuan/.isaaclab/install_profile.yaml`，不要在已有环境中重复安装或重新解析全部依赖。

本机`.runtime/`保存Vulkan/EGL/NVIDIA图形运行库，由Conda环境自身的激活/退出钩子配置，保留在本机并排除版本控制。`OMNI_KIT_ACCEPT_EULA=yes`明确表示接受NVIDIA软件许可，G1工程的Shell入口已设置该变量。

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
