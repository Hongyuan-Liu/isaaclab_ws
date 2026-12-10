# Isaac Lab 3.0 教程与实战工程

基于 **Isaac Lab v3.0.0** 的中文系列教程与配套独立工程工作区，按「专题教程（`topics/`）+ 独立可运行外部工程（`projects/`，各工程独立 `uv` `.venv`）」组织。

当前已收录第一专题 **《Isaac Lab 基础探究：从零上手 G1 平地速度跟踪》** 及其配套工程 [projects/g1_locomotion](projects/g1_locomotion/README.md)（宇树 G1 29 自由度平地速度跟踪，已按版本标签 `v1.0` 封存）。

另有两个独立工程：[projects/robot_learning](projects/robot_learning/README.md) 训练 G1 粗糙地形速度跟踪（带地形高度扫描），[projects/mujoco_sim2sim](projects/mujoco_sim2sim/README.md) 在 MuJoCo 4.x 中验证它导出的策略。

## 仓库结构

```text
isaaclab_ws/
├── topics/IsaacLab基础探究/   # 专题一：19 章正文 + 2 篇附录 + 47 张配图（SVG 与生成脚本）
├── projects/g1_locomotion/   # 专题一配套：G1 29DOF 平地速度跟踪外部工程（v1.0 封存）
├── projects/robot_learning/  # 机器人学习工程：G1 粗糙地形速度跟踪（高度扫描、地形课程）
├── projects/mujoco_sim2sim/  # MuJoCo 4.x sim2sim：对照检查、录制与交互运行
└── IsaacLab/                 # Git 子模块，固定官方 v3.0.0（e3f7d9ff）
```

## 快速开始

### 1. 克隆仓库（含 `IsaacLab` 子模块）

```bash
git clone --recursive https://gitee.com/lhy-2026-code/isaaclab_ws.git
cd isaaclab_ws
```

如果已普通克隆，再补拉子模块（不要加 `--remote`，保持与教程一致的 `v3.0.0`）：

```bash
git submodule update --init --recursive
```

### 2. 创建工程环境（使用 `uv`）

环境要求：Ubuntu Linux、NVIDIA GPU（支持 CUDA 13 驱动），已安装 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync --project projects/g1_locomotion
source projects/g1_locomotion/.venv/bin/activate
```

> 建议让 `uv` 缓存目录（`~/.cache/uv`）与本仓库位于同一文件系统，以便通过硬链接复用大体积依赖。详细安装步骤与三层检查见 [第 2 章](topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md) 和 [第 4 章](topics/IsaacLab基础探究/4-创建外部工程并接入G1任务.md)。

### 3. 常用命令

以下命令默认在仓库根目录执行，脚本默认使用 `CUDA_VISIBLE_DEVICES=0`（多卡机器可在命令前加 `CUDA_VISIBLE_DEVICES=<GPU编号>` 切换）：

```bash
# 运行单元测试（不启动仿真）
python -m unittest discover -s projects/g1_locomotion/tests

# 查看已注册任务并跑一次零动作冒烟
isaaclab list_envs --keyword G1Locomotion
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=0 \
  isaaclab zero_agent --task G1Locomotion-Velocity-Flat-G1 --num_envs 4 --max_steps 20 --viz none

# 短训练验证流程（32 副本、3 轮）
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke

# 正式训练（默认 4096 副本、50000 轮、--viz none）
bash projects/g1_locomotion/scripts/train.sh

# 策略演示与导出（默认加载最新检查点、4 副本、Viser 浏览器查看）
bash projects/g1_locomotion/scripts/play.sh

# 固定条件定量评估
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=0 \
  python projects/g1_locomotion/scripts/evaluate.py \
  --checkpoint /path/to/model_<N>.pt --device cuda:0 --viz none --output logs/eval.json
```

更多工程参数、Viser SSH 隧道和录制说明见 [projects/g1_locomotion/README.md](projects/g1_locomotion/README.md)。粗糙地形训练与 sim2sim 的命令见 [projects/robot_learning/README.md](projects/robot_learning/README.md) 和 [projects/mujoco_sim2sim/README.md](projects/mujoco_sim2sim/README.md)，各用自己的 `uv` 环境。

## 专题一：《Isaac Lab 基础探究：从零上手 G1 平地速度跟踪》

从认识 Isaac Lab 与环境搭建起步，沿官方 External + Manager-based 工作流循序渐进跑通资产接入、管理器机制、任务配置、PPO 训练、策略演示导出与评估闭环。完整学习自检表见 [topics/IsaacLab基础探究/README.md](topics/IsaacLab基础探究/README.md)。

### 基础篇（第 1—4 章）

1. [认识 Isaac Lab](topics/IsaacLab基础探究/1-认识IsaacLab.md)
2. [搭建与检查 Isaac Lab 环境](topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md)
3. [使用官方命令并认识任务工作流](topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md)
4. [创建外部工程并接入 G1 任务](topics/IsaacLab基础探究/4-创建外部工程并接入G1任务.md)

### 资产篇（第 5—6 章）

5. [接入与配置 G1 资产](topics/IsaacLab基础探究/5-接入与配置G1资产.md)
6. [运行 G1：资产对象与实验](topics/IsaacLab基础探究/6-运行G1资产对象与实验.md)

### 环境篇（第 7—9 章）

7. [组合环境配置](topics/IsaacLab基础探究/7-组合环境配置.md)
8. [Manager-based 环境怎样运转](topics/IsaacLab基础探究/8-Manager-based环境怎样运转.md)
9. [组织场景：地图、多台 G1 与传感器](topics/IsaacLab基础探究/9-组织场景地图多台G1与传感器.md)

### 任务篇（第 10—15 章）

10. [命令：速度目标怎样产生](topics/IsaacLab基础探究/10-命令速度目标怎样产生.md)
11. [动作：从网络输出到关节目标](topics/IsaacLab基础探究/11-动作从网络输出到关节目标.md)
12. [观测：策略和价值网络看到什么](topics/IsaacLab基础探究/12-观测策略和价值网络看到什么.md)
13. [奖励：怎样评价一步](topics/IsaacLab基础探究/13-奖励怎样评价一步.md)
14. [终止与事件](topics/IsaacLab基础探究/14-终止与事件.md)
15. [课程：难度怎样随表现变化](topics/IsaacLab基础探究/15-课程难度怎样随表现变化.md)

### 训练与评估篇（第 16—19 章）

16. [PPO 与 RSL-RL 配置](topics/IsaacLab基础探究/16-PPO与RSL-RL配置.md)
17. [训练链路：从命令到 learn](topics/IsaacLab基础探究/17-训练链路从命令到learn.md)
18. [策略演示与导出](topics/IsaacLab基础探究/18-策略演示与导出.md)
19. [评估：怎样判断 G1 策略好不好用](topics/IsaacLab基础探究/19-评估怎样判断G1策略好不好用.md)

### 附录

- [A1　选择查看器与录制方式](topics/IsaacLab基础探究/A1-选择查看器与录制方式.md)
- [A2　对照运行 Direct 与 Manager-based](topics/IsaacLab基础探究/A2-对照运行Direct与ManagerBased.md)

## 模型与上游致谢

- 本工程中的宇树 G1 29DOF USD 模型（`projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/`）来自宇树官方 Hugging Face 模型库 `unitreerobotics/unitree_model`，详见 [UPSTREAM_README.md](projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/UPSTREAM_README.md) 与 [来源说明.md](projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/来源说明.md)，使用模型资产请遵守宇树原仓库声明。`projects/robot_learning` 使用同一份 USD；`projects/mujoco_sim2sim` 的 MJCF 来自宇树官方 [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)，见其 [来源说明.md](projects/mujoco_sim2sim/src/mujoco_sim2sim/robots/g1/来源说明.md)。
- 任务设计与宇树官方 [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) 对齐，框架依赖 NVIDIA 官方 [Isaac Lab v3.0.0](https://github.com/isaac-sim/IsaacLab)。
