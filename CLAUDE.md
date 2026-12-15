# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Isaac Lab 3.0 中文教程工作区：`topics/IsaacLab基础探究/` 存放教程（基础、资产与场景、环境机制、任务、训练与评估各篇加附录 A1、A2；章节号与范围以该组 README 为准），`projects/g1_locomotion/` 是配套的 G1 29DOF 平地速度跟踪工程（`v1.0` 封存的样板）。`projects/robot_learning/` 训练 G1 粗糙地形速度跟踪（地形高度扫描），`projects/mujoco_sim2sim/` 在 MuJoCo 4.x 中验证它导出的策略；两者源码独立，不依赖 `g1_locomotion`，各自文档在工程的 `docs/`。新增或修改教程前，先读 [topics/专题编写规范.md](topics/专题编写规范.md) 和 [topics/IsaacLab基础探究/README.md](topics/IsaacLab基础探究/README.md)；新的稳定写作要求补进规范，不堆在本文件。

## 硬约束

- 环境按官方推荐的做法：**一个工程一个 uv 环境**。本工程的环境是 `projects/g1_locomotion/.venv`，由该目录里的 `uv sync` 按工程自己的 `pyproject.toml` 和 `uv.lock` 创建；依赖 `isaaclab-dev[isaacsim,rsl-rl,viser,video]` 通过 `[tool.uv.sources]` 的相对路径 `../../IsaacLab` 指向子模块（版本即 Isaac Lab 锁定的：Python 3.12、Isaac Sim 6.2.0.0、PyTorch 2.11/cu130、RSL-RL 5.5.1）。命令先 `source projects/g1_locomotion/.venv/bin/activate`，或在工程目录里用 `uv run`；`train.sh`/`play.sh` 直接用工程 `.venv/bin/python`，无需激活。加依赖用 `uv add`（写进 `pyproject.toml`），不要用 `uv pip install`，它不写文件，下次 `uv sync` 会被清掉。uv 缓存（`~/.cache/uv`）要和工程在同一文件系统，这样环境才是硬链接、几乎不占额外磁盘（在 `/tmp` 等别的文件系统上会整份复制 25 GB）。`.venv` 里没有 `pip`。
- `IsaacLab/` 是唯一 Git 子模块，固定官方 `v3.0.0`（e3f7d9ff）；API 和命令以本地源码为准，不擅自升级。同步用 `git submodule update --init --recursive`，不用 `--remote`。
- `robot_learning` 环境同上做法（`projects/robot_learning/.venv`，依赖同 `g1_locomotion`）；`mujoco_sim2sim` 用独立环境（`mujoco~=4.1`、`onnxruntime` 等，不装 Isaac Lab 和 torch：Isaac Lab 锁定 `mujoco~=3.12`，不能共用）。
- `g1_locomotion` 的速度任务 `G1Locomotion-Velocity-Flat-G1` 的奖励、重置、课程、控制及 train/play 行为以宇树 `unitree_rl_lab` 实现为功能基准，不擅自改算法语义；优化限于架构与职责划分；该约束只针对 `g1_locomotion`。新任务等用户要求再加：同一机器人的新任务、新方法放进 `robot_learning`。
- 教程集中放在 `topics/IsaacLab基础探究/`，组内不为每篇建子目录；工程统一放 `projects/`，不复制 G1 工程或为每篇教程建工程（Cartpole 只是教程里的生成器示例，不保留工程）。
- 训练日志、权重、视频、导出网络都被 `.gitignore` 排除，不提交；迁移检查点时连同相邻的 `params/` 和 `run.json` 一起传。远程为 Gitee `origin/main`。

## 常用命令

所有命令从工作区根目录执行，先激活环境：`source projects/g1_locomotion/.venv/bin/activate`。

```bash
# 首次使用，或改了 pyproject.toml（依赖、entry points）后同步环境；普通源码修改无需同步。
uv sync --project projects/g1_locomotion

# 测试：unittest 风格，不启动仿真。`uv sync` 默认也装 dev 依赖组（pytest、ruff 等）。
python -m unittest discover -s projects/g1_locomotion/tests
python -m unittest discover -s projects/g1_locomotion/tests -p test_core.py      # 单个文件
python -m unittest discover -s projects/g1_locomotion/tests -k test_contact_phase # 按名称匹配用例

# 代码检查
ruff check projects/g1_locomotion && ruff format --check projects/g1_locomotion

# 任务发现与零动作检查（官方 CLI）
isaaclab list_envs
isaaclab zero_agent --task G1Locomotion-Velocity-Flat-G1 --num_envs 4

# 训练与演示。shell 入口默认 CUDA_VISIBLE_DEVICES=0（进程内是 cuda:0）并设 OMNI_KIT_ACCEPT_EULA=yes；多卡服务器按 nvidia-smi 指定空闲卡
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke  # 短跑查流程
bash projects/g1_locomotion/scripts/train.sh                                                   # 正式训练：4096 副本、50000 轮、--viz none
bash projects/g1_locomotion/scripts/train.sh --checkpoint latest --max_iterations 100          # 续训（不需要 --resume）
bash projects/g1_locomotion/scripts/play.sh                                                    # 最新检查点、4 副本、Viser
CUDA_VISIBLE_DEVICES=1 bash projects/g1_locomotion/scripts/play.sh                             # 多卡换 GPU

# 资产检查：inspect_usd 不启动仿真；inspect_robot 用固定基座测左膝 PD 响应
python projects/g1_locomotion/scripts/inspect_usd.py
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=0 python projects/g1_locomotion/scripts/inspect_robot.py \
  --num_envs 1 --steps 240 --fixed-base --device cuda:0 --viz none
```

粗糙地形与 sim2sim（详见 `projects/robot_learning/docs/训练与演示.md`、`projects/mujoco_sim2sim/docs/sim2sim原理与使用.md`）：

```bash
uv sync --project projects/robot_learning && uv sync --project projects/mujoco_sim2sim
projects/robot_learning/.venv/bin/python -m unittest discover -s projects/robot_learning/tests
projects/mujoco_sim2sim/.venv/bin/python -m unittest discover -s projects/mujoco_sim2sim/tests
bash projects/robot_learning/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke  # 4096 副本、15000 轮为默认
bash projects/robot_learning/scripts/play.sh --viz kit --video --video_length 6000 --video_interval 6000  # 录像需 kit（6000 步约 2 分钟）；play 导出 policy.onnx
projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/export_deploy.py --checkpoint <run>/model_N.pt
projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/record_reference.py --checkpoint <run>/model_N.pt --viz none
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim check --exported <run>/exported               # 与 Isaac 逐项对照
projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/evaluate_course.py --checkpoint <run>/model_N.pt --viz none  # Isaac 侧重复试验（每块地形 30 次），输出摔倒率
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported [--tile N] [--mode record|viser|viewer]
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim evaluate --exported <run>/exported --isaac <run>/isaac_course/<时间>  # 摔倒率对照（先跑 evaluate_course.py）
```

- 多卡机器跑 GPU 任务前先 `nvidia-smi` 看负载，记录实际用的设备，保留用户选 GPU 的习惯。
- 服务器没有桌面：`--viz kit` 要远程桌面；SSH 下用 `--viz viser` 加本地 SSH 隧道（端口见工程 README）；正式训练用 `--viz none`。追加在脚本末尾的参数会覆盖同名默认值；`--checkpoint` 填绝对路径或 `latest`。
- 工作区根目录的 `logs/` 存放教程引用的评估输出样例（如 `eval_ch19_*.json`），同样不入 Git。
- 专项评估：`scripts/evaluate.py --checkpoint … --output …`（每个环境回合配额相同，用于在固定条件下定量评估和横向比较不同训练检查点）。短训练只能证明管线能跑，固定基座检查也不能证明浮动基座能站稳。

## 架构主线

### 任务注册（官方 External 布局、可编辑安装、`src` 布局）

`pyproject.toml` 中的 `[project.entry-points."isaaclab.tasks"]` 指向 `g1_locomotion.tasks` → 导入时触发 `tasks/velocity/config/g1/__init__.py` 里的 `gym.register` → 注册项用字符串声明 `env_cfg_entry_point` 和 `rsl_rl_cfg_entry_point`，官方 CLI 按任务 ID 解析。注册靠 entry points 加导入完成，不扫描路径，目录名只是组织约定。

### 配置组合

一项职责对应一个文件，由 `tasks/velocity/config/g1/env_cfg.py` 中的 `G1VelocityEnvCfg` 显式组合：

- `assets/g1.py`：G1 29DOF 资产配置（`JOINT_NAMES`、`FEET_NAMES` 等由测试锁定）；USD 模型及来源记录在包内 `assets/data/`，作为普通 Git 二进制文件保存，不用 LFS。
- `tasks/velocity/mdp/`：只放必要的自定义任务函数（`rewards.py`、`curricula.py`），能用官方 MDP 实现就用官方的。
- `env_cfg.py` 还设定仿真节奏：`sim.dt=0.005`、`decimation=4`（每个环境步 0.02 s）。`play_mode()` 按宇树基准缩小地图并放开命令上限。PPO 每轮每个副本采样 24 个环境步。

### 训练/演示执行链

`scripts/train.sh|play.sh`（设置 GPU 和 EULA）→ `scripts/train.py|play.py`（chdir 到工程根，让日志落在工程内）→ 官方 `isaaclab_rl.entrypoints.run_train_cli`/`run_play_cli`。不另建并行训练运行时、通用契约层、部署框架或重复的统计层；官方命令能直接完成的事，不写只转发参数的包装脚本。

输出在 `projects/g1_locomotion/logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/`：检查点 `model_N.pt`、配置快照 `params/`、运行元数据 `run.json`、TensorBoard 事件、play 导出的 JIT/ONNX（`exported/`）、视频 `videos/`。教程里出现的这些路径都是本机样例。

工程的详细说明见 `projects/g1_locomotion/docs/`：`工程职责与运行.md`、`任务设计与宇树对照.md`。

## 教程与代码要点

教程专用的写作要求在 `topics/CLAUDE.md`（处理 `topics/` 下文件时加载）。

- 每个专题只有一套场景和物理流程；可视化是这套流程的可选功能，不用选项分发出另一套重复的初始化和物理循环。
- 导入统一放在文件头部；优先用官方配置和默认实现；不为几行显示设置新增后端文件、子类或加载机制。机器人模型优先用本地官方支持、来源可查的现成资产，不自编几何、质量或惯性作主线模型。
- `projects/g1_locomotion` 已按标签 `v1.0` 封存为专题一配套工程；新专题在 `projects/` 下另建独立工程。
- 先写教程与实现，再做与改动规模相称的最小验证，把结论补回文档；对比实验要有明确的问题、控制条件和结论。可视化改动要验证开、关两种情况，测试结束后停掉本次启动的服务。
