# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 权威约定来源

本工作区的完整开发约定在 [AGENTS.md](AGENTS.md)（自动加载，以其为准）；新增或修改专题前必须先读 [topics/专题编写规范.md](topics/专题编写规范.md) 和 [topics/IsaacLab基础探究/README.md](topics/IsaacLab基础探究/README.md)。新的稳定要求补入规范对应位置，不堆在 AGENTS.md 或本文件。本文件只提供命令速查与架构主线。

几条最易违反的硬约束：

- 沿用已装好的 Conda `isaaclab-3.0`，不重复安装环境、不重新解析依赖；安装工程包必须带 `--no-deps`。
- `IsaacLab/` 子模块固定官方 `v3.0.0`（e3f7d9ff），API 以本地源码为准；同步用 `git submodule update --init --recursive`，不用 `--remote`。
- `pip check` 报 `fsspec`/`urllib3` 冲突是有意覆盖，不要"修复"。
- 速度任务 `G1Locomotion-Velocity-Flat-G1` 的算法语义以本地宇树实现为基准（旧工作区 `/home/liuhongyuan/workspace/unitree_rl` 只读参照），不擅自修改；当前仅保留速度任务，暂不加入站立任务。
- 现有文档与附录集中放在 `topics/IsaacLab基础探究/`，组内不为每篇文章建目录；工程统一放在 `projects/`。07—14教程已删除，后续另行规划，不自动恢复。
- 训练日志、权重、视频均被 `.gitignore` 排除，不提交；迁移检查点须连同相邻 `params/` 和 `run.json`。

## 常用命令

所有命令从工作区根目录执行。运行任何 Python/仿真前必须先激活环境（激活钩子注入 `.runtime/` 的 Vulkan/EGL 图形库，直接调用环境 Python 会缺图形环境）：

```bash
conda activate isaaclab-3.0
```

```bash
# 接入工程或包元数据变化（移动目录、改 entry points）后重装；普通源码修改无需重装。
python -m pip install --no-deps -e projects/g1_locomotion

# 测试：unittest 风格，不启动仿真。环境未装 pytest/ruff/pre-commit（pyproject 仅声明）。
python -m unittest discover -s projects/g1_locomotion/tests
# 单个文件 / 单个用例（-k 按名称匹配）：
python -m unittest discover -s projects/g1_locomotion/tests -p test_registration.py
python -m unittest discover -s projects/g1_locomotion/tests -k test_registration_and_config

# 任务发现与零动作检查（官方 CLI 子命令）：
isaaclab list_envs
isaaclab zero_agent --task G1Locomotion-Velocity-Flat-G1 --num_envs 4

# 训练/策略演示：shell 入口默认 CUDA_VISIBLE_DEVICES=7（进程内仍是 cuda:0）并设 OMNI_KIT_ACCEPT_EULA=yes。
# 跑 GPU 任务前先 nvidia-smi 检查负载，保留用户 GPU 选择习惯。
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke  # 短跑查流程
bash projects/g1_locomotion/scripts/train.sh                                                   # 正式训练（4096 副本、50000 轮、--viz none）
bash projects/g1_locomotion/scripts/train.sh --checkpoint latest --max_iterations 100          # 续训（无需 --resume）
bash projects/g1_locomotion/scripts/play.sh                                                    # 最新检查点、4 副本、Viser
CUDA_VISIBLE_DEVICES=6 bash projects/g1_locomotion/scripts/play.sh                             # 显式换 GPU
```

服务器无桌面：`--viz kit` 需远程桌面；SSH 场景用 `--viz viser` 加本地 SSH 隧道（端口见工程 README）；正式训练 `--viz none`。脚本末尾追加的官方参数可覆盖同名默认选项；`--checkpoint` 用绝对路径或 `latest`。

专项评估用 `scripts/evaluate.py` + `evaluation_stats.py`（每环境等回合配额，比较默认 PD/初始网络/训练后网络），模型离线核对用 `scripts/check_model.py`；用法见工程 README 与 docs。短训练只证明管线可运行，固定基座检查不能证明浮动基座站立。

## 架构主线

### 工作区组织

- `IsaacLab/`：唯一 Git 子模块，官方框架源码；核心子包已可编辑安装进 Conda 环境。
- `topics/`：保留01—06文档和附录，Markdown文件集中放在`IsaacLab基础探究/`分组中。
- `projects/g1_locomotion/`：G1资产检查与速度任务主线工程，功能以宇树为基准。
- `work_records/`：规划、验收证据、原始日志与维护工具；教程只呈现当前实现与验证结论，实施经过放这里。

### 任务注册与配置组合（共享工程）

官方 External、可编辑安装、`src` 布局。注册链路：`pyproject.toml` 的 `[project.entry-points."isaaclab.tasks"]` 指向 `g1_locomotion.tasks` → 导入触发 `tasks/velocity/config/g1/__init__.py` 中的 `gym.register` → 注册项以字符串声明 `env_cfg_entry_point` 与 `rsl_rl_cfg_entry_point`，由官方 CLI 按任务 ID 解析。目录名只是组织约定，注册靠 entry points + 导入，不靠路径扫描。

配置按职责一处一份，由 `config/g1/env_cfg.py` 的 `G1VelocityEnvCfg` 显式组合：

- `assets/g1.py`：G1 29DOF 资产配置；USD 模型与来源记录在包内 `assets/data/`。
- `tasks/velocity/config/g1/`：`scene_cfg`、`commands_cfg`、`actions_cfg`、`observations_cfg`、`rewards_cfg`、`terminations_cfg`、`events_cfg`、`curriculum_cfg` 各一个文件；`agents/` 存速度任务PPO配置。
- `tasks/velocity/mdp/`：只放必要的任务函数（奖励、课程），优先用官方 MDP 实现。
- `env_cfg.py` 同时设定仿真节奏：`sim.dt=0.005`、`decimation=4`（每环境步 0.02 s），`play_mode()` 按宇树基准缩小地图并放开命令上限。

### 训练/演示执行链

`scripts/train.sh|play.sh`（设 GPU 与 EULA）→ `scripts/train.py|play.py`（chdir 到工程根，使日志归属工程）→ 官方 `isaaclab_rl.entrypoints.run_train_cli`/`run_play_cli`。不另建并行训练运行时、通用契约层或重复统计层；官方命令能直接完成的操作不写仅转发参数的包装脚本。

日志与权重落在 `projects/g1_locomotion/logs/rsl_rl/<experiment_name>/<时间戳>[_run_name]/`：检查点 `model_N.pt`、配置快照 `params/`、运行元数据 `run.json`、TensorBoard 事件、play 导出的 `exported/`、视频 `videos/`。这些路径是本机验证样例，不随仓库同步。

### 教程编写要点

顺序：目标 → 概念与职责 → 实现思路 → 接口与代码 → 运行与结果 → 练习。按首次接触 Isaac Lab 的读者编写，命令首次使用前解释入口来源与用法；重要接口讲清功能、来源、输入单位/坐标系/形状、默认含义、输出与副作用、调用时机及本例选择依据；区分事实、示例选择、假设与未验证结论。每个专题只有一套场景和物理流程，可视化是同一流程的可选功能。先写教程与实现，再做与改动相称的最小验证，把结论补回文档。
