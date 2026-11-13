# Isaac Lab 学习工作区约定

Isaac Lab 3.0 中文教程工作区：`topics/IsaacLab基础探究/`集中存放现有学习文档与附录，当前保留01—06，07—14已删除，后续内容待重新规划。`projects/g1_locomotion`为G1主线工程（当前仅含速度任务），`work_records/`存放规划、验收证据与维护工具。新增或修改文档前，先读[专题编写规范](topics/专题编写规范.md)、[文档目录](topics/IsaacLab基础探究/README.md)，再读当前文章；教程组织与接口讲解以规范为准。新的稳定要求补入规范对应位置，不堆在本文件。

## 环境与命令

- 工作区为 `/home/liuhongyuan/workspace/isaaclab_ws`。`IsaacLab/` 是唯一 Git 子模块，固定官方 `v3.0.0`（e3f7d9ff）；所有 API 和命令以本地源码为准，不擅自升级。同步用 `git submodule update --init --recursive`，不用 `--remote`。
- 沿用已装好的 Conda `isaaclab-3.0`（Python 3.12、pip 版 Isaac Sim 6.2、PyTorch 2.11/cu130、RSL-RL 5.5.1），不重复安装环境或重新解析依赖。安装记录在 `~/.isaaclab/install_profile.yaml`；根 `README.md` 的首次安装命令只用于新机器。
- 运行前必须 `conda activate isaaclab-3.0`：激活钩子把 `.runtime/` 的 Vulkan/EGL/图形运行库注入 `LD_LIBRARY_PATH` 等变量，直接调用环境 Python 会缺图形环境。`.runtime/` 本机所有、不入 Git，保留不重建；也不重建 `setup/`。
- 首次接入工程或包元数据变化（移动目录、改 entry points）后执行 `python -m pip install --no-deps -e <工程路径>`；普通源码修改无需重装。不要省略 `--no-deps`，避免重新解析整套仿真依赖。
- `pip check` 报 `fsspec`/`urllib3` 冲突是本标签的有意覆盖，不要"修复"。
- 环境未安装 pytest、ruff、pre-commit（pyproject 仅声明）。`projects/g1_locomotion/tests` 是 unittest 风格，用 `python -m unittest discover -s projects/g1_locomotion/tests` 运行（不启动仿真）；专题模板的 tests 是 pytest 风格，运行需先装 pytest。
- 本机 8×RTX 3090。`projects/g1_locomotion/scripts/{train,play}.sh` 默认 `CUDA_VISIBLE_DEVICES=7`（进程内仍是 `cuda:0`），并设 `OMNI_KIT_ACCEPT_EULA=yes`（明确表示接受 NVIDIA 许可）。测试前用 `nvidia-smi` 检查负载，记录实际设备，保留用户 GPU 选择习惯。
- 服务器无桌面：`--viz kit` 需远程桌面，SSH 场景用 `--viz viser` 加本地 SSH 隧道，正式训练 `--viz none`。Viser 用官方默认后端。
- 训练日志、权重、视频均被 `.gitignore` 排除；教程中出现的日志路径是本机验证样例，不随仓库同步。迁移策略要连同检查点相邻的 `params/` 和 `run.json` 一起传输。

## 结构与边界

- 文档按主题分组，现有文档直接放在`topics/IsaacLab基础探究/`，组内不为每篇文章建立子目录。工程统一放在`projects/`：当前保留`g1_locomotion`用于G1资产、场景与训练。Cartpole仅作为文档中的生成器示例，不保留配套工程。不复制G1工程或为每篇文档建立工程；07—14旧教程已按用户要求删除，不依据历史计划自动恢复。
- 工程用官方生成器的 External、可编辑安装、`src` 布局：资产配置在包内 `assets/`，模型文件与来源记录在 `assets/data/`，任务在 `tasks/<任务族>/mdp/` 与 `config/<机器人>/env_cfg.py`，算法配置在 `agents/`。任务注册靠 `[project.entry-points."isaaclab.tasks"]` 加 `import_packages`，目录名只是组织约定。
- 训练/策略演示复用官方 `isaaclab_rl.entrypoints.run_train_cli`/`run_play_cli`（或 `isaaclab train/play/list_envs/zero_agent` 子命令）；基础实验用工程 `scripts/` 的 Python 脚本。训练脚本会 chdir 到工程根使日志归属工程；`--checkpoint` 用绝对路径。
- 旧工作区 `/home/liuhongyuan/workspace/unitree_rl` 只读参照（宇树实现在其 `unitree_rl_lab/`），不修改。
- 计划、验证工具、原始日志与实施经过放 `work_records/`；教程只呈现当前实现与验证结论。调整目录时同步更新导航、链接和命令。

## G1 共享工程约束

- 速度任务 `G1Locomotion-Velocity-Flat-G1` 的奖励、重置、课程、控制及训练/play 行为以本地宇树实现为功能基准，不擅自修改算法语义；优化限定为架构与职责划分，额外功能须另有用户授权。当前仅保留速度任务，站立等新任务待用户另行要求后加入。
- `src/g1_locomotion` 以 assets/tasks 为核心：场景、命令、动作、观测、奖励、事件、终止、课程各一个配置文件，由 `config/g1/env_cfg.py` 的 `G1VelocityEnvCfg` 显式组合；`agents/` 存 PPO 配置，`mdp/` 只留必要任务函数。训练/play 只走官方入口；专项评估用 `scripts/evaluate.py`+`evaluation_stats.py`（每环境等回合配额，比较 PD/初始网络/训练后网络），模型离线核对用 `scripts/check_model.py`；不另建并行训练运行时、通用契约层、部署框架或重复统计层。作者验证工具归档 `work_records/`。

## 教程与代码要点

- 教程顺序：目标、概念、职责、实现思路 → 接口与代码 → 运行、结果与练习；按首次接触 Isaac Lab 编写，命令首次使用前解释入口来源与用法。完整要求见专题编写规范。
- 重要接口讲清功能、来源（官方/第三方/本例辅助）、输入的单位/坐标系/形状、默认含义、输出与副作用、调用时机及本例选择依据；参数写数值、单位、对象、生效时机；区分事实、示例选择、假设与未验证结论。
- 每个专题只有一套场景和物理流程；可视化是同一流程的可选功能，不用选项分发到另一套重复的初始化与物理循环。
- 导入统一放文件头部；优先官方配置和默认实现；按职责拆分到必要程度，不为几行显示设置新增后端文件、子类或加载机制。
- 机器人模型优先本地官方支持、来源可核查的现成资产；未明确要求不自编几何/质量/惯性作主线模型；区分自定义任务与自制机器人。
- 评估按每个并行环境相同回合配额统计，比较学习前、学习后与默认 PD 基线；固定基座检查不能证明浮动基座站立，短训练只证明管线可运行。

## 验证与交付

- 先写教程与实现，再做与改动相称的最小验证，把结论补回文档；对比实验必须有明确问题、控制条件与结论。
- 教程命令按工作区根目录组织，使用 `conda activate isaaclab-3.0`；不重复添加 `source conda.sh`、`cd`。
- 检查本地源码一致性、Python/命令语法和文档链接；可视化改动验证开启与关闭，结束后停止本次测试服务。
- 根仓库统一管理专题与工程，远程为 Gitee `origin/main`；提交与推送流程见根 README，不提交日志、权重等生成物。