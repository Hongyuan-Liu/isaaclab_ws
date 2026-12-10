# 教程基础篇（第 1—4 章）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按设计重置 README 导航，从头写出基础篇第 1—4 章，完成后交用户审阅。

**Architecture:** 文档批次，不改工程代码。Task 1 重置 README；Task 2—5 各写一章，顺序为第 2 → 3 → 4 → 1 章（第 1 章的“本例运行组合”与第 2 章组件表、第 3 章命令一致，最后写最稳妥；正文仍按 1—4 的阅读顺序衔接，不预告后续章节）；Task 6 做基础篇整批一致性审读。

**Tech Stack:** Markdown 教程；事实来源为本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码、`projects/g1_locomotion/` 代码、`~/.isaaclab/install_profile.yaml`、官方 v3.0.0 文档；运行在 Conda `isaaclab-3.0`，默认物理 GPU 7（进程内 `cuda:0`）。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称“设计”），§0、§2—§4、§7 第 1—4 章、§8。

## Global Constraints

- **从头写，不参考旧稿**：不读 `git show HEAD:...` 中的旧章节、已删除的旧计划和 `.superpowers/cumulative-rulings.md`（设计 §0）。事实只以源码、工程代码、profile 和官方文档为准。
- 不修改 `projects/g1_locomotion/`、`IsaacLab/`、附录 A1/A2；发现工程注释与实际行为不符，记录交用户决定（设计 §2）。
- **绝不执行安装命令**（`conda create`、`pip install`、`isaaclab.sh --install`、`git clone`），不重复安装、不重新解析依赖（CLAUDE.md）。
- 写作遵守现行 `topics/专题编写规范.md`；章节独立：正文不跳转其他专题、工程 docs 或框架源码路径，工程文件可用代码链接；外部链接只用官方公开文档和宇树官方模型库（设计 §3）。
- 验证从简（设计 §4）：第 1 章不运行；第 2 章只跑检查命令；第 3 章一次 4 环境 20 步零动作；第 4 章最多一次 `isaaclab list_envs --keyword G1Locomotion`。作者核对不写进正文。
- 非交互 shell 激活：`source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0`。GPU 任务前先 `nvidia-smi`，记录实际设备。仿真命令需 `OMNI_KIT_ACCEPT_EULA=yes`；SSH 环境用 `--viz none`。
- 提交：中文短句，结尾 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`；在 `codex/manager-course-06-14` 提交，只 `git add` 本任务文件，不 push；运行产物（logs/ 等）不提交。

## Review Focus

1. **命令与本机/源码不符**：环境名、版本、`--install` 选项、`--no-deps`、CLI 子命令与选项名。
2. **把“核对过”写成“本机重跑过”**：安装命令只核对，检查命令才实跑，正文如实说明。
3. **首章越界**：第 1 章提前讲管理器内部、PPO 细节或课程范围（规范“首章不提前展开”）。
4. **第 4 章越界**：展开插件加载、递归导入、wrapper/runner 链路（规范：留给第 7、15 章）。
5. **章间不一致**：第 1 章的本例组合 ↔ 第 2 章组件表；第 1 章左膝例子 ↔ 第 3 章零动作解释。

## File Structure

| 文件 | 任务 |
| --- | --- |
| `topics/IsaacLab基础探究/README.md` | Task 1 重置，Task 2—5 各补一行链接 |
| `topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md` | Task 2 |
| `topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md` | Task 3 |
| `topics/IsaacLab基础探究/4-创建ManagerBased工程.md` | Task 4 |
| `topics/IsaacLab基础探究/1-认识IsaacLab3.0.md` | Task 5 |

## 事实锚点（已核对；写作时以源码再核一遍）

**安装（第 2 章）**

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
python -m pip install --no-deps -e projects/g1_locomotion
```

- `isaaclab --help` 的 `--install` 说明（`IsaacLab/source/isaaclab/isaaclab/cli/__init__.py:277-300`）：核心子包总会安装；额外功能 `rl[rsl-rl|skrl|sb3|rl-games]`、`visualizer[kit|rerun|viser]`；方括号选项在 Linux 下要加引号；默认 `all`。
- `command_install`（`IsaacLab/source/isaaclab/isaaclab/cli/commands/install.py:1126`）：没有 `cmake` 时用 `sudo apt-get` 装 `cmake build-essential`（:73）；只有显式写 `isaacsim` 才装 Isaac Sim，所以第 3 步要单独装；`_ensure_cuda_torch`（:290）从 `https://download.pytorch.org/whl/cu130` 装固定版本 torch/torchvision；以可编辑方式安装子包。
- 本机实测（2026-11-18）：解释器 `/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python`，Python 3.12.16；isaacsim 6.2.0.0；isaaclab 28.0.0；isaaclab-visualizers 2.1.0；rsl-rl-lib 5.5.1；torch 2.11.0+cu130（`torch.version.cuda` = 13.0）；viser 1.1.1；g1_locomotion 0.1.0（可编辑，指向 `projects/g1_locomotion`）；GPU 7 上 1000×1000 全 1 矩阵相乘求和 = 1e9，设备名 NVIDIA GeForce RTX 3090。其余子包版本见 profile 的 `editable_packages`。
- profile 的 `intentional_overrides`：`fsspec`、`urllib3` 由 Isaac Lab 根 `pyproject.toml` 的 `[tool.uv].override-dependencies` 有意覆盖，`pip check` 报冲突不用修。`compatibility_command` 不写入主线（设计 §7）。
- 背景短注（设计 §7）：子模块固定 v3.0.0（`git submodule update --init --recursive`）；可编辑与 `--no-deps`；Conda 激活钩子注入 `.runtime/` 图形库；`pip check` 冲突。

**官方命令（第 3 章）**

- `isaaclab list_envs`（`IsaacLab/source/isaaclab/isaaclab/cli/commands/list_envs.py`）：导入 `isaaclab_tasks` 并加载 `isaaclab.tasks` entry points；只列带 `env_cfg_entry_point` 的任务；五列 `S. No.`、`Task Name`、`Entry Point`、`Config`、`RL Libraries`；选项 `--keyword`、`--all`、`--show_presets`；不加 `--keyword`/`--all` 时，从当前目录向上找最近的 `pyproject.toml`，在工程目录里只列本工程任务（:91-114），在工作区根目录（没有 `pyproject.toml`）列全部。
- `isaaclab zero_agent`：`--task`、`--num_envs`、`--max_steps`（不给就一直运行）、`--device`、`--viz`/`--visualizer` 等。运行命令：`OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 isaaclab zero_agent --task G1Locomotion-Velocity-Flat-G1 --num_envs 4 --max_steps 20 --device cuda:0 --viz none`（实施时先 `--help` 确认，按实际输出解读空间形状）。
- 步数换算：`sim.dt=0.005`、`decimation=4` → 每个环境步 0.02 s，20 步 = 0.4 s 仿真时间（以 `env_cfg.py` 为准）。
- 空间形状由运行输出确认（设计给的是 policy (4, 480)、critic (4, 495)、动作 (4, 29)）。
- Manager-based 与 Direct 对照：用 `isaaclab list_envs --keyword Cartpole` 找官方两个 Cartpole 任务，以输出的入口列区分。

**工程骨架（第 4 章）**

- 生成器：`IsaacLab/tools/template/`（`cli.py`、`generator.py`、`templates/`）；入口与选项以源码为准。
- `projects/g1_locomotion/pyproject.toml`：`[project.entry-points."isaaclab.tasks"]` 下 `g1_locomotion = "g1_locomotion.tasks"`。
- 注册：`tasks/velocity/config/g1/__init__.py`，`TASK_ID = "G1Locomotion-Velocity-Flat-G1"`，`entry_point="isaaclab.envs:ManagerBasedRLEnv"`，`disable_env_checker=True`，kwargs `env_cfg_entry_point=...env_cfg:G1VelocityEnvCfg`、`rsl_rl_cfg_entry_point=...agents.rsl_rl_ppo_cfg:G1PPORunnerCfg`。
- 配置组合：`env_cfg.py` 的 `G1VelocityEnvCfg` 字段与 `scene_cfg`/`commands_cfg`/`actions_cfg`/`observations_cfg`/`rewards_cfg`/`terminations_cfg`/`events_cfg`/`curriculum_cfg` 的对应；`mdp/` 只有 `rewards.py`、`curricula.py`。
- `scripts/`：`train.sh|py`、`play.sh|py`、`evaluate.py`、`evaluation_stats.py`、`check_model.py`、`inspect_usd.py`、`inspect_robot.py`；日志目录 `projects/g1_locomotion/logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/`。

**概念（第 1 章）**

- 左膝例子：从 `assets/g1.py` 读左膝默认角（设计给 0.3 rad），从 `actions_cfg.py` 读 `scale`（设计给 0.25），动作 1 → 目标 0.3 + 0.25 × 1 = 0.55 rad；目标不等于实际角度。
- 五类数据：命令、观测、动作、奖励、结束信息。
- 并行环境：结合 `num_envs`（本例 4096，在 `env_cfg.py` 中设置）讲“相同模型与规则，各自保存状态、接收动作和处理回合重置”（规范“语言与段落组织”第一条）。

---

### Task 1: 重置 README 导航

**Files:** Modify `topics/IsaacLab基础探究/README.md`

- [ ] **Step 1：** 按设计 §7 的 17 章标题和两篇附录重写目录，按设计的五篇分组。未实现的章节只列标题，不加链接；附录 A1、A2 文件存在，保留链接。“你要解决的问题”一列用设计 §7 的核心问题；“用什么判断理解了”一列等章节写完再填。开头一段说明这套教程的目标与运行约定（工作区根目录、`conda activate isaaclab-3.0`）。
- [ ] **Step 2：** 检查 README 里没有指向不存在文件的链接：`grep -o "](.*\.md)" README.md` 并逐个 `ls`。
- [ ] **Step 3：** 提交 README，信息“按设计重置教程目录”。

### Task 2: 第 2 章 搭建与检查 Isaac Lab 环境

**Files:** Create `topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md`；Modify README

- [ ] **Step 1：读材料。** 设计 §7 第 2 章条目、规范全文、`install_profile.yaml`、`install.py` 上述段落、官方 v3.0.0 安装说明。
- [ ] **Step 2：写正文。** 开头说明要装出什么、本机已装好、命令供新机器复现；组件与版本表；安装前（机器要求、`nvidia-smi`、版本对应）；六步安装逐条讲来源、选项、效果，背景短注放在首次相关处；检查（解释器与 Python 版本、关键包版本、CUDA 小矩阵运算、`isaaclab list_envs --keyword G1Locomotion`），每条写清应看到什么、证明什么。不写配套检查脚本，不展开仿真接口或可视化操作（规范）。
- [ ] **Step 3：实跑检查命令**，输出按实际结果摘录。不跑安装命令。
- [ ] **Step 4：核对**：安装命令逐条对照事实锚点；每条命令首次出现时已解释；验证边界写清（安装命令未在本机重跑）。
- [ ] **Step 5：从头通读审读**（规范最后一节清单）。
- [ ] **Step 6：** README 第 2 章加链接、补“用什么判断理解了”；提交本章与 README，信息“写第 2 章：搭建与检查 Isaac Lab 环境”。

### Task 3: 第 3 章 使用官方命令并认识任务工作流

**Files:** Create `topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md`；Modify README

- [ ] **Step 1：读材料。** 设计 §7 第 3 章条目、规范、`list_envs.py`、`isaaclab --help`、`isaaclab zero_agent --help`、zero/random agent 与 train/play 入口源码（只为确认谁产生动作）、`env_cfg.py` 的仿真节奏。
- [ ] **Step 2：写正文。** CLI 来源与帮助；`list_envs` 五列与工程目录过滤；`zero_agent` 零动作的物理含义（目标为默认关节角）；`num_envs`、`max_steps` 与仿真时间；空间形状只读不展开；四个入口谁产生动作；Manager-based 与 Direct（Cartpole 两任务对照）。
- [ ] **Step 3：运行**：`nvidia-smi` 后跑一次 4 环境 20 步零动作，摘录并解读输出（空间形状、步数换算、退出行为）；再跑 `list_envs --keyword Cartpole` 对照入口列。
- [ ] **Step 4：核对**：选项名与 `--help` 一致；形状与运行输出一致；没有提前展开管理器内部。
- [ ] **Step 5：从头通读审读。**
- [ ] **Step 6：** README 加链接与判断标准；提交，信息“写第 3 章：使用官方命令并认识任务工作流”。

### Task 4: 第 4 章 创建 Manager-based 工程

**Files:** Create `topics/IsaacLab基础探究/4-创建ManagerBased工程.md`；Modify README

- [ ] **Step 1：读材料。** 设计 §5.1（方案 B）、§7 第 4 章条目、规范中“工程入门专题”“工程创建入门”两条、生成器源码、`pyproject.toml`、注册文件、`env_cfg.py`、各 `*_cfg.py` 与 `agents/`、`mdp/`、`scripts/`。
- [ ] **Step 2：写正文。** 按设计六点：骨架从哪来（生成器一小节）；`pyproject.toml` 与 entry points、可编辑安装；`gym.register` 与两个字符串入口（只讲使用关系）；`G1VelocityEnvCfg` 字段表与对应文件，`__post_init__` 点到为止，`agents/` 与环境配置独立；职责地图（改什么去哪个文件）；`scripts/` 职责与日志目录。代码摘录用完整配置类或函数。
- [ ] **Step 3：运行（可选）**：`isaaclab list_envs --keyword G1Locomotion`，确认注册生效。
- [ ] **Step 4：核对**：字段表与 `env_cfg.py` 逐项一致；职责地图的文件全部存在；没有展开插件加载、递归导入、wrapper/runner 链路。
- [ ] **Step 5：从头通读审读。**
- [ ] **Step 6：** README 加链接与判断标准；提交，信息“写第 4 章：创建 Manager-based 工程”。

### Task 5: 第 1 章 认识 Isaac Lab 3.0

**Files:** Create `topics/IsaacLab基础探究/1-认识IsaacLab3.0.md`；Modify README

- [ ] **Step 1：读材料。** 设计 §7 第 1 章条目、规范（尤其“首章不提前展开”“读者熟悉 Isaac Gym”两条）、`assets/g1.py`、`actions_cfg.py`、`env_cfg.py`、已写好的第 2—4 章（只为保持一致）。
- [ ] **Step 2：写正文。** 三方分工；从手写仿真循环到配置驱动（模型、资产配置、场景配置、任务配置、算法配置、权重的区分；原先手写的工作由谁承接）；一次交互的五类数据与左膝 0.55 rad 例子；并行环境；本例运行组合与 3.0 的主要变化（几条要点）；物理与显示的分工；职责判断练习；官方参考资料。以段落为主，只在逐项对照时用表。
- [ ] **Step 3：核对**：左膝默认角与 `scale` 从源码读出；本例组合与第 2 章组件表一致；没有后续章节细节（课程范围、管理器内部、PPO 参数）。
- [ ] **Step 4：从头通读审读。**
- [ ] **Step 5：** README 加链接与判断标准；提交，信息“写第 1 章：认识 Isaac Lab 3.0”。

### Task 6: 基础篇整批一致性审读

- [ ] **Step 1：** 按 1→4 顺序连续通读，检查：概念先解释再使用；第 1 章引入的术语在第 2—4 章用法一致；没有“后面再讲”代替必要解释；没有跳转其他专题或框架源码路径。
- [ ] **Step 2：** README 链接全部有效，四章“判断标准”已填。
- [ ] **Step 3：** 有修改则提交，信息“基础篇整批审读修正”。
- [ ] **Step 4：** 交用户审阅，汇报：每章实跑了什么、结果如何；哪些只核对未运行；与设计不一致之处（按源码写的地方）；工程注释疑点（如有）。

## Self-Review

- 设计 §6.2 → Task 1；§7 第 1—4 章 → Task 5、2、3、4；§8 第 1、2 步 → Task 1、6。
- 验证原则 §4：每章的运行量与设计一致；安装命令不执行。
- “不参考旧稿”写在 Global Constraints 第一条。
