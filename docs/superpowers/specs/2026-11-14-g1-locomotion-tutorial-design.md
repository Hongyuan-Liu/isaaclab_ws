# G1 Locomotion 系统教程设计

日期：2026-11-14（2026-11-18 修订：全部章节从头重新实现）
位置：`topics/IsaacLab基础探究/`

## 0. 当前状态与本轮范围（2026-11-18）

用户已删除旧版第 1—17 章和各批实施计划。本轮按本设计从头规划、重新实现全部 17 章：**不参考旧稿、旧计划和旧审阅记录**（含 `.superpowers/cumulative-rulings.md`），事实只以本地源码、工程代码、`~/.isaaclab/install_profile.yaml` 和官方公开文档为准。第 6.1 节的规范修改已落地，现行 `topics/专题编写规范.md` 即写作依据；第 6.2 节的 README 需按本设计重置。后续章节对前面章节的引用（例如第 1 章的左膝例子、五类数据、并行环境定义，第 2 章的组件表）在写作时逐批保持一致。

## 1. 意图

`projects/g1_locomotion/` 的代码已经有了注释，但注释只能说明局部，讲不清各部分的职责、要求、配置机制和运行机制。为此要写一套系统的中文教程，以这个工程为唯一主线，同时达到两个目标：

1. 读者能熟练使用 Isaac Lab 3.0，包括官方命令、Manager-based 工作流、配置体系以及训练、演示、评估入口。
2. 读者对 g1_locomotion 有深入、完整的认识：每个文件负责什么、每项配置怎样生效、一次环境步和一次训练迭代内部发生了什么。

目标定位是入门机器人学习的经典参考。读者熟悉 Python 和 Isaac Gym 式的手写仿真循环，第一次接触 Isaac Lab。

## 2. 目标、非目标与反目标

**目标**
- 规划完整的 17 章，再按顺序实现。第一批实现第 1—4 章（基础篇），之后逐篇推进。
- 每章围绕一个明确问题展开，以工程的真实代码为讲解对象，讲清"要做什么 → 对应代码 → 接口与参数含义 → 本例结果"。
- 运行机制（第 7、15 章）讲到具体的调用顺序和执行者，依据本地 Isaac Lab v3.0.0 源码核对。

**非目标**
- 不修改 `projects/g1_locomotion/` 的任何文件。教程只引用和摘录代码。写作中如果发现注释与实际行为不符或疑似有问题，记录下来交给用户决定。
- 不写成 Isaac Lab API 手册，只讲本工程用到的接口，以及理解这些接口所需的周边知识。
- 不改动附录 A1、A2。
- 不新增站立等其他任务，也不讨论改进算法。

**反目标**（技术上完成但仍算失败的情况）
- 逐行复述代码注释，或者只是给配置字段配上翻译。
- 每节都机械地附上"运行验证"，把概念讲解变成一堆实验。
- 用后续章节的实现来解释当前机制，或者用"后面再讲"代替当前需要的解释。
- 把推测写成事实，比如凭印象描述框架的内部行为而不核对源码。

## 3. 约束

- **写作规范**：遵守 `topics/专题编写规范.md`，以讲课的口吻、由问题推动叙述（"站着讲授"）。第 6 节列出的规范修改先落地，之后的写作以修改后的规范为准。
- **事实来源**：接口和行为以本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码为准；正文的外部链接只用官方公开文档和宇树官方模型库。
- **环境**：命令从工作区根目录执行，先激活本例工程自己的 `projects/g1_locomotion/.venv`；GPU 默认物理卡 7（进程内 `cuda:0`）。
- **文件组织**：正文为 `topics/IsaacLab基础探究/<序号>-<主题>.md`，不建子目录；导航只放在该组的 `README.md`。
- **章节独立**：按规范要求，正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用。

## 4. 验证原则（本次与用户商定）

验证的优先级不高，要把握好度：

- 章节本身的操作就是运行时（第 3 章零动作、第 5 章资产检查、第 15 章短训练、第 16 章演示、第 17 章评估），才给出命令、应看的输出和结果解读。
- 讲配置和机制时，用代码摘录、数值推导和形状计算讲清楚即可，不附加实验。例如 480 维观测靠逐项相加推出，不需要专门跑一次。
- 只有当某个容易误解的点能用一次简单运行澄清时，才加一个小实验，而且一章最多一两处。
- 作者核对（源码一致性、命令语法、链接有效性）照常做，但不写进正文。

## 5. 方案选择

### 5.1 第 4 章的写法

| 方案 | 做法 | 取舍 |
| --- | --- | --- |
| A | 用官方生成器生成 Cartpole 工程，讲完生成、安装、注册、运行，再对照到 G1 | 读者有一次亲手生成的体验；但 Cartpole 占掉篇幅，和工程主线有一层隔阂 |
| **B（选定）** | 直接以 g1_locomotion 为对象讲工程骨架；生成器只用一小节说明"骨架从哪来" | 与"把工程讲透"的目标一致，为后续章节提供整体地图；少了一次亲手生成 |

用户选择 B。

### 5.2 整体结构

| 方案 | 做法 | 取舍 |
| --- | --- | --- |
| 按教学主题自由组织 | 按"控制""感知""学习"等主题切分，跨多个文件讲解 | 叙述灵活，但读者难以把知识对应到具体文件 |
| **按工程职责分篇、任务篇按配置文件分章（选定）** | 资产→场景→环境机制→各职责配置→训练→评估 | 读完一章就能独立修改对应文件；结构和工程一一对应，便于查阅 |

在任务篇之前插入"环境怎样运转"一章（第 7 章），先给出调用时序的总图，再逐个讲配置。用户已确认这份目录。

## 6. 规范与导航的配套修改

在写第 1 章之前完成：

1. **`topics/专题编写规范.md`**
   - 加入第 4 节的验证原则。相应地放宽第二节表格中的"实用检查"列，以及第五、六节中"每组命令都要说明验证了什么"等硬性要求，改为"按需"。
   - 删除第三节中"当前保留 01—06，已删除 07—14"这类过时的状态描述，改为指向专题目录。
   - 现有条款"工程创建入门不展开插件加载、递归导入、环境构造调用或 wrapper/runner 内部链路"保留，并注明这些内容分别由第 7 章（环境机制）和第 15 章（训练链路）负责讲解。
   - 删除对 `work_records/` 的引用（该目录已不存在）。作者核对记录不再单独归档，必要时写在提交信息中。
2. **`topics/IsaacLab基础探究/README.md`**：按第 7 节的目录重写。尚未实现的章节只列标题，不加链接，避免出现失效链接；每实现一章补上链接。

## 7. 章节设计

每章列出：要回答的核心问题、讲解对象（工程文件）、必须讲清的内容。表中的数值来自当前工程代码，写作时以源码为准再核对一遍。

### 基础篇

**第 1 章 认识 Isaac Lab 3.0**（`1-认识IsaacLab3.0.md`，新写）
- 核心问题：已有 G1 模型，要让它跟踪速度，仿真、任务和学习各自负责什么？
- 内容：Isaac Lab 的使用范围（强化学习、模仿学习等工作流，本教程为何选强化学习速度跟踪）；三方分工；从手写仿真循环到框架执行（先区分两种写法通用的模型、资产配置、场景配置、任务配置、算法配置、权重，再对照 Direct 与 Manager-based 两种任务逻辑写法，最后看本例用 Manager-based 怎样承接原来的手写工作）；一次交互的五类数据；并行环境；本例的运行组合与 3.0 的主要变化；物理与显示的分工；官方参考资料。本章不设练习。
- 写法：讲课口吻，由问题推动；以段落为主，只在确实需要逐项对照时用表；不提前出现后续章节的细节（如课程采样范围）；3.0 与 2.x 的差异写成几条要点。
- 必须讲到（后续章节会引用）：左膝 0.3 + 0.25 × 1 = 0.55 rad 作为“配置 ≠ 响应”的锚点；五类数据（命令、观测、动作、奖励、结束信息）；并行环境“相同模型与规则、各自保存状态”的定义。
- 不需要运行。

**第 2 章 搭建与检查 Isaac Lab 环境**（`2-搭建与检查IsaacLab环境.md`，新写）
- 核心问题：怎样在 Ubuntu 上安装 Isaac Lab 3.0 环境？（与 README 一致）
- 本章只讲通用的环境搭建，**不依赖本仓库的 `projects/`，也不安装 `g1_locomotion`**；读者要能只凭本章在自己的目录里搭出环境（用户要求）。结构分两层（用户一步步追问后确定：先装源码环境，自己的工程是之后的事）：
  1. **源码环境**（运行官方任务、做环境检查）：`git clone` 后在 `IsaacLab/` 里 `uv sync --locked --extra all --extra isaacsim --extra video`，建 `IsaacLab/.venv`；激活后直接 `isaaclab …`，或在 `IsaacLab/` 里 `uv run`（环境只建一次，`uv run` 只检查，第二次约 0.09 秒）。从工作区根目录运行，日志落在根目录 `logs/`，不弄脏 `IsaacLab/`。
  安装用 `--extra all --extra isaacsim --extra video`（`all` 是常用组合，不含 isaacsim 与 video；不用 `--all-extras`，它多装约 140 个包、含 GitHub 依赖）。已实测：在已有基础环境上多装 18 个包、4 分 19 秒，`.venv` 29 GB（独占 0.11 GB）；`list_envs` 139 项，RSL-RL 与 skrl 的 Cartpole 短训练、`--viz viser`、moviepy 导入均正常。第 5 节“安装其他依赖”：补可选功能要写全组合重跑 `uv sync`（只写 `--extra wandb` 预演会卸 102 个包）；第三方包临时用 `uv pip install`（`uv run` 不动，`uv sync` 会卸，`--inexact` 保留，均已实测）；不要在 `IsaacLab/` 里 `uv add`；长期依赖放外部工程 `uv add`。
  2. **外部工程**（开发自己的任务，官方 “External (recommended)”）：已激活环境时 `isaaclab --new --non_interactive --project_path . --name my_project --author …`，把依赖改成 `"isaaclab-dev[rsl-rl,isaacsim]"`，在工程里 `uv sync`、`uv run`，加依赖用 `uv add`。每个工程一个 `.venv` 和 `uv.lock`。
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  mkdir isaaclab_ws && cd isaaclab_ws
  git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
  cd IsaacLab && uv sync --locked --extra all --extra isaacsim --extra video && cd ..
  source IsaacLab/.venv/bin/activate
  ```
  **为什么不臃肿**（已实测）：uv 用硬链接安装，同一文件系统上再建一个含 Isaac Sim 的环境约 15 秒、独占 0.04 GB；缓存和工程不在同一文件系统（如 `/tmp`）时退回复制，每个环境 25 GB。`uv run` 是非精确同步，漏写 `--extra` 不会卸 Isaac Sim；不带该选项的 `uv sync` 会卸 86 个包，所以工程里把 `isaacsim` 直接写进 `dependencies`。
- 此前方案及放弃原因：(1) 自写根 `pyproject.toml` 的 uv workspace——读者无法复现；(2) 根目录手动 `uv venv` + `uv sync --active` 官方锁文件——`uv sync` 是精确同步，后装的包会被冲掉，需要 `--inexact` 等说明，读者难懂，且与官方“一工程一环境”不一致。
- 安装前：服务器配置（系统、GPU、驱动、内存，不写官方最低要求）与 `nvidia-smi`；要安装的软件只列 uv、Isaac Lab 源码、Python、Isaac Sim，其余随安装解析、不逐项列版本；Isaac Sim 版本由 Isaac Lab 标签决定，指出两处可查。文档按“开发者照着做”的口吻写。
- 不再使用：Conda、`isaaclab.sh`（v3.0.0 已弃用）、`.runtime/` 图形库和 Conda 激活钩子。
- 检查（三层，在源码环境里）：`uv pip list | grep isaacsim`（有远程桌面时可再 `isaacsim`）；`isaaclab list_envs`（139 项）；`Isaac-Cartpole` 3 轮短训练（`--rl_library rsl_rl --viz none`）。桌面启动 `isaacsim` 与 `--viz kit` 没有在无桌面的服务器上验证。
- 验证边界：生成、`uv sync`、`list_envs`、Cartpole 短训练、`uv add` 后环境不变等都已在本机实跑（见上）；没有在干净机器上从头走过一遍首次约 30 分钟的下载。

**第 3 章 使用官方命令并认识任务工作流**（新写）
- 核心问题：怎样按任务 ID 运行环境，由谁提供动作？
- 内容：`isaaclab` CLI 及其帮助；**给本例工程 `g1_locomotion` 建环境**（工程目录里 `uv sync`，工程的 `pyproject.toml` 已含 isaacsim、rsl-rl、viser、video 依赖；激活 `projects/g1_locomotion/.venv`，用 `list_envs` 确认；工程在第一次用到它的本章建环境，不放在第 2 章）；`list_envs` 输出的五列（序号、任务 ID、入口、环境配置入口、学习库）各是什么含义，以及在工程目录下不加 `--keyword` 时只列本工程任务；`zero_agent` 的命令选项与运行（只读输出的最后几行：构造完成、Gym 空间形状（4, 480）、（4, 495）、（4, 29）、正常结束）；零动作在 G1 中的含义（目标为默认关节角，不是平衡控制器），`max_steps` 与仿真时间的关系只在选项表中带一句，不展开内部机制；`zero_agent`/`random_agent`/`train`/`play` 分别由谁产生动作；Manager-based 与 Direct 的分工（用官方 Cartpole 两个任务对照）。
- 运行：一次 4 环境、20 步的零动作，并解读输出。本章不设练习。

**第 4 章 创建 Manager-based 工程**（新写，方案 B）
- 核心问题：一个外部工程怎样变成可以按 ID 运行的任务，开发时要改什么去哪里改？
- 内容：
  1. 骨架从哪来：官方生成器的 External、`src` 布局模板，一小节说明它生成了什么。
  2. `pyproject.toml`：包元数据、`[project.entry-points."isaaclab.tasks"]`、可编辑安装。
  3. 注册：`tasks/velocity/config/g1/__init__.py` 中的 `gym.register`，`entry_point` 和两个字符串入口（`env_cfg_entry_point`、`rsl_rl_cfg_entry_point`）。只讲使用关系，不追踪框架内部的加载链（留给第 7 章）。
  4. 配置组合：`G1VelocityEnvCfg` 的字段表（scene、commands、actions、observations、rewards、terminations、events、curriculum）及对应文件，`__post_init__` 只点到为止；`agents/` 与环境配置相互独立。
  5. 职责地图：要改模型、场景、目标、控制、输入、评分、结束、随机化、难度、算法时分别去哪个文件；`mdp/` 只放必要的自定义函数，其余用官方实现。
  6. `scripts/`：train/play 的 shell 与 Python 入口；检查与评估脚本列出职责，详细内容留给后续章节；日志目录结构。
- 运行：不强制。最多一次 `isaaclab list_envs --keyword G1Locomotion`，确认注册生效。

### 资产与场景篇

**第 5 章 接入与配置 G1 资产**
- 讲解对象：`assets/g1.py`、`assets/data/`、`scripts/inspect_usd.py`、`scripts/inspect_robot.py`。
- 内容：USD 模型的来源与目录结构；`ArticulationCfg` 的 spawn、init_state（默认姿态、`JOINT_NAMES` 的顺序）、执行器分组与 PD 增益、力矩/速度限制；模型自带值、框架默认值与显式覆盖的区别；固定基座和浮动基座。
- 运行：`inspect_usd`（不启动仿真）；`inspect_robot` 固定基座下给左膝加 0.2 rad 偏移，比较目标角与实际角。说明这项实验不能证明机器人能站立。
- 从第 1 章移来（第 1 章只给 PD 公式和“目标不等于实际角”的结论）：隐式执行器（`ImplicitActuatorCfg`）的 PD 力矩由 PhysX 在求解中一并计算；实际角偏离目标的原因：负载（站立时体重和地面反力压弯膝盖，弹簧只在偏离时出力，所以稳态有偏差）、力矩上限、关节之间互相牵连。注意固定基座实验去掉了地面负载，负载的影响要说明清楚，不能拿固定基座结果代表站立情况。

**第 6 章 组织场景与仿真节奏**
- 讲解对象：`scene_cfg.py`，以及 `env_cfg.py` 的 `__post_init__`。
- 内容：`InteractiveSceneCfg` 与 `{ENV_REGEX_NS}`；地形生成器与环境原点（为什么 `env_spacing` 不决定实际间距）；`RayCasterCfg` 高度扫描（起点、方向、网格、坐标系）；`ContactSensorCfg`（历史长度、作用的刚体）；灯光；`dt=0.005`、`decimation=4`、20 s 回合与 1000 个环境步的换算；`PhysxCfg` 缓冲容量；默认材质。
- 运行：按需，原则上不跑。

### 环境机制篇

**第 7 章 Manager-based 环境怎样运转**
- 讲解对象：本地 v3.0.0 源码中的 `ManagerBasedRLEnv` / `ManagerBasedEnv`，结合本工程的配置。
- 内容：从任务 ID 到环境对象（注册表 → 解析配置入口 → 命令行参数覆盖 → 构造环境）；构造阶段场景与各管理器的创建顺序；`step()` 内部的执行顺序（动作处理 → decimation 个物理步 → 终止 → 奖励 → 重置 → 命令更新 → 事件 interval → 观测）；回合重置时机与 `reset` 事件；startup 事件只执行一次；课程在什么时候被调用。每一步说明谁执行、处理什么数据、何时生效。
- 本章是后续任务篇的总图，任务篇各章回到这张图定位。执行顺序必须逐行核对源码。
- 运行：不需要。

### 任务篇

**第 8 章 命令：速度目标怎样产生**
- 讲解对象：`commands_cfg.py`（`VelocityCommandCfg` 继承 `UniformVelocityCommandCfg`）。
- 内容：三个分量与坐标系；`ranges` 与 `limit_ranges`；重采样时间；静止环境的比例与 heading 等字段；命令怎样进入观测和奖励；`play_mode` 为什么直接使用 `limit_ranges`。

**第 9 章 动作：从网络输出到关节目标**
- 讲解对象：`actions_cfg.py`。
- 内容：`JointPositionActionCfg` 的关节选择与顺序、scale=0.25、`use_default_offset`；原始动作 → 处理后目标 → 执行器 → 实际力矩的完整链路；clip 与执行器限制的区别；同一动作在 4 个物理步中保持不变。从第 1 章移来：一个目标只保持一个环境步（0.02 s），关节可能来不及到达，也可能越过目标再被拉回。

**第 10 章 观测：策略和价值网络看到什么**
- 讲解对象：`observations_cfg.py`。
- 内容：policy 与 critic 两组观测（非对称 actor-critic，critic 额外读取线速度）；各项的含义、坐标系、缩放、噪声；处理顺序；历史帧；逐项推出 480 维和 495 维；`joint_selection()` 的作用；`enable_corruption` 与观测噪声；区分观测噪声和策略探索噪声。

**第 11 章 奖励：怎样评价一步**
- 讲解对象：`rewards_cfg.py`，`mdp/rewards.py`。
- 内容：19 项分组讲解（跟踪、存活、平稳性惩罚、关节与能耗惩罚、姿态、步态与接触）；每项的函数来源（官方 mdp、官方速度任务 mdp、本工程 `task_mdp`）、输入、公式、权重符号与数量级；奖励乘 dt 与按项汇总；自定义函数 `gait_contact`（相位、支撑比例）、`swing_clearance`、`joint_power` 的推导；纯函数 `phase_contact_score`、`clearance_score` 与环境接口分开的原因。

**第 12 章 终止与事件**
- 讲解对象：`terminations_cfg.py`，`events_cfg.py`。
- 内容：time_out 与失败终止的区别（是否属于超时截断）；根部高度与倾斜两个阈值；事件的 startup/reset/interval 三种时机；材质和躯干质量随机化（add 还是 scale，作用对象，对最终值的影响）；外部力矩；根部与关节的重置采样；按速度推扰（间隔、幅度、坐标系）。区分初态采样、物理随机化和推扰。

**第 13 章 课程：难度怎样随表现变化**
- 讲解对象：`curriculum_cfg.py`，`mdp/curricula.py`。
- 内容：地形等级课程（本例全是平地，启用后不会产生起伏）；`lin_vel_cmd_levels` 的评分来源、阈值、增量、上限与调用时机；课程与随机化的区别；与 `limit_ranges` 的关系。

### 训练与评估篇

**第 14 章 PPO 与 RSL-RL 配置**
- 讲解对象：`agents/rsl_rl_ppo_cfg.py`。
- 内容：一次训练迭代的含义（每个环境 24 步 × 4096 个环境）；`obs_groups` 怎样把观测组映射给 actor/critic；网络结构与 ELU；高斯动作分布与 init_std；PPO 各参数（clip、熵、epoch、mini-batch、adaptive 学习率与 KL、gamma、lam、梯度裁剪）的含义及本例取值；`init_at_random_ep_len` 的作用。

**第 15 章 训练链路：从命令到 `learn`**
- 讲解对象：`scripts/train.sh`、`scripts/train.py`，官方 `run_train_cli`、RSL-RL wrapper 与 runner（依据本地源码）。
- 内容：shell 设置 GPU 与 EULA；切换工作目录到工程根，使日志落在工程内；CLI 参数怎样覆盖环境和算法配置；环境创建 → wrapper → `OnPolicyRunner` → `learn` 的循环（采样、计算回报、更新）；日志目录、`params/`、`run.json`、检查点；续训与 `--checkpoint latest`。
- 运行：32 个环境、3 轮的短训练，解读输出与目录。说明短训练只能证明管线能跑。

**第 16 章 策略演示与导出**
- 讲解对象：`scripts/play.sh`、`scripts/play.py`，`play_mode()`，官方 `run_play_cli`。
- 内容：演示与训练在配置上的差异；检查点的查找与加载条件（观测、动作、网络结构必须一致）；JIT/ONNX 导出；`--viz` 的选择与 `--real-time`（查看器的详细内容引用附录 A1 的知识，但在正文中独立讲清当前操作所需的部分）。
- 运行：一次演示。

**第 17 章 评估：G1 是否学会了速度跟踪**
- 讲解对象：`scripts/evaluate.py`、`scripts/evaluation_stats.py`、`scripts/check_model.py`。
- 内容：为什么要求每个环境完成相同数量的完整回合；三种模式（默认 PD、未训练网络、训练后网络）分别控制了什么变量；指标（速度误差、存活时长、失败比例、姿态）；怎样读结论；`check_model.py` 的离线核对。
- 运行：按需。如果有可用的检查点，跑一次比较；没有时说明命令并解释输出结构。

## 8. 交付节奏

1. 按第 6.2 节重置 README：17 章与两篇附录只列标题，未实现的章节不加链接。
2. 按篇推进：基础篇（1—4）→ 资产与场景篇（5—6）→ 环境机制篇（7）→ 任务篇（8—13）→ 训练与评估篇（14—17）。每篇开始前写该篇实施计划，每章写完从头通读审读（按规范最后一节的清单），每篇完成后交用户审阅，再进入下一篇。
3. 每完成一章，更新 README 的链接。

## 9. 留给作者自行决定

- 每章内部的小节划分、过渡写法和例子选择，只要符合第 7 节的范围。
- 哪些参数放正文、哪些集中到章末参数表。
- 代码摘录的长度，原则是展示完整的配置类或函数，不截成零散字段。
- 是否使用 Mermaid 图（第 7、15 章的时序图建议使用）。
- 本设计中的数值以源码为准，发现不一致时按源码写，并告知用户。
