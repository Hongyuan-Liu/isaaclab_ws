# 教程任务篇批次 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 写完任务篇第 8—13 章（命令/动作/观测/奖励/终止与事件/课程，各对应一个配置文件），更新 README 链接；各章回到第 7 章调用时序总图定位。

**Architecture:** 纯文档批次，不改任何工程代码。六章各为一个任务，按配置文件分章。每章以本工程配置为对象、官方源码为事实依据，讲清"要做什么→对应代码→接口与参数含义→本例结果"。这些是配置/机制讲解章，**原则上不运行**（设计 §4 的运行时章节是 3/5/15/16/17，不含 8–13）；用代码摘录、数值推导和形状计算讲清。"测试"是作者核对（源码一致性、命令语法、链接有效性）＋按规范清单通读审读。

**Tech Stack:** Markdown 教程；事实核对依据本地 `IsaacLab/` v3.0.0（e3f7d9ff）源码与工程配置文件；Conda `isaaclab-3.0`（如需检查）。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称"设计"，§7 第 8–13 章）。实施者同时读设计与本计划；章节大纲以设计 §7 为准，本计划钉死事实来源、关键锚点、设计未定的决策与核对方法。

## Global Constraints

每条任务都隐含包含本节全部约束。

- 不修改 `projects/g1_locomotion/` 的任何文件；教程只引用和摘录代码。发现注释与实际行为不符或疑似问题，记录交用户决定（设计 §2）。
- 不改动附录 A1、A2；不新增其他任务，不讨论改进算法（设计 §2）。
- 事实来源：本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码与工程配置文件；正文外部链接只用官方公开文档和宇树官方模型库（设计 §3）。数值/权重/公式以源码为准，发现与设计不一致按源码写并告知用户（设计 §9）。
- 命令从工作区根目录执行，使用 `conda activate isaaclab-3.0`（非交互 shell 先 `source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh`）（设计 §3）。
- 章节独立：正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用（设计 §3）。各章回到第 7 章总图定位是设计授权，但不预告后续章节、不写"后面再讲"。
- 验证从简（设计 §4）：第 8–13 章原则上不运行；用代码摘录、数值推导、形状计算；某易误解点确需一次简单运行澄清时最多一处，先说明问题；作者核对不写进正文。
- 写作遵守 `topics/专题编写规范.md`（术语首现解释、技术对照表保留、事实与解释分开、缩放/随机/推扰按规范第二节讲清等）。
- 反目标（设计 §2）：不逐行复述代码注释或只翻译配置字段；不每节机械附运行验证；不用后续章节的实现解释当前机制；不把推测写成事实。
- 环境已装好：绝不执行安装命令，不重复安装、不重新解析依赖（CLAUDE.md）。
- 各章守本配置 territory：命令章不展开动作/观测细节，奖励章不展开事件随机化，等等；跨章只引用已学概念或第 7 章总图。
- 提交只触及 `topics/IsaacLab基础探究/` 下章节文件与 README；提交信息中文短句，结尾加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。在当前分支 `codex/manager-course-06-14` 提交，不 push。

## Review Focus

设计隐含、任务篇最容易漏掉的五类失效，按最可能咬到读者的顺序排列；每条都在所属任务的核对步骤里钉住。

1. **配置数值/权重/公式与源码不符**：19 奖励项权重与公式、观测 96×5=480/99×5=495、命令 ranges/limit_ranges、事件参数、课程 threshold/increment 照抄旧稿或设计未核对。→ 各章 Step 1 逐项溯源到配置文件。
2. **函数来源混淆**：官方 `isaaclab.envs.mdp` vs 官方速度任务 `isaaclab_tasks.core.velocity.mdp`（track_lin_vel_xy_yaw_frame_exp、feet_slide、terrain_levels_vel）vs 本工程 `task_mdp`（joint_power、gait_contact、swing_clearance、lin_vel_cmd_levels）。→ ch11/ch13 来源核对。
3. **坐标系/单位/量纲/顺序错误**：命令机体系（+x 前/+y 左/+z 左转）、推扰世界系且为速度增量非最终速度、观测"func→噪声→scale→历史"顺序、joint_vel_rel 默认角速度 0、scale 不限制输入范围。→ 各章核对。
4. **随机化/初态/推扰/课程混为一谈**：startup 物理随机化（material/torso_mass）vs reset 初态采样（root_state/joint_state）vs interval 推扰（push）vs 课程难度调整（terrain/velocity）；add vs scale、joint_state velocity_range(-1,1) 乘默认 0 仍 0。→ ch12/ch13 区分。
5. **跨章 territory 扩张/前向引用**：各章展开他章细节或预告后续。→ 各章 Step 4 通读范围检查。

## File Structure

| 文件 | 职责 | 任务 |
| --- | --- | --- |
| `topics/IsaacLab基础探究/8-命令速度目标怎样产生.md` | 第 8 章 命令 | Task 1 |
| `topics/IsaacLab基础探究/9-动作从网络输出到关节目标.md` | 第 9 章 动作 | Task 2 |
| `topics/IsaacLab基础探究/10-观测策略和价值网络看到什么.md` | 第 10 章 观测 | Task 3 |
| `topics/IsaacLab基础探究/11-奖励怎样评价一步.md` | 第 11 章 奖励 | Task 4 |
| `topics/IsaacLab基础探究/12-终止与事件.md` | 第 12 章 终止与事件 | Task 5 |
| `topics/IsaacLab基础探究/13-课程难度怎样随表现变化.md` | 第 13 章 课程 | Task 6 |
| `topics/IsaacLab基础探究/README.md` | 每完成一章把"待写"标题升级为带链接表格行 | 各任务 |

**文件名决策（我的调用）：** 如上（设计标题去掉全角冒号"："作文件名）。README 链接文字用设计 §7 标题措辞（含冒号），链接目标为上述文件名。不动其他章节、A1/A2、projects/、IsaacLab/。

## 事实来源与关键锚点（我已核对配置；实施者写作时以源码再核对一遍）

工程配置目录：`projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/`；自定义函数：`tasks/velocity/mdp/`。官方继承类源码在 `IsaacLab/source/`（isaaclab/envs/mdp、isaaclab_tasks/core/velocity/mdp、isaaclab/managers）。

**ch8 命令**（`commands_cfg.py`）：`VelocityCommandCfg(mdp.UniformVelocityCommandCfg)` 新增 `limit_ranges`（lin_vel_x (-0.5,1.0)、lin_vel_y (-0.3,0.3)、ang_vel_z (-0.2,0.2)）；`base_velocity`：resampling_time_range (10,10)、rel_standing_envs 0.02、heading_command False、rel_heading_envs 1.0、debug_vis True、ranges 三分量均 (-0.1,0.1)。机体系；重置立即重采样；play_mode 把 ranges 改为 limit_ranges（env_cfg.py:77）。命令经 generated_commands 进观测、经 track_* 进奖励、经 lin_vel_cmd_levels 被课程扩大。

**ch9 动作**（`actions_cfg.py`）：`joint_position = JointPositionActionCfg(asset_name robot, joint_names [".*"] 29, scale 0.25, use_default_offset True)`。目标=动作×0.25+默认关节角（运行时关节顺序）；scale 不限输入范围；隐式 PD 执行器；同一动作在 4 个物理步保持（第 7 章 decimation）；clip 与执行器限制区别（本例未裁剪策略输出）。

**ch10 观测**（`observations_cfg.py`）：`joint_selection()` 每次返回新 `SceneEntityCfg("robot")`。policy 组单帧 3+3+3+29+29+29=96（base_ang_vel scale0.2 噪声±0.2、projected_gravity 噪声±0.05、velocity_commands 无噪声、joint_pos_rel 噪声±0.01、joint_vel_rel scale0.05 噪声±1.5、last_action），history_length 5、history_order "term"、enable_corruption True → 480。critic 组额外 base_lin_vel(3)、无噪声 → 99×5=495、enable_corruption False。处理顺序 func→噪声→scale→历史拼接。obs_groups 映射 actor→policy/critic→critic（PPO cfg）。观测噪声 vs 策略探索噪声区分。

**ch11 奖励**（`rewards_cfg.py`＋`mdp/rewards.py`）：19 项，每步总奖励=Σ(func×weight)×dt(0.02)。来源三类：官方 mdp（track_ang_vel_z_exp/is_alive/lin_vel_z_l2/ang_vel_xy_l2/joint_vel_l2/joint_acc_l2/action_rate_l2/joint_pos_limits/joint_deviation_l1/flat_orientation_l2/base_height_l2/undesired_contacts）、官方速度 mdp（track_lin_vel_xy_yaw_frame_exp、feet_slide）、task_mdp（joint_power、gait_contact、swing_clearance）。权重：track_linear 1.0(std0.5)、track_yaw 0.5(std0.5)、alive 0.15、vertical_velocity -2.0、angular_velocity -0.05、joint_velocity -0.001、joint_acceleration -2.5e-7、action_change -0.05、joint_limits -5.0、power -2e-5、arm_posture -0.1、waist_posture -1.0、hip_posture -1.0、upright -5.0、height -10.0(target0.78)、gait 0.5(period0.8/offsets(0,0.5)/stance0.55/cmd norm>0.1)、sliding -0.2(>1N)、clearance 1.0(target0.1/std0.05/tanh2.0)、non_foot_contacts -1.0(>1N，排除 ankle)。自定义推导：phase_contact_score（相位=((elapsed%period/period)+offsets)%1，期望接触==实际→0/1/2）、clearance_score（exp(-Σ(高度误差²×tanh(tanh_mult×速度))/std)，除 std 非 std²）、joint_power（|applied_effort×joint_vel| 求和，applied_effort 为估算）、moving_command（三分量联合 norm>0.1，不做单位换算）。纯函数与环境接口分离原因。feet_sensor/feet_asset 两个选择器（preserve_order）。

**ch12 终止与事件**（`terminations_cfg.py`＋`events_cfg.py`）：终止 timeout(time_out=True→truncated)、low_height(root_height_below_minimum，minimum_height 0.2→terminated)、tilt(bad_orientation，limit_angle 0.8rad≈45.8°→terminated)。事件六项：material(startup，randomize_rigid_body_material，静/动摩擦(0.3,1.0)、恢复(0,0)、num_buckets 64、make_consistent False，机器人全刚体)、torso_mass(startup，randomize_rigid_body_mass，torso_link，(-1,3) add、uniform、recompute_inertia True、min_mass 1e-6)、external_wrench(reset，apply_external_force_torque，torso_link，力/力矩(0,0)→不施加)、root_state(reset，reset_root_state_uniform，pose x/y±0.5、yaw±3.14，velocity 全 0)、joint_state(reset，reset_joints_by_scale，position(1,1)、velocity(-1,1) 但默认角速度 0 乘后仍 0)、push(interval，push_by_setting_velocity，interval(5,5)，世界 x/y±0.5 速度增量非最终速度)。区分初态采样/物理随机化/推扰；startup 一次性（第 7 章）。

**ch13 课程**（`curriculum_cfg.py`＋`mdp/curricula.py`）：terrain(官方 terrain_levels_vel：距原点水平距离>4m 升级、<目标速度×最大回合时长×0.5 降级；本例全平地只换放置位置不起伏)、velocity(task_mdp.lin_vel_cmd_levels：score=_episode_sums[track_linear][env_ids].mean()/max_episode_length_s；条件 common_step_counter%max_episode_length==0 且 score>weight×threshold(0.8)；lin_vel_x/y 范围±increment(0.1) clamp 到 limit_ranges，不调 ang_vel_z；返回 lin_vel_x 上界供日志)。课程在 _reset_idx 调用（第 7 章）；课程 vs 随机化区别；与 limit_ranges 关系。

---

### Task 1: 第 8 章 命令（设计 §7 第 8 章）

**Files:** Create `8-命令速度目标怎样产生.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 8 章、ch8 锚点、commands_cfg.py、官方 UniformVelocityCommandCfg 源码、第 7 章总图（命令 compute 时机）。Produces 第 8 章＋README 行。

- [ ] **Step 1: 核对命令事实** — Read commands_cfg.py 与官方 UniformVelocityCommandCfg（ranges/limit_ranges/resampling/rel_standing_envs/heading 语义）；核对锚点数值；记录设计-vs-源码不一致（按源码）。
- [ ] **Step 2: 写第 8 章** — 核心问题：速度目标怎样产生。三分量与机体系坐标→ranges 与 limit_ranges 区别→重采样时间（各环境独立计时、重置立即重采样）→rel_standing_envs 静止比例与 heading_command/rel_heading_envs→命令怎样进观测（generated_commands）与奖励（track_*）→play_mode 为何直接用 limit_ranges。回到第 7 章 command_manager.compute 时机。代码摘录完整配置类。
- [ ] **Step 3: 作者核对** — 数值/坐标溯源；命令项名 base_velocity 与观测/奖励/课程引用一致；外部链接官方；无跨章跳转/前向引用。原则上不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开动作/观测/课程内部规则（引用已学概念即可）。
- [ ] **Step 5: 更新 README 链接** — 第 8 章移入任务篇表格，链接 `8-命令速度目标怎样产生.md`；重跑链接检查脚本（系统 python3，期望 ch1–8+A1/A2 非空）。
- [ ] **Step 6: 提交** — `git add` 第 8 章＋README；中文提交信息＋Co-Authored-By。

### Task 2: 第 9 章 动作（设计 §7 第 9 章）

**Files:** Create `9-动作从网络输出到关节目标.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 9 章、ch9 锚点、actions_cfg.py、官方 JointPositionActionCfg/ImplicitActuatorCfg 源码、第 5 章执行器/第 7 章 decimation。Produces 第 9 章＋README 行。

- [ ] **Step 1: 核对动作事实** — Read actions_cfg.py 与官方 JointPositionActionCfg（process_action/apply_action、scale/offset/use_default_offset、clip）；核对 scale 0.25、默认偏置、运行时关节顺序；记录不一致。
- [ ] **Step 2: 写第 9 章** — 核心问题：网络输出怎样变成关节目标。关节选择与顺序（joint_names [".*"]、运行时顺序）→scale=0.25 与 use_default_offset（目标=动作×0.25+默认角）→原始动作→处理后目标→执行器→实际力矩链路→clip 与执行器限制区别（本例未裁剪）→同一动作 4 物理步不变（第 7 章）。代码摘录完整配置类。
- [ ] **Step 3: 作者核对** — 链路顺序对源码；scale 不限输入范围、默认偏置非当前角；外部链接官方；无跨章/前向。原则上不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开执行器内部 PD 求解（第 5 章已讲）或观测 last_action 细节。
- [ ] **Step 5: 更新 README 链接** — 链接 `9-动作从网络输出到关节目标.md`；链接检查期望 ch1–9+A1/A2。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

### Task 3: 第 10 章 观测（设计 §7 第 10 章）

**Files:** Create `10-观测策略和价值网络看到什么.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 10 章、ch10 锚点、observations_cfg.py、官方 ObservationManager/各观测函数源码、第 7 章观测 compute 时机。Produces 第 10 章＋README 行。

- [ ] **Step 1: 核对观测事实** — Read observations_cfg.py 与官方观测函数/噪声/历史处理；核对 policy 96/critic 99、scale/噪声、处理顺序 func→噪声→scale→历史；逐项推 480/495；记录不一致。
- [ ] **Step 2: 写第 10 章** — 核心问题：策略和价值网络看到什么。policy/critic 非对称（critic 额外 base_lin_vel、无噪声）→各项含义/坐标系/缩放/噪声→处理顺序→历史帧（history_length 5、history_order term）→逐项推 480/495→joint_selection 作用（每次新配置）→enable_corruption→观测噪声 vs 策略探索噪声区分。代码摘录完整观测组。
- [ ] **Step 3: 作者核对** — 维度推导逐项相加正确；噪声/scale 顺序对源码；joint_vel_rel 默认角速度 0；外部链接官方；无跨章/前向。原则上不运行（480 靠推导，不专门跑）。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开 PPO obs_groups 映射细节（第 14 章）或奖励如何使用观测。
- [ ] **Step 5: 更新 README 链接** — 链接 `10-观测策略和价值网络看到什么.md`；链接检查期望 ch1–10+A1/A2。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

### Task 4: 第 11 章 奖励（设计 §7 第 11 章）

**Files:** Create `11-奖励怎样评价一步.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 11 章、ch11 锚点、rewards_cfg.py＋mdp/rewards.py、官方奖励函数源码、第 7 章 reward.compute 时机。Produces 第 11 章＋README 行。

- [ ] **Step 1: 核对奖励事实** — Read rewards_cfg.py（19 项权重/参数/来源）＋mdp/rewards.py（自定义函数）＋官方 track_lin_vel_xy_yaw_frame_exp/feet_slide；逐项核对权重符号量级与公式；记录不一致。
- [ ] **Step 2: 写第 11 章** — 核心问题：怎样评价一步。19 项分组（跟踪/存活/平稳性惩罚/关节与能耗/姿态/步态与接触）→每项函数来源（官方 mdp/官方速度 mdp/task_mdp）、输入、公式、权重符号量级→奖励乘 dt 与按项汇总→自定义 gait_contact（相位/支撑比例）、swing_clearance、joint_power 推导→纯函数 phase_contact_score/clearance_score 与环境接口分离原因。代码摘录完整配置与关键函数。
- [ ] **Step 3: 作者核对** — 19 项权重/公式逐项对源码；三类来源标清；clearance 除 std 非 std²、moving_command 联合 norm>0.1、applied_effort 估算；外部链接官方；无跨章/前向。原则上不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开事件随机化（第 12 章）或课程如何用 track_linear（第 13 章）。
- [ ] **Step 5: 更新 README 链接** — 链接 `11-奖励怎样评价一步.md`；链接检查期望 ch1–11+A1/A2。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

### Task 5: 第 12 章 终止与事件（设计 §7 第 12 章）

**Files:** Create `12-终止与事件.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 12 章、ch12 锚点、terminations_cfg.py＋events_cfg.py、官方终止/事件函数源码、第 7 章事件四时机/_reset_idx。Produces 第 12 章＋README 行。

- [ ] **Step 1: 核对终止与事件事实** — Read terminations_cfg.py＋events_cfg.py 与官方函数；核对阈值（0.2m/0.8rad）、六事件 mode/参数（material 64 桶、torso_mass add(-1,3)、root_state pose、joint_state scale、push interval 5s 世界系增量）；记录不一致。
- [ ] **Step 2: 写第 12 章** — 核心问题：何时结束回合、怎样随机化与推扰。time_out vs 失败终止（truncated/terminated）→高度/倾斜阈值→事件 startup/reset/interval 三时机（第 7 章）→材质/躯干质量随机化（add vs scale、作用对象、recompute_inertia、对最终值影响）→外部力矩（本例 0 不施加）→根部/关节重置采样（joint_state velocity(-1,1) 乘默认 0 仍 0）→按速度推扰（间隔/幅度/世界系/增量非最终）。区分初态采样/物理随机化/推扰。
- [ ] **Step 3: 作者核对** — 阈值/事件参数对源码；add vs scale、坐标系、增量语义；startup 一次性；外部链接官方；无跨章/前向。原则上不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开课程（第 13 章）或奖励项公式（第 11 章）。
- [ ] **Step 5: 更新 README 链接** — 链接 `12-终止与事件.md`；链接检查期望 ch1–12+A1/A2。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

### Task 6: 第 13 章 课程（设计 §7 第 13 章）

**Files:** Create `13-课程难度怎样随表现变化.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 13 章、ch13 锚点、curriculum_cfg.py＋mdp/curricula.py、官方 terrain_levels_vel 源码、第 7 章课程在 _reset_idx 调用、第 8 章 limit_ranges。Produces 第 13 章＋README 行。任务篇凑齐。

- [ ] **Step 1: 核对课程事实** — Read curriculum_cfg.py＋mdp/curricula.py＋官方 terrain_levels_vel；核对 terrain 升降级阈值（>4m/<目标速度×20×0.5）、velocity score 公式/threshold 0.8/increment 0.1/步数整数倍条件/clamp limit_ranges；记录不一致。
- [ ] **Step 2: 写第 13 章** — 核心问题：难度怎样随表现变化。地形等级课程（本例全平地启用后只换放置位置不起伏）→lin_vel_cmd_levels 评分来源（_episode_sums 均值÷最大回合时长）、阈值（>weight×0.8）、增量（±0.1）、上限（limit_ranges）、调用时机（_reset_idx 且步数整数倍）→课程 vs 随机化区别→与 limit_ranges 关系。代码摘录完整配置与函数。
- [ ] **Step 3: 作者核对** — score 公式/条件/增量对源码；terrain 平地无起伏；课程在重置前调用（第 7 章）；外部链接官方；无跨章/前向。原则上不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开命令采样内部（第 8 章）或奖励公式（第 11 章）。
- [ ] **Step 5: 更新 README 链接** — 链接 `13-课程难度怎样随表现变化.md`；链接检查期望 ch1–13+A1/A2；任务篇六章齐。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

---

## Self-Review

**1. Spec coverage:** 设计 §7 第 8/9/10/11/12/13 章 → Task 1–6；§8.4 每章更新 README → 各 Task Step 5；§4 验证从简（8–13 不运行）→ 各 Task Step 3；§7 各章回到第 7 章总图 → 各 Task Step 2。无遗漏。

**2. Step scan:** 每步一个可核对动作；锚点给配置事实供逐项溯源；写作给大纲来源（设计 §7）与取舍，不代写正文。

**3. Type consistency:** 文件名全程一致；链接检查脚本复用前篇形式；锚点与各 Task 引用一致；base_velocity/track_linear 等跨章引用名一致。

**4. Review Focus:** 五类失效钉在各 Task Step 1 溯源（1/2/3）、ch12/13 区分（4）、Step 4 范围通读（5）。

**5. Proportion:** 六章计划；锚点是溯源所需事实地图（非正文转录）；大纲引用设计 §7；代码块仅链接检查脚本。