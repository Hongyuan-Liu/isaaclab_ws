# 教程资产与场景篇批次 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 写完资产与场景篇第 5—6 章（第 5 章 接入与配置 G1 资产、第 6 章 组织场景与仿真节奏），更新 README 链接，凑齐本篇后交用户审阅。

**Architecture:** 纯文档批次，不改任何工程代码。两章各为一个任务：第 5 章以 `assets/g1.py` 与两个 inspect 脚本为对象（含 inspect_usd 与固定基座 inspect_robot 两次运行），第 6 章以 `scene_cfg.py` 与 `env_cfg.py.__post_init__` 为对象（原则上不跑）。每章的"测试"是作者核对（源码一致性、命令语法、链接有效性）＋设计规定的运行＋按规范清单通读审读。沿用基础篇批次已验证的模式。

**Tech Stack:** Markdown 教程；事实核对依据本地 `IsaacLab/` v3.0.0（e3f7d9ff）源码与工程实际文件；检查命令在 Conda `isaaclab-3.0` 中运行；旧稿经 `git show 68ac231^` 取回。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称"设计"，§7 第 5/6 章）。实施者同时读设计与本计划；章节内容大纲以设计 §7 为准，本计划只钉死设计未定的决策、事实来源与核对方法。

## Global Constraints

每条任务都隐含包含本节全部约束。

- 不修改 `projects/g1_locomotion/` 的任何文件；教程只引用和摘录代码。发现注释与实际行为不符或疑似问题，记录交用户决定（设计 §2）。
- 不改动附录 A1、A2；不新增站立等其他任务，不讨论改进算法（设计 §2）。
- 事实来源：本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码与工程实际文件；正文外部链接只用官方公开文档和宇树官方模型库（设计 §3）。数值以源码为准，发现与设计不一致按源码写并告知用户（设计 §9）。
- 命令从工作区根目录执行，使用 `conda activate isaaclab-3.0`（非交互 shell 先 `source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh`）；GPU 默认物理卡 7（进程内 `cuda:0`）；跑 GPU 任务前先 `nvidia-smi` 看负载并记录实际设备（设计 §3、CLAUDE.md）。
- 章节独立：正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用（设计 §3）。
- 验证从简（设计 §4）：第 5 章的运行时就是 inspect_usd 与 inspect_robot 各一次；第 6 章原则上不跑；讲配置和机制用代码摘录、数值推导和形状计算；作者核对（源码一致性、命令语法、链接有效性）照常做但不写进正文。
- 写作遵守 `topics/专题编写规范.md`（基础篇 Task 1 已更新：验证从简、按需检查、术语首现解释、技术对照表保留等）。
- 反目标（设计 §2）：不逐行复述代码注释或只翻译配置字段；不每节机械附运行验证；不用后续章节的实现解释当前机制，不用"后面再讲"代替当前需要的解释；不把推测写成事实。
- 环境已装好：实施者只运行检查/演示命令，**绝不执行教程正文里描述的安装命令**，不重复安装、不重新解析依赖（CLAUDE.md 硬约束）。
- 注册/加载链、管理器内部、奖励/观测/事件细节留给后续章节（第 7 章环境机制、任务篇）；第 5/6 章只讲资产与场景本身，不追踪框架内部调用链、不预告。
- 提交只触及 `topics/IsaacLab基础探究/` 下章节文件与 README；提交信息用中文短句，结尾加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。在当前分支 `codex/manager-course-06-14` 上提交，不 push。

## Review Focus

设计隐含、单章写作最容易漏掉的五类失效，按最可能咬到读者的顺序排列；每条都在所属任务的核对步骤里钉住。

1. **资产事实与源码不符**：PD 增益（Kp/Kd）、力矩/速度限制、关节顺序、默认姿态照抄旧稿或设计而未核对。→ Task 1 逐项溯源到 `assets/g1.py`（四组执行器、29 关节、init_state）。
2. **模型来源链接不合规**：用 Gitee 仓库链接或非官方来源（旧稿有 Gitee 链接）。应只用宇树官方模型库（manifest 记 `huggingface.co/datasets/unitreerobotics/unitree_model`）与官方文档。→ Task 1 链接检查。
3. **inspect_robot 运行边界夸大**：把固定基座单关节实验说成能证明机器人站立。设计明确"这项实验不能证明机器人能站立"。→ Task 1 运行解读步骤钉住边界。
4. **场景数值/坐标系错误**：射线数（17×11=187）、接触历史长度（3）、env_spacing 与实际原点间距、dt/decimation/回合换算（20 s÷0.02=1000 步）、射线起点/方向/坐标系。→ Task 2 逐项溯源到 `scene_cfg.py`/`env_cfg.py`。
5. **提前展开后续章节**：第 5/6 章泄露管理器内部、奖励/观测/事件细节，或追踪注册加载链（留给第 7 章）。→ Task 1/2 通读复核。

## File Structure

| 文件 | 职责 | 任务 |
| --- | --- | --- |
| `topics/IsaacLab基础探究/5-接入与配置G1资产.md` | 第 5 章：USD 来源、ArticulationCfg、PD 执行器、固定/浮动基座、两次 inspect 运行 | Task 1 创建（当前不存在） |
| `topics/IsaacLab基础探究/6-组织场景与仿真节奏.md` | 第 6 章：InteractiveSceneCfg、地形与环境原点、射线/接触传感器、灯光、仿真节奏、PhysX 缓冲、默认材质 | Task 2 创建（当前不存在） |
| `topics/IsaacLab基础探究/README.md` | 组导航：每完成一章把对应"待写"标题升级为带链接表格行 | Task 1/2 各补一条 |

**文件名决策（我的调用）：** 第 5 章用 `5-接入与配置G1资产.md`（沿用旧文件名与规范树示例）；第 6 章用 `6-组织场景与仿真节奏.md`（设计 §7 新标题，非旧"组织场景与配置传感器"）。README 链接文字用设计 §7 标题措辞（"接入与配置 G1 资产""组织场景与仿真节奏"），链接目标为上述文件名。不动其他章节、A1/A2、projects/、IsaacLab/。

## 事实来源（实施者先读再写）

**第 5 章：**
- 旧稿：`git show '68ac231^:topics/IsaacLab基础探究/5-接入与配置G1资产.md'`（USD 来源、读模型、初态、PD、膝实验的技术事实；注意旧稿含 Gitee 仓库链接，按规范替换为官方来源）。
- `projects/g1_locomotion/src/g1_locomotion/assets/g1.py`：`G1_CFG`（ArticulationCfg）、`JOINT_NAMES`（29）、`FEET_NAMES`、`MODEL_DIR/MODEL_PATH`。
- `projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/`：`g1_29dof_rev_1_0.usd`（入口）、`configuration/`（base/physics/sensor）、`manifest.json`（来源仓库/commit/sha256/meters_per_unit/up_axis）、`来源说明.md`、`UPSTREAM_README.md`。
- `projects/g1_locomotion/scripts/inspect_usd.py`（pxr 读 USD，不启动仿真）、`inspect_robot.py`（手动仿真循环，固定基座左膝 PD）。

**第 6 章：**
- 旧稿：`git show '68ac231^:topics/IsaacLab基础探究/6-组织场景与配置传感器.md'`（场景/地形/传感器/节奏的技术事实；旧稿含工程 docs 相对链接，按规范去除跳转）。
- `projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/scene_cfg.py`：`FLAT_TERRAIN_CFG`、`FlatSceneCfg`（terrain/robot/height_scanner/contact_forces/light）。
- `projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py`：`__post_init__`（seed/decimation/episode_length_s/sim.dt/render_interval/PhysxCfg/physics_material/visualizer/terrain curriculum）。

## 关键事实锚点（写作时以源码再核对一遍）

- 执行器四组（`g1.py`）：hip_yaw_pitch（5 关节，effort 88/vel 32，hip Kp100/Kd2、waist_yaw Kp200/Kd5）、hip_roll_knee（4 关节，effort 139/vel 20，hip_roll Kp100/Kd2、knee Kp150/Kd4）、ankle_upper_body（16 关节，effort 25/vel 37，Kp40）、wrist_pitch_yaw（4 关节，effort 5/vel 22，Kp40/Kd1）；armature 均 0.01。左膝属 hip_roll_knee 组（Kp150/Kd4）。
- 默认姿态（`g1.py` init_state）：根 pos (0,0,0.8)、rot xyzw (0,0,0,1)；膝 0.3、hip_pitch −0.1、ankle_pitch −0.2 等；joint_vel 全 0。soft_joint_pos_limit_factor 0.9。fix_root_link=False（浮动基座）。
- inspect_robot 默认：`--num_envs 1 --steps 240 --joint-name left_knee_joint --target-offset 0.2 --fixed-base`；HOLD_STEPS=40；左膝目标 0.3+0.2=0.5 rad；dt 0.005。
- 射线（`scene_cfg.py` height_scanner）：附 torso_link，offset pos (0,0,20)，ray_alignment="yaw"，GridPatternCfg resolution 0.1 size [1.6,1.0] → 17×11=187 条，mesh_prim_paths /World/ground，update_period 0.02。
- 接触（contact_forces）：prim_path `{ENV_REGEX_NS}/Robot/[^/]*`，history_length 3，track_air_time True，update_period 0.005。
- 地形（FLAT_TERRAIN_CFG）：size (8,8)、num_rows 9、num_cols 21、border_width 20、sub_terrains 仅 flat（MeshPlaneTerrainCfg）；max_init_terrain_level 8；physics_material 静/动摩擦 1.0、combine multiply。
- 节奏（`env_cfg.py`）：num_envs 4096、env_spacing 2.5（生成地形下实际原点由地形块决定，不保证 2.5 m）；seed 42、decimation 4、episode_length_s 20、sim.dt 0.005 → 环境步 0.02 s、20 s=1000 步；PhysxCfg gpu_max_rigid_patch_count=10×2^15=327680；默认材质取自地形；ViserVisualizerCfg 默认查看器。

---

### Task 1: 第 5 章 接入与配置 G1 资产（设计 §7 第 5 章）

**Files:**
- Create: `topics/IsaacLab基础探究/5-接入与配置G1资产.md`
- Modify: `topics/IsaacLab基础探究/README.md`（补第 5 章链接行）

**Interfaces:**
- Consumes: 设计 §7 第 5 章大纲；`assets/g1.py`、`assets/data/`、两个 inspect 脚本；旧稿技术事实；更新后的编写规范。
- Produces: 完整的第 5 章；README 资产与场景篇新增第 5 章表格行（链接 `5-接入与配置G1资产.md`）。

**保留与取舍（我的调用）：**
- 主线：模型属性、默认姿态和驱动怎样共同决定关节响应。从 USD 来源→读模型→ArticulationCfg（spawn/init_state/执行器）→固定/浮动基座→两次 inspect 运行。
- USD 来源只用宇树官方模型库（manifest 的 `huggingface.co/datasets/unitreerobotics/unitree_model`）与官方文档；**去除旧稿的 Gitee 仓库链接**。模型目录结构、manifest 的 sha256/meters_per_unit/up_axis 作为本机样例交代。
- 讲清模型自带值、框架默认值与显式覆盖的区别（如 fix_root_link、disable_gravity、求解器迭代次数、PD 增益哪些来自配置覆盖）。
- 执行器四组与 PD 增益、力矩/速度限制按 `g1.py` 逐项讲；JOINT_NAMES 顺序与"按名查列、不能用清单下标直接控制"要点（inspect_robot.py:108-109 体现）。
- inspect_robot 是基础实验脚本（手动启动/步进仿真），不是训练循环；正文说明它与官方训练入口的分工，但不追踪框架内部。
- 运行边界：固定基座单关节实验**不能证明浮动基座能站立**（设计明确要求说明）。

- [ ] **Step 1: 取回旧稿并核对资产事实**

Run:
```bash
git show '68ac231^:topics/IsaacLab基础探究/5-接入与配置G1资产.md' > /tmp/old_ch5.md
```
Read: `assets/g1.py`、`assets/data/g1_29dof/manifest.json` 与 `来源说明.md`、`inspect_usd.py`、`inspect_robot.py`。核对四组执行器关节数（5+4+16+4=29）、左膝 Kp150/Kd4/effort139/vel20、默认膝角 0.3、inspect_robot 默认 offset 0.2/HOLD_STEPS 40。记录任何旧稿/设计与源码不一致（按源码写）。

- [ ] **Step 2: 按设计 §7 第 5 章大纲写第 5 章**

核心问题领起：模型属性、默认姿态和驱动怎样共同决定关节响应。内容：USD 模型来源与目录结构 → 读 USD 确认连杆/关节（inspect_usd）→ ArticulationCfg 的 spawn/init_state（默认姿态、JOINT_NAMES 顺序）→ 执行器分组与 PD 增益、力矩/速度限制 → 模型自带值/框架默认值/显式覆盖区别 → 固定基座与浮动基座 → inspect_robot 运行与解读。讲课口吻、问题推动；代码摘录展示完整配置类或关键块，不截成零散字段。

- [ ] **Step 3: 运行两次 inspect 核对正文**

Run（inspect_usd 不需 GPU；inspect_robot 需 GPU，先看负载）:
```bash
source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0
python projects/g1_locomotion/scripts/inspect_usd.py
nvidia-smi
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python projects/g1_locomotion/scripts/inspect_robot.py \
  --num_envs 1 --steps 240 --fixed-base --device cuda:0 --viz none
```
Expected: inspect_usd 打印刚体与关节名称/路径/连接（不启动仿真）；inspect_robot 打印 `[MODEL] environments=1 joints=29 fixed_base=True`、`[JOINT] name=left_knee_joint ... kp=150.00 kd=4.00 effort_limit_nm=139.00 velocity_limit_rad_s=20.00`、`[TARGET]` 目标 0.3→0.5、`[STATE]` 实际角逐渐逼近 0.5、`[RESULT] max_error_rad` 较小。正文的运行命令、应看输出与解读以实际运行为准；明确说明固定基座实验不能证明站立。**不执行任何安装命令。**

- [ ] **Step 4: 作者核对＋通读审读**

核对：每个资产数值溯源到 g1.py/manifest；外部链接仅宇树官方模型库与官方文档（无 Gitee/非官方）；命令选项与脚本一致；无跨专题/工程 docs/框架源码跳转；无管理器内部/奖励观测细节、无加载链追踪、无"后面再讲"；运行边界已说明。按规范清单从头通读（概念先解释再使用、术语首现解释、单位/坐标系/形状、上下文衔接）。

- [ ] **Step 5: 更新 README 链接**

把第 5 章从资产与场景篇"待写"移入表格，链接 `5-接入与配置G1资产.md`，问题/验收按本章内容写。重跑链接检查脚本（系统 python3）：
```bash
python3 - <<'PY'
import re, pathlib
root = pathlib.Path('topics/IsaacLab基础探究')
links = re.findall(r'\]\(([^)]+\.md)\)', (root/'README.md').read_text())
for l in links:
    p = root / l
    assert p.exists() and p.stat().st_size > 0, f'broken/empty: {l}'
print('links OK:', links)
PY
```
Expected: 链接含 ch1–ch5+A1+A2，全部非空。

- [ ] **Step 6: 提交**

```bash
git add topics/IsaacLab基础探究/5-接入与配置G1资产.md topics/IsaacLab基础探究/README.md
git commit -m "写第 5 章：接入与配置 G1 资产

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: 第 6 章 组织场景与仿真节奏（设计 §7 第 6 章）

**Files:**
- Create: `topics/IsaacLab基础探究/6-组织场景与仿真节奏.md`
- Modify: `topics/IsaacLab基础探究/README.md`（补第 6 章链接行）

**Interfaces:**
- Consumes: 设计 §7 第 6 章大纲；`scene_cfg.py`、`env_cfg.py.__post_init__`；旧稿技术事实；更新后的编写规范；Task 1 已建立的场景/机器人术语。
- Produces: 完整的第 6 章；README 资产与场景篇新增第 6 章表格行（链接 `6-组织场景与仿真节奏.md`）。资产与场景篇凑齐。

**保留与取舍（我的调用）：**
- 主线：多台 G1 站在哪里、怎样取得地面与接触信息，以及仿真按什么节奏推进。
- InteractiveSceneCfg 与 `{ENV_REGEX_NS}`；地形生成器与环境原点——**为什么 env_spacing 不决定实际间距**（生成地形下原点由地形块位置决定，env_cfg.py:29 注释）。
- RayCasterCfg 高度扫描：起点（torso 上移 20 m）、方向（yaw 对齐、世界向下）、网格（17×11=187）、坐标系；ContactSensorCfg：历史长度 3、作用刚体（Robot 下一层）、track_air_time。
- 灯光（共享穹顶光，只影响显示）；dt=0.005、decimation=4、20 s 回合=1000 环境步的换算；PhysxCfg 缓冲容量（gpu_max_rigid_patch_count 327680，是接触存储容量不是步数/迭代）；默认材质（取自地形，机器人材质随机化归 events）。
- 传感器更新周期（射线 0.02 s、接触 0.005 s）与物理步/环境步/显示节奏分清。
- **原则上不跑**（设计 §7 第 6 章"运行：按需，原则上不跑"）；用代码摘录、数值推导和形状计算讲清。若某易误解点确需一次简单运行澄清，最多一处，且先说明问题。
- 不追踪场景/管理器创建的内部调用链（留给第 7 章）；不展开奖励/观测如何使用这些传感器数据（留给任务篇），正文不预告。

- [ ] **Step 1: 取回旧稿并核对场景事实**

Run:
```bash
git show '68ac231^:topics/IsaacLab基础探究/6-组织场景与配置传感器.md' > /tmp/old_ch6.md
```
Read: `scene_cfg.py`、`env_cfg.py`。核对射线 187（17×11）、接触历史 3、地形 num_rows 9/num_cols 21、env_spacing 2.5 与实际原点关系、dt 0.005/decimation 4/episode 20→1000 步、gpu_max_rigid_patch_count 327680。记录任何不一致（按源码写）。

- [ ] **Step 2: 按设计 §7 第 6 章大纲写第 6 章**

核心问题领起：多台 G1 站在哪里，怎样取得地面与接触信息，仿真按什么节奏推进。内容：InteractiveSceneCfg 与 {ENV_REGEX_NS} → 地形生成器与环境原点（env_spacing 为何不决定实际间距）→ 机器人放入各环境 → RayCasterCfg 高度扫描（起点/方向/网格/坐标系）→ ContactSensorCfg（历史/作用刚体）→ 灯光 → 仿真节奏（dt/decimation/回合换算、传感器周期、显示节奏）→ PhysxCfg 缓冲容量 → 默认材质。讲课口吻、问题推动；数值推导（射线数、步数换算）写清过程。

- [ ] **Step 3: 作者核对＋通读审读（原则上不运行）**

核对：每个场景数值溯源到 scene_cfg.py/env_cfg.py；射线数与步数换算推导正确；坐标系/单位标注；外部链接官方；无跨专题/工程 docs/框架源码跳转（工程文件用代码链接引用）；无加载链追踪、无奖励/观测细节展开、无"后面再讲"。按规范清单从头通读。若 Step 2 未加运行，本步无运行命令；如加了一处小实验，运行并核对输出。

- [ ] **Step 4: 更新 README 链接**

把第 6 章从资产与场景篇"待写"移入表格，链接 `6-组织场景与仿真节奏.md`，问题/验收按本章内容写。重跑 Task 1 Step 5 的链接检查脚本。Expected: 链接含 ch1–ch6+A1+A2，全部非空；资产与场景篇两章齐。

- [ ] **Step 5: 提交**

```bash
git add topics/IsaacLab基础探究/6-组织场景与仿真节奏.md topics/IsaacLab基础探究/README.md
git commit -m "写第 6 章：组织场景与仿真节奏

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Self-Review

**1. Spec coverage:** 设计 §7 第 5 章（USD 来源/目录、ArticulationCfg spawn/init_state/执行器/PD/限制、模型自带值vs默认vs覆盖、固定/浮动基座、inspect_usd+inspect_robot 运行、不能证明站立）→ Task 1；§7 第 6 章（InteractiveSceneCfg/{ENV_REGEX_NS}、地形与环境原点、RayCaster、ContactSensor、灯光、dt/decimation/回合换算、PhysxCfg 缓冲、默认材质、原则上不跑）→ Task 2；§8.4 每章更新 README 链接 → Task 1/2 Step 5/4；§8.3 每篇交用户审阅 → 批次结束由控制器交付（不自行进入第 7 章）。§4 验证从简 → Task 1 两次运行、Task 2 原则上不跑。无遗漏。

**2. Step scan:** 每步一个可核对动作（核对事实/写作/运行/审读/更新导航/提交）。运行步骤给命令与预期输出；写作步骤给大纲来源（设计 §7）与取舍决策，不代写正文。

**3. Type consistency:** 文件名全程一致（`5-接入与配置G1资产.md`、`6-组织场景与仿真节奏.md`）；README 链接检查脚本两任务复用同一形式；关键事实锚点与各 Task 引用一致。

**4. Review Focus:** 五类失效分别钉在 Task 1 资产溯源（1）、链接检查（2）、运行边界（3）、Task 2 场景数值溯源（4）、Task 1/2 通读（5）。

**5. Proportion:** 本计划钉死决策、事实来源、关键锚点与核对方法；章节正文大纲引用设计 §7 而不复述；代码块仅含核对脚本与运行命令，无章节正文转录。