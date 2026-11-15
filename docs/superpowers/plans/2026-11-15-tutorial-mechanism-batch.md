# 教程环境机制篇批次 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 写完环境机制篇第 7 章（Manager-based 环境怎样运转），更新 README 链接；本章是任务篇（8–13）要回到的调用时序总图。

**Architecture:** 纯文档批次，不改任何工程代码。单章任务：以本地 v3.0.0 源码 `ManagerBasedRLEnv`/`ManagerBasedEnv` 为对象，结合本工程配置，讲清从任务 ID 到环境对象、构造阶段管理器创建顺序、`step()` 内部执行顺序、回合重置与事件时机、课程调用时机。**执行顺序必须逐行核对源码**（设计 §7 硬性要求）。不需要运行。"测试"是作者核对（源码一致性、命令语法、链接有效性）＋按规范清单通读审读。

**Tech Stack:** Markdown 教程；事实核对依据本地 `IsaacLab/` v3.0.0（e3f7d9ff）源码；Conda `isaaclab-3.0`（如需运行检查，但本章原则上不跑）。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称"设计"，§7 第 7 章）。实施者同时读设计与本计划；章节大纲以设计 §7 为准，本计划钉死源码锚点、设计未定的决策与核对方法。

## Global Constraints

每条任务都隐含包含本节全部约束。

- 不修改 `projects/g1_locomotion/` 的任何文件；教程只引用和摘录代码。发现注释与实际行为不符或疑似问题，记录交用户决定（设计 §2）。
- 不改动附录 A1、A2；不新增其他任务，不讨论改进算法（设计 §2）。
- 事实来源：本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码；正文外部链接只用官方公开文档和宇树官方模型库（设计 §3）。数值/顺序以源码为准，发现与设计不一致按源码写并告知用户（设计 §9）。
- 命令从工作区根目录执行，使用 `conda activate isaaclab-3.0`（非交互 shell 先 `source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh`）（设计 §3）。
- 章节独立：正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用（设计 §3）。**本章讲框架内部机制是设计明确授权的例外**（设计 §7 第 7 章讲解对象就是框架源码），但仍不链接本地框架源码路径——用官方公开文档/仓库链接或代码摘录。
- 验证从简（设计 §4）：本章不需要运行；用代码摘录、调用时序图讲清；作者核对照常做但不写进正文。
- 写作遵守 `topics/专题编写规范.md`（验证从简、术语首现解释、技术对照表保留、事实与解释分开等）。
- 反目标（设计 §2）：不逐行复述代码注释；不每节机械附运行验证；不用后续章节的实现解释当前机制，不用"后面再讲"代替当前需要的解释；不把推测写成事实。
- 环境已装好：绝不执行安装命令，不重复安装、不重新解析依赖（CLAUDE.md）。
- 本章是任务篇总图：讲"谁执行、处理什么数据、何时生效"的调用时序，**不展开各管理器内部项的细节**（各奖励项/观测项/命令项的具体规则是任务篇 8–13 的内容），不预告后续章节。
- 提交只触及 `topics/IsaacLab基础探究/` 下章节文件与 README；提交信息中文短句，结尾加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。在当前分支 `codex/manager-course-06-14` 提交，不 push。

## Review Focus

设计隐含、本章最容易漏掉的五类失效，按最可能咬到读者的顺序排列；每条都在 Task 1 的核对步骤里钉住。

1. **调用顺序与源码不符**：`step()`/构造/`_reset_idx` 顺序凭印象或设计字面而未逐行核对（设计 §7 明确"执行顺序必须逐行核对源码"）。→ Step 1/3 逐方法核对源码行。
2. **课程调用时机错**：把课程说成 `step()` 主循环调用；实为 `_reset_idx` 内 `curriculum_manager.compute(env_ids)`（manager_based_rl_env.py:386）。→ 锚点＋核对。
3. **事件四种时机混淆**：prestartup（sim play 前，USD 随机化）/startup（所有管理器创建后一次性）/reset（_reset_idx 内按环境）/interval（step 内每步）的创建与应用位置。→ 锚点＋核对。
4. **提前展开管理器内部项细节**：本章应讲调用时序总图，不展开各奖励项/观测项/命令项规则（任务篇内容），不预告。→ Step 4 通读。
5. **decimation 物理循环表述错**：`_physics_handles_decimation`（PhysX 默认 False → 循环 decimation 次、每次 1 子步；后端可 True → 一次调用覆盖全部子步）。→ 锚点＋核对。

## File Structure

| 文件 | 职责 | 任务 |
| --- | --- | --- |
| `topics/IsaacLab基础探究/7-Manager-based环境怎样运转.md` | 第 7 章：任务 ID→环境对象、构造顺序、step 时序、重置与事件、课程时机 | Task 1 创建（当前不存在） |
| `topics/IsaacLab基础探究/README.md` | 组导航：第 7 章"待写"标题升级为带链接表格行 | Task 1 补一条 |

**文件名决策（我的调用）：** `7-Manager-based环境怎样运转.md`（设计 §7 标题"Manager-based 环境怎样运转"）。README 链接文字用设计标题措辞，链接目标为该文件名。不动其他章节、A1/A2、projects/、IsaacLab/。

## 源码锚点（我已初步核对；实施者必须逐行再核对一遍，以源码为准）

主对象：`IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`（`ManagerBasedRLEnv`）与 `manager_based_env.py`（`ManagerBasedEnv`）。

**A. 从任务 ID 到环境对象**（注册→解析配置入口→命令行覆盖→构造）：注册见本工程 `tasks/velocity/config/g1/__init__.py`（gym.register，第 4 章已讲使用关系）；解析与覆盖在官方 CLI/entrypoints（`isaaclab_rl.entrypoints`、`isaaclab_tasks.utils` 的 config 解析与 `apply_env_overrides`/Hydra 路径覆盖）。本章讲"谁解析、谁覆盖、何时构造"的链路，不重复第 4 章的注册细节。

**B. 构造阶段**（`ManagerBasedEnv.__init__` :78 → `_init_sim` :132）：
- `__init__`：validate(cfg)→存 cfg→seed→创建 `SimulationContext`（:109-120）→`_init_sim()`。
- `_init_sim`：创建场景 `InteractiveScene(cfg.scene)`（:175）→创建 `EventManager`（:182，在 sim play 前，为 USD 随机化）→应用 `prestartup` 事件（:185-186）→`sim.reset()` 激活物理句柄＋`scene.update`（:197-202）→`set_decimation`/`_physics_handles_decimation`（:205-206）→`load_managers()`（:209）→visualizers/UI。

**C. 管理器创建顺序**（`ManagerBasedRLEnv.load_managers` :108 ＋ 父类 `ManagerBasedEnv.load_managers` :340）：
command（:112）→ 父类：recorder（:360）、action（:363）、observation（:366）→ termination（:120）→ reward（:123）→ curriculum（:126）→ `_configure_gym_env_spaces`（:130）→ **startup 事件**（:133-134，RL env 在所有管理器创建后一次性应用）。顺序敏感：observation 需 command/action，reward 需 termination（源码注释 :109-110）。

**D. `step()` 执行顺序**（`ManagerBasedRLEnv.step` :174-281）：
1. `action_manager.process_action`（:205）
2. decimation 物理循环（:213-224）：每子步 `apply_action`→`scene.write_data_to_sim`→`sim.step(render=False)`→（按 render_interval 渲染）→`scene.update(dt)`；`steps_per_call` 由 `_physics_handles_decimation` 决定（:214）
3. 计数器 `episode_length_buf`/`common_step_counter` += 1（:228-229）
4. `termination_manager.compute()`→reset_buf/terminated/time_outs（:231-233）
5. `reward_manager.compute(dt=step_dt)`（:234）
6. 重置终止环境：`_reset_idx(reset_env_ids)`（:242-255，含 compute_final_obs 终态观测）
7. `command_manager.compute(dt=step_dt)`（:271）
8. `event_manager.apply(mode="interval", dt=step_dt)`（:272-273，若有 interval 项）
9. `observation_manager.compute(update_history=True)`（:279，**重置后**算观测，保证重置环境拿到正确观测）
10. return obs/reward/terminated/time_outs/extras（:281）

**E. `_reset_idx` 顺序**（`ManagerBasedRLEnv._reset_idx` :379-423）：
`curriculum_manager.compute(env_ids)`（:386，**课程在此调用**）→`scene.reset(env_ids)`（:388）→`event_manager.apply(mode="reset", env_ids, global_env_step_count)`（:390-392）→按序重置各管理器 observation→action→reward→curriculum→command→event→termination→recorder（:399-421，顺序敏感）→`episode_length_buf[env_ids]=0`（:423）。

**F. 事件四种时机**：prestartup（_init_sim :185，sim play 前）/startup（load_managers :133，所有管理器后一次性）/reset（_reset_idx :390，按环境）/interval（step :272，每步）。startup 只执行一次。

## 保留与取舍（我的调用）

- 本章是"总图"：用一张调用时序图（设计 §9 建议 Mermaid）+ 分步讲解，每步说明谁执行、处理什么数据、何时生效。任务篇各章回到这张图定位（但正文不写"后面再讲"，本章自身讲清当前机制）。
- 讲框架内部机制是设计授权；用代码摘录展示关键方法骨架（step/_reset_idx/load_managers），不逐行复述注释。
- 不展开各管理器内部项规则（奖励项公式、观测项处理、命令采样等是任务篇内容）；本章只讲管理器作为整体何时被调用、输入输出是什么。
- 不重复第 4 章注册细节，只讲注册之后"解析配置入口→命令行覆盖→构造"的链路。
- 数值/顺序若与设计字面不一致，按源码写并记录（交付时告知用户）。

---

### Task 1: 第 7 章 Manager-based 环境怎样运转（设计 §7 第 7 章）

**Files:**
- Create: `topics/IsaacLab基础探究/7-Manager-based环境怎样运转.md`
- Modify: `topics/IsaacLab基础探究/README.md`（补第 7 章链接行）

**Interfaces:**
- Consumes: 设计 §7 第 7 章大纲；上述源码锚点 A–F；本工程配置（env_cfg/scene_cfg 等，第 4–6 章已讲）；更新后的编写规范。
- Produces: 完整的第 7 章（任务篇的调用时序总图）；README 环境机制篇新增第 7 章表格行（链接 `7-Manager-based环境怎样运转.md`）。

- [ ] **Step 1: 逐行核对源码锚点**

Read: `manager_based_rl_env.py`（__init__/load_managers/step/_reset_idx）、`manager_based_env.py`（__init__/_init_sim/load_managers）、本工程注册与 env_cfg。逐一核对锚点 A–F 的行号与顺序（行号可能随版本微移，以方法内实际语句顺序为准）。重点确认：课程在 _reset_idx 调用（非 step 主循环）；startup 在 RL env 所有管理器后一次性；step 中观测在重置后计算；_physics_handles_decimation 对 PhysX 的取值。记录任何与设计字面不一致处（按源码写）。把核对到的方法:行记入笔记（供提交信息，不写进正文）。

- [ ] **Step 2: 按设计 §7 第 7 章大纲写第 7 章**

核心问题领起：一个 Manager-based 环境从任务 ID 到每一步运转，内部按什么顺序发生什么。内容：从任务 ID 到环境对象（注册→解析配置入口→命令行覆盖→构造）→ 构造阶段场景与各管理器创建顺序 → step() 内部执行顺序（动作处理→decimation 物理步→终止→奖励→重置→命令更新→事件 interval→观测）→ 回合重置时机与 reset 事件 → startup 事件只执行一次 → 课程调用时机。用一张调用时序图（Mermaid）作总图，分步讲"谁执行、处理什么数据、何时生效"。代码摘录展示关键方法骨架。讲课口吻、问题推动。

- [ ] **Step 3: 作者核对（源码一致性，本章核心）**

核对：每个调用顺序陈述定位到源码方法:行（step/构造/_reset_idx/load_managers）；课程时机、事件四时机、观测在重置后、decimation 循环表述均与源码一致；无把推测写成事实；外部链接官方（不链接本地框架源码路径）；命令语法（若引用 CLI）正确。本章不运行仿真；核对靠源码比对。

- [ ] **Step 4: 通读审读＋范围检查**

按规范清单从头通读（概念先解释再使用、术语首现解释、事实与解释分开、上下文衔接）。范围检查：是否只讲调用时序总图，未展开各管理器内部项规则（奖励项/观测项/命令项细节）、未预告后续章节、未重复第 4 章注册细节。 fix 发现的问题。

- [ ] **Step 5: 更新 README 链接**

把第 7 章从环境机制篇"待写"移入表格，链接 `7-Manager-based环境怎样运转.md`，问题/验收按本章内容写。重跑链接检查脚本（系统 python3）：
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
Expected: 链接含 ch1–ch7+A1+A2，全部非空。

- [ ] **Step 6: 提交**

```bash
git add topics/IsaacLab基础探究/7-Manager-based环境怎样运转.md topics/IsaacLab基础探究/README.md
git commit -m "写第 7 章：Manager-based 环境怎样运转

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Self-Review

**1. Spec coverage:** 设计 §7 第 7 章（任务 ID→环境对象、构造顺序、step 时序、重置与 reset 事件、startup 一次性、课程时机、逐行核对源码、任务篇总图、不运行）→ Task 1 Step 1–4；§8.4 更新 README → Step 5；§9 Mermaid 建议 → Step 2。§4 验证从简 → 不运行、源码核对。无遗漏。

**2. Step scan:** 每步一个可核对动作（核对源码/写作/作者核对/通读/更新导航/提交）。源码锚点给方法:行供逐行核对；写作给大纲来源（设计 §7）与取舍，不代写正文。

**3. Type consistency:** 文件名 `7-Manager-based环境怎样运转.md` 全程一致；链接检查脚本复用前篇形式；锚点 A–F 与 Step 引用一致。

**4. Review Focus:** 五类失效钉在 Step 1/3 源码核对（1/2/3/5）、Step 4 范围通读（4）。

**5. Proportion:** 单章计划；源码锚点是实施者逐行核对所需的地图（非章节正文转录）；章节大纲引用设计 §7；代码块仅链接检查脚本。