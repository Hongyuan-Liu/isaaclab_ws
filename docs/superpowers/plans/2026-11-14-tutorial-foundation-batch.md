# 教程基础篇批次 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 落地设计文档第 6 节的规范/导航配套修改，写完基础篇第 2—4 章并按新规范复核第 1 章，凑齐基础篇后交用户审阅。

**Architecture:** 纯文档批次，不改任何工程代码。先改 `topics/专题编写规范.md`（加入验证原则、删过时状态），再把组 README 重写为 17 章目录，然后逐章重写第 2—4 章（旧稿从 git 历史 `68ac231^` 取回，保留技术事实、按设计第 7 节重组），最后复核第 1 章并做整批一致性检查。每章的"测试"是作者核对（源码一致性、命令语法、链接有效性）＋设计规定的运行＋按规范清单通读审读。

**Tech Stack:** Markdown 教程；事实核对依据本地 `IsaacLab/` v3.0.0（e3f7d9ff）源码与 `isaaclab` CLI；检查命令在 Conda `isaaclab-3.0` 中运行；旧稿经 `git show` 取回。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称"设计"）。实施者必须同时读设计与本计划；章节内容大纲以设计第 7 节为准，本计划只钉死设计未定的决策、事实来源与核对方法。

## Global Constraints

每条任务都隐含包含本节全部约束。

- 不修改 `projects/g1_locomotion/` 的任何文件；教程只引用和摘录代码。发现注释与实际行为不符或疑似问题，记录下来交用户决定（设计 §2）。
- 不改动附录 A1、A2；不新增站立等其他任务，不讨论改进算法（设计 §2）。
- 事实来源：本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码；正文外部链接只用官方公开文档和宇树官方模型库（设计 §3）。
- 命令从工作区根目录执行，使用 `conda activate isaaclab-3.0`；GPU 默认物理卡 7（进程内 `cuda:0`）；跑 GPU 任务前先 `nvidia-smi` 看负载并记录实际设备（设计 §3、CLAUDE.md）。
- 章节独立：正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用（设计 §3）。
- 验证从简（设计 §4）：只有操作本身就是运行时的章节才给命令、应看输出和结果解读；讲配置和机制用代码摘录、数值推导和形状计算；一章最多一两处小实验；作者核对（源码一致性、命令语法、链接有效性）照常做，但不写进正文。
- 写作遵守修改后的 `topics/专题编写规范.md`（设计 §3；Task 1 先落地，之后各章以修改后的规范为准）。
- 数值以源码为准，发现与设计不一致时按源码写，并告知用户（设计 §9）。
- 环境已装好：实施者只运行检查/演示命令，**绝不执行教程正文里描述的安装命令**，不重复安装、不重新解析依赖（CLAUDE.md 硬约束）。
- 反目标（设计 §2）：不逐行复述代码注释或只翻译配置字段；不每节机械附"运行验证"；不用后续章节的实现解释当前机制，不用"后面再讲"代替当前需要的解释；不把推测写成事实。
- 提交只触及 `topics/` 与本计划/设计文档；训练日志、权重、视频等不入 Git。提交信息用中文短句，结尾加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。在当前分支 `codex/manager-course-06-14` 上提交，不 push。

## Review Focus

设计隐含、但单章写作最容易漏掉的五类失效，按最可能咬到读者的顺序排列；每条都在所属任务的核对步骤里钉住。

1. **失效链接与导航不一致**：README 链接指向不存在或 0 字节文件；正文出现跨专题/工程 docs/框架源码跳转。→ Task 2/3/4/5/6 的链接检查步骤（链接目标必须存在且非空）。
2. **命令与选项在 v3.0.0 上跑不通**：选项名凭旧稿记忆（如 `zero_agent` 用 `--max_steps` 而非 `--max_iterations`）、`--keyword` 与 `--all` 互斥未交代。→ Task 4 先对 CLI 源码核对选项，再实际运行。
3. **数值与源码不符**：版本表、`list_envs` 列数（设计写"四列"，源码实为五列）、观测/动作维度照抄旧稿或设计。→ Task 3/4 每个钉死的数值逐项溯源到源码或 install profile。
4. **把框架内部行为写成未经核对的事实**：CLI 覆盖机制、任务注册链凭印象描述。→ Task 4/5 作者核对时定位到源码文件:行（记录在提交信息，不写进正文）。
5. **提前展开后续章节内容**：基础篇泄露管理器内部、PPO、课程采样范围等。→ Task 6 通读复核（第 1 章曾因此返工，重点查）。

## File Structure

| 文件 | 职责 | 任务 |
| --- | --- | --- |
| `topics/专题编写规范.md` | 写作规范：加入验证原则、放宽硬性检查、删过时状态与 work_records 引用 | Task 1 修改 |
| `topics/IsaacLab基础探究/README.md` | 组导航：17 章目录，按篇分组；已实现章节带链接，未实现只列标题 | Task 2 重写，Task 3/4/5 各补一条链接 |
| `topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md` | 第 2 章：组件依赖、安装顺序、激活钩子、压缩检查 | Task 3 重写（当前 0 字节） |
| `topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md` | 第 3 章：isaaclab CLI、list_envs、zero_agent、Manager/Direct 对照 | Task 4 重写（当前 0 字节） |
| `topics/IsaacLab基础探究/4-创建ManagerBased工程.md` | 第 4 章：方案 B，以 g1_locomotion 骨架为主线，生成器一小节 | Task 5 重写（当前 0 字节） |
| `topics/IsaacLab基础探究/1-认识IsaacLab3.0.md` | 第 1 章：按修改后规范复核 | Task 6 复核 |

不创建新文件（章节占位文件已存在且文件名已提交，**不改文件名**；README 链接文字用设计第 7 节的标题措辞，如"创建 Manager-based 工程"，链接目标仍是 `4-创建ManagerBased工程.md`）。不动 `projects/`、`IsaacLab/`、A1、A2。

## 已知设计与事实出入（实施时按源码写，并在交付时告知用户）

- **list_envs 列数**：设计 §7 第 3 章写"四列"，源码 `IsaacLab/source/isaaclab/isaaclab/cli/commands/list_envs.py:62` 实为五列 `["S. No.", "Task Name", "Entry Point", "Config", "RL Libraries"]`。按五列写。
- **第 2 章安装命令**：旧稿写 `bash isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'`，本机安装记录 `~/.isaaclab/install_profile.yaml` 的 `source_setup_command` 为 `./isaaclab.sh -i 'rl[rsl-rl]'`。以 profile 为准；若 Viser 依赖另有安装步骤，核对后如实写，不臆造。

---

### Task 1: 编写规范配套修改（设计 §6.1）

**Files:**
- Modify: `topics/专题编写规范.md`
- 提交时一并纳入本计划文件 `docs/superpowers/plans/2026-11-14-tutorial-foundation-batch.md`

**Interfaces:**
- Consumes: 设计 §4（验证原则原文）、§6.1（修改清单）；现有规范全文。
- Produces: 修改后的规范——Task 2—6 全部以它为准；其中"验证从简"原则是各章是否给运行命令的判据。

- [ ] **Step 1: 在第五节"运行与验证"开头加入验证原则**

把设计 §4 的四条原则改写为规范的祈使口吻，作为第五节领起内容（保留"作者核对照常做但不写进正文"）：

```text
验证的优先级不高，按需要把握度：
- 章节本身的操作就是运行时（如零动作、资产检查、短训练、策略演示、评估），才给出命令、应看的输出和结果解读。
- 讲配置和机制时，用代码摘录、数值推导和形状计算讲清楚即可，不附加实验。
- 只有当某个容易误解的点能用一次简单运行澄清时，才加一个小实验，一章最多一两处。
- 作者核对（源码一致性、命令语法、链接有效性）照常做，但不写进正文。
```

- [ ] **Step 2: 放宽硬性检查要求为"按需"**

- 第二节"缩放、随机过程与推扰"表格：列标题 `实用检查` → `实用检查（按需）`，并在表格前补一句"这些检查按需选用，只在一次简单运行能澄清易误解点时使用，不要求逐项执行。"
- 第五节首条"每组运行命令前先说明目的……"：保留"给出的命令要说明目的与应看输出"，但把是否给命令交由 Step 1 的验证原则决定（措辞改为"凡给出运行命令，先说明目的……"）。
- 第六节"先验证模型、状态与驱动，再学习场景、任务、训练和评估。"：保留教学顺序，把"先验证"的强制语气改为按需（如"按验证原则安排模型、状态与驱动的检查，再进入场景、任务、训练和评估"）。
- 第一节第 8 条"运行有目的，结果有解释"保留（它约束的是已给出的运行），不改。

- [ ] **Step 3: 删除第三节过时状态描述，改为指向专题目录**

第三节中 `当前保留01—06，已删除07—14，后续内容须按新规划编写，不自动恢复旧教程。` 替换为：

```text
当前篇目与进度见[专题目录](IsaacLab基础探究/README.md)；按设计规划推进，不自动恢复旧教程。
```

- [ ] **Step 4: 保留工程入门条款并注明负责章节**

第一节 `工程创建入门只需讲清安装、注册和运行的关系及配置修改位置，不展开插件加载、递归导入、环境构造调用或wrapper/runner内部链路，也不将这些内部机制列为入门验收要求。` 句末追加：

```text
这些内部机制分别由第 7 章（环境怎样运转）和第 15 章（训练链路）专门讲解。
```

- [ ] **Step 5: 删除 work_records/ 引用**

逐处替换（该目录已不存在；作者核对记录必要时写进提交信息）：
- 第一节"维护用的验证工具归入工作记录。" → 删除该句。
- 第三节"计划、验收工具和实施记录放在`work_records/`，教程呈现当前实现与验证结论。" → "教程呈现当前实现与验证结论；作者核对记录必要时写在提交信息中，不单独归档。"
- 第四节"提交哈希、文件校验和审计过程保留在模型记录或工作记录" → "提交哈希、文件校验和审计过程保留在模型记录或提交信息"。
- 第五节"详细验收信息归工作记录，不用测试日志替代运行结果讲解。" → "详细验收信息不写进正文，必要时记入提交信息，不用测试日志替代运行结果讲解。"

- [ ] **Step 6: 核对修改结果**

Run:
```bash
grep -n 'work_records\|工作记录\|01—06\|07—14' topics/专题编写规范.md
```
Expected: 无输出（过时状态与 work_records 引用已清）。再通读第五、六节，确认验证原则与保留条款不互相矛盾；确认工程入门条款仍在且带第 7/15 章注记。

- [ ] **Step 7: 提交**

```bash
git add topics/专题编写规范.md docs/superpowers/plans/2026-11-14-tutorial-foundation-batch.md
git commit -m "规范加入验证原则并清理过时状态

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: 组 README 重写为 17 章目录（设计 §6.2）

**Files:**
- Modify: `topics/IsaacLab基础探究/README.md`

**Interfaces:**
- Consumes: 设计 §7（17 章标题与核心问题）、§5.2/§8（篇划分）；Task 1 修改后的规范。
- Produces: 17 章导航结构。Task 3/4/5 每完成一章，把对应"待写"标题升级为带链接的表格行。

**本计划的结构决策（我的调用，实施者照此写）：** 按篇分组（基础篇 1—4、资产与场景篇 5—6、环境机制篇 7、任务篇 8—13、训练与评估篇 14—17）。已实现章节用三列表格 `章 | 你要解决的问题 | 用什么判断理解了`（带链接）；未实现章节**只列标题、不加链接**（设计 §6.2 原文），不臆造验收标准。每完成一章，从"待写"列表移入该篇表格。保留现有开头导读段与 A1/A2 附录链接。

- [ ] **Step 1: 重写 README**

- 开头导读段保留现有内容（"这套教程使用工作区中的 Isaac Lab v3.0.0……"）。
- 基础篇：第 1 章保留现有表格行（链接 `1-认识IsaacLab3.0.md`，问题与验收沿用现 README）；第 2—4 章列为待写标题。
- 其余四篇：各章只列标题（措辞照设计 §7），标"待写"。
- 附录：A1、A2 链接保留。
- 17 章标题逐一照设计 §7：1 认识 Isaac Lab 3.0 / 2 搭建与检查 Isaac Lab 环境 / 3 使用官方命令并认识任务工作流 / 4 创建 Manager-based 工程 / 5 接入与配置 G1 资产 / 6 组织场景与仿真节奏 / 7 Manager-based 环境怎样运转 / 8 命令：速度目标怎样产生 / 9 动作：从网络输出到关节目标 / 10 观测：策略和价值网络看到什么 / 11 奖励：怎样评价一步 / 12 终止与事件 / 13 课程：难度怎样随表现变化 / 14 PPO 与 RSL-RL 配置 / 15 训练链路：从命令到 learn / 16 策略演示与导出 / 17 评估：G1 是否学会了速度跟踪。

- [ ] **Step 2: 核对链接与目录**

Run（系统 python3 即可，不启动仿真）:
```bash
python3 - <<'PY'
import re, pathlib
root = pathlib.Path('topics/IsaacLab基础探究')
text = (root/'README.md').read_text()
links = re.findall(r'\]\(([^)]+\.md)\)', text)
for l in links:
    p = root / l
    assert p.exists() and p.stat().st_size > 0, f'broken/empty: {l}'
print('links OK:', links)
PY
```
Expected: `links OK` 只含 `1-认识IsaacLab3.0.md`、`A1-选择查看器与录制方式.md`、`A2-对照运行Direct与ManagerBased.md`（此时第 2—4 章尚未写，不得链接）。再人工核对 17 章标题与篇划分与设计 §7 一致。

- [ ] **Step 3: 提交**

```bash
git add topics/IsaacLab基础探究/README.md
git commit -m "README 重写为 17 章目录

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: 第 2 章 搭建与检查 Isaac Lab 环境（设计 §7 第 2 章）

**Files:**
- Modify: `topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md`（当前 0 字节）
- Modify: `topics/IsaacLab基础探究/README.md`（补第 2 章链接行）

**Interfaces:**
- Consumes: Task 1 修改后的规范；设计 §7 第 2 章大纲；旧稿技术事实；`~/.isaaclab/install_profile.yaml`；Conda 激活钩子。
- Produces: 完整的第 2 章；README 基础篇表格新增第 2 章行。

**事实来源（实施者先读再写）：**
- 旧稿：`git show '68ac231^:topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md'`（版本表、机器配置、安装顺序、pip check 冲突解释、官方链接都在其中）。
- 本机安装记录：`~/.isaaclab/install_profile.yaml`（版本、可编辑包路径、`source_setup_command`、`compatibility_command`、`intentional_overrides`）。
- 激活钩子：`/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/etc/conda/activate.d/zz_isaaclab3_runtime.sh`（设置 `LD_LIBRARY_PATH` 指向 `.runtime/ubuntu22/...` 与 `.runtime/nvidia-595.99.02/lib`、`VK_ICD_FILENAMES`/`VK_DRIVER_FILES`/`__EGL_VENDOR_LIBRARY_FILENAMES`、`ISAACLAB_PATH`；由 `_ISAACLAB3_RUNTIME_ACTIVE` 守卫）。

**保留与取舍（我的调用）：**
- 保留：组件与版本表、首次安装顺序、子模块固定版本、可编辑安装含义、fsspec/urllib3 有意覆盖、官方参考链接。
- 新增（设计要求、旧稿没有）：激活钩子与 `.runtime/` 图形库（解释为何直接调用环境里的 Python 会缺图形库）；`--no-deps` 的含义（结合本工程 `python -m pip install --no-deps -e projects/g1_locomotion`）。
- 压缩：检查部分压成一节，只覆盖设计指定的三项——确认解释器、包安装位置、`isaaclab list_envs` 能找到任务。去掉旧稿的分层检查写法与独立的 CUDA 张量读回小节（设计未要求；GPU 信息在组件表与机器配置中交代）。
- 安装命令以 install profile 为准（见"已知出入"）；正文描述安装供读者复现，实施者不得执行。

- [ ] **Step 1: 取回旧稿并核对版本表**

Run:
```bash
git show '68ac231^:topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md' > /tmp/old_ch2.md
cat ~/.isaaclab/install_profile.yaml
```
逐项核对旧稿版本表与 profile：Python 3.12、isaacsim 6.2.0.0、isaaclab 28.0.0、isaaclab-physx 8.0.0、isaaclab-rl 1.5.1、torch 2.11.0+cu130、torchvision 0.26.0+cu130、rsl-rl-lib 5.5.1。记录任何不一致（按 profile 写）。

- [ ] **Step 2: 按设计 §7 第 2 章大纲写第 2 章**

核心问题领起：一个 Python 进程要找到仿真运行时、框架、学习库和 G1 任务包，各组件怎样依赖、按什么顺序安装。内容覆盖：组件与版本表 → 首次安装顺序 → 子模块固定版本 → 可编辑安装与 `--no-deps` → 激活钩子与 `.runtime/` → fsspec/urllib3 有意覆盖 → 压缩检查一节。讲课口吻、问题推动；外部链接只用官方安装说明与官方源码标签页。`.runtime/` 与钩子路径作为本机样例出现，不链接框架源码。

- [ ] **Step 3: 运行检查命令核对正文（不执行安装命令）**

Run:
```bash
conda activate isaaclab-3.0
python -c "import sys; print(sys.executable); print(sys.version)"
python -m pip show isaacsim isaaclab isaaclab-physx isaaclab-rl torch rsl-rl-lib g1_locomotion
isaaclab list_envs --keyword G1Locomotion
```
Expected: 解释器在 `envs/isaaclab-3.0/bin/python`、Python 3.12.x；各包 Version 与版本表一致，Isaac Lab 包 `Editable project location` 指向 `IsaacLab/source/*`、g1_locomotion 指向 `projects/g1_locomotion`；列表出现 `G1Locomotion-Velocity-Flat-G1`。正文给出的检查命令与这些实际输出一致。

- [ ] **Step 4: 作者核对＋通读审读**

核对：每个版本号溯源到 profile；命令选项与 v3.0.0 一致；外部链接均为官方且可访问；正文无跨专题/工程 docs/框架源码跳转；无提前展开管理器/PPO 内部。按规范最后一节清单从头通读（概念先解释再使用、术语区分、命令的生成/运行/退出行为符合说明、上下文衔接、长句与重复）。

- [ ] **Step 5: 更新 README 链接**

把第 2 章从"待写"移入基础篇表格，链接 `2-搭建与检查IsaacLab环境.md`，问题与验收按本章内容写（验收对应设计的检查一节）。重跑 Task 2 Step 2 的链接检查脚本，Expected: 链接集合新增第 2 章且非空。

- [ ] **Step 6: 提交**

```bash
git add topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md topics/IsaacLab基础探究/README.md
git commit -m "重写第 2 章：搭建与检查 Isaac Lab 环境

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: 第 3 章 使用官方命令并认识任务工作流（设计 §7 第 3 章）

**Files:**
- Modify: `topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md`（当前 0 字节）
- Modify: `topics/IsaacLab基础探究/README.md`（补第 3 章链接行）

**Interfaces:**
- Consumes: Task 1 规范；设计 §7 第 3 章大纲；旧稿；本地 CLI 源码；G1 注册；官方 Cartpole 两种实现。
- Produces: 完整的第 3 章（含一次 G1 零动作运行）；README 新增第 3 章行。

**事实来源（先核对再写）：**
- 旧稿：`git show '68ac231^:topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md'`。
- CLI 入口与分发：`IsaacLab/source/isaaclab/isaaclab/cli/__init__.py`（`cli()` 约 :183；子命令映射 :192-193；train/play 委托 :60-76；zero_agent/random_agent 委托 :103-114；`--new` 约 :353）。四个运行命令都委托 `isaaclab_rl.entrypoints` 的 `run_train_cli`/`run_play_cli`/`run_zero_agent_cli`/`run_random_agent_cli`。
- list_envs：`IsaacLab/source/isaaclab/isaaclab/cli/commands/list_envs.py`（五列 :62；`--keyword`/`--all` 互斥 :30-32；工程范围过滤 :52；关键字为大小写敏感子串匹配 :58）。
- zero_agent 选项（`--max_steps` 等）：在 `isaaclab_rl.entrypoints.run_zero_agent_cli` 中核对（旧稿第 4 章曾用 `--max_steps`，以源码确认）。
- G1 注册：`projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/__init__.py`（TASK_ID、entry_point、两个字符串入口）。
- Manager/Direct 对照：官方 `isaaclab_tasks` 中 Cartpole 的 manager-based 与 direct 配置/环境类（旧稿已摘录 `JointEffortActionCfg` scale=100 与 `DirectRLEnv` 方法表，核对后沿用）。

**保留与取舍（我的调用）：**
- 主线从旧稿的 Cartpole 改为 G1：零动作运行、空间形状都用 G1；Cartpole 只用于 Manager-based 与 Direct 对照。
- list_envs 按源码写**五列**（见"已知出入"），并告知用户设计写了四列。
- 保留：CLI 用法与帮助、list_envs 语义（工程范围过滤、--keyword/--all 互斥）、命令表（list_envs/zero_agent/random_agent/train/play/--new）、--rl_library 与 default_agent、CLI 覆盖配置机制、Manager/Direct 对照。
- 空间形状 (4, 480)、(4, 495)、(4, 29) 只读不展开（设计要求；逐项推导留给第 10 章，但正文不预告、不跳转）。
- zero_agent 的零动作在 G1 中的物理含义：位置动作目标为默认关节角，不是零力矩；机器人可能倒下，检查的是管线而非平衡。
- 生成器只在命令表里列 `--new` 的功能，不展开（第 4 章独立讲，正文不写"后面再讲"）。

- [ ] **Step 1: 取回旧稿并核对 CLI 事实**

Run:
```bash
git show '68ac231^:topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md' > /tmp/old_ch3.md
```
Read: 上述 CLI 源码文件。核对：list_envs 五列；--keyword/--all 互斥；zero_agent 的步数选项名；train/play/zero_agent/random_agent 各委托哪个 entrypoint。把核对到的文件:行记入笔记（供提交信息用，不写进正文）。

- [ ] **Step 2: 按设计 §7 第 3 章大纲写第 3 章**

核心问题：怎样按任务 ID 运行环境，由谁提供动作。内容：isaaclab CLI 及帮助 → list_envs 五列含义与过滤 → 命令表（谁产生动作）→ num_envs、max_steps 与仿真时间关系 → G1 空间形状只读 → CLI 覆盖配置 → Manager-based 与 Direct 分工（官方 Cartpole 对照）。

- [ ] **Step 3: 运行 G1 零动作并解读输出**

Run:
```bash
nvidia-smi
conda activate isaaclab-3.0
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 isaaclab zero_agent \
  --task G1Locomotion-Velocity-Flat-G1 --num_envs 4 --max_steps 20 --device cuda:0 --viz none
```
Expected: 打印观测空间（含 (4, 480)/(4, 495)）与动作空间 (4, 29)，运行 20 个环境步后正常退出（退出码 0）。记录实际用的物理 GPU。正文的运行命令、应看输出与结果解读以这次实际运行为准；若选项名与源码不符，先改正文再重跑。

- [ ] **Step 4: 作者核对＋通读审读**

核对：每个命令选项对源码确认；机制性陈述（覆盖顺序、注册发现）定位到源码行；外部链接官方；无跨专题/工程 docs/框架源码跳转；空间形状未展开推导、未预告后续章节。按规范清单从头通读。

- [ ] **Step 5: 更新 README 链接**

第 3 章移入基础篇表格，链接 `3-使用官方命令并认识任务工作流.md`。重跑链接检查脚本，Expected: 新增第 3 章且非空。

- [ ] **Step 6: 提交**

```bash
git add topics/IsaacLab基础探究/3-使用官方命令并认识任务工作流.md topics/IsaacLab基础探究/README.md
git commit -m "重写第 3 章：官方命令与任务工作流

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: 第 4 章 创建 Manager-based 工程（设计 §7 第 4 章，方案 B）

**Files:**
- Modify: `topics/IsaacLab基础探究/4-创建ManagerBased工程.md`（当前 0 字节）
- Modify: `topics/IsaacLab基础探究/README.md`（补第 4 章链接行）

**Interfaces:**
- Consumes: Task 1 规范；设计 §7 第 4 章六部分大纲与 §5.1 方案 B；旧稿生成器事实；g1_locomotion 工程实际文件。
- Produces: 完整的第 4 章；README 新增第 4 章行。基础篇四章凑齐。

**事实来源（先读再写）：**
- 旧稿（仅取生成器事实，旧稿整体是方案 A 的 Cartpole 主线，不沿用其结构）：`git show '68ac231^:topics/IsaacLab基础探究/4-创建ManagerBased工程.md'`（`isaaclab --new --non_interactive --task_type external ...` 命令与参数表、可编辑安装、`[tool.uv.sources]` pip 不读取）。
- 工程骨架：`projects/g1_locomotion/pyproject.toml`（`[project.entry-points."isaaclab.tasks"]`）、`src/g1_locomotion/tasks/velocity/config/g1/__init__.py`（gym.register）、`env_cfg.py`（G1VelocityEnvCfg 组合）、八个职责配置文件与 `agents/rsl_rl_ppo_cfg.py`、`mdp/`、`scripts/`、`assets/g1.py`。
- 日志目录结构与脚本职责：`projects/g1_locomotion/README.md`。
- 生成器选项：对 `IsaacLab/source/isaaclab/isaaclab/cli/__init__.py` 的 `--new` 分支核对。

**保留与取舍（我的调用）：**
- 方案 B：以 g1_locomotion 骨架为讲解主线，生成器只用一小节说明"骨架从哪来"。不复现旧稿的 Cartpole 生成—安装—运行全程。
- 注册只讲使用关系（任务 ID → 环境类 + 两个字符串入口），**不追踪框架内部加载链**（设计明确留给第 7 章；正文不预告）。
- `__post_init__` 点到为止；`agents/` 与环境配置相互独立。
- 职责地图覆盖：改模型/场景/目标/控制/输入/评分/结束/随机化/难度/算法各去哪个文件；`mdp/` 只放必要自定义函数。
- scripts/ 列 train/play 的 shell 与 Python 入口、检查与评估脚本职责（详细留给后续章节，但正文不跳转）、日志目录结构。
- 运行不强制，最多一次 `isaaclab list_envs --keyword G1Locomotion`。

- [ ] **Step 1: 取回旧稿并读工程骨架**

Run:
```bash
git show '68ac231^:topics/IsaacLab基础探究/4-创建ManagerBased工程.md' > /tmp/old_ch4.md
```
Read: 上述工程文件。核对注册项的 TASK_ID、entry_point、`env_cfg_entry_point`、`rsl_rl_cfg_entry_point` 实际字符串；G1VelocityEnvCfg 的八个配置字段名与对应文件。

- [ ] **Step 2: 按设计 §7 第 4 章六部分写第 4 章**

核心问题：一个外部工程怎样变成可以按 ID 运行的任务，开发时要改什么去哪里改。六部分：骨架从哪来（生成器一小节）→ pyproject.toml → 注册 → 配置组合（字段表）→ 职责地图 → scripts/ 与日志目录。代码摘录展示完整配置类或注册块，不截成零散字段（设计 §9）。

- [ ] **Step 3: 可选运行核对注册**

Run:
```bash
conda activate isaaclab-3.0
isaaclab list_envs --keyword G1Locomotion
```
Expected: 出现 `G1Locomotion-Velocity-Flat-G1`，Entry Point 为 `isaaclab.envs:ManagerBasedRLEnv`，RL Libraries 含 `rsl_rl`。正文若给这条命令，输出以实际为准。

- [ ] **Step 4: 作者核对＋通读审读**

核对：注册字符串、配置字段名、文件路径与工程一致；未追踪框架内部加载链；未展开 __post_init__ 细节；外部链接官方；无跨专题/工程 docs/框架源码跳转（工程文件用代码链接引用是允许的）。按规范清单从头通读。

- [ ] **Step 5: 更新 README 链接**

第 4 章移入基础篇表格，链接 `4-创建ManagerBased工程.md`。重跑链接检查脚本，Expected: 基础篇四章全部带链接且非空。

- [ ] **Step 6: 提交**

```bash
git add topics/IsaacLab基础探究/4-创建ManagerBased工程.md topics/IsaacLab基础探究/README.md
git commit -m "重写第 4 章：以 G1 工程骨架讲 Manager-based 工程

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: 第 1 章复核与基础篇整批一致性

**Files:**
- Modify: `topics/IsaacLab基础探究/1-认识IsaacLab3.0.md`（仅在复核发现问题时改）
- Modify: `topics/IsaacLab基础探究/README.md`（仅在导航需修正时改）

**Interfaces:**
- Consumes: Task 1 修改后的规范；设计 §7 第 1 章"保留/修改"清单；Task 2—5 产出。
- Produces: 与修改后规范一致的第 1 章；整批导航与术语一致性确认。完成后交用户审阅，不进入资产与场景篇。

- [ ] **Step 1: 按修改后规范复核第 1 章**

Read 第 1 章全文，对照设计 §7 第 1 章：
- 保留项仍在：三方分工、配置与运行对象区别、模型/资产/场景/任务/算法/权重区分、一次交互五类数据、并行环境、物理与显示分工、职责判断练习、膝关节 0.3 + 0.25 × 1 = 0.55 rad 锚点。
- 修改项已落实：无提前出现的课程采样范围（−0.1～0.1 m/s）等后续细节；2.x 迁移对比已压缩为要点；成片表格已改讲课段落（仅保留确需逐项对照的表）。
- 按规范清单通读：概念先解释再使用、术语区分、无跨专题/工程 docs/框架源码跳转、无"后面再讲"。
发现问题就改；无问题则不改文件。

- [ ] **Step 2: 整批一致性检查**

Run:
```bash
python3 - <<'PY'
import re, pathlib
root = pathlib.Path('topics/IsaacLab基础探究')
text = (root/'README.md').read_text()
links = re.findall(r'\]\(([^)]+\.md)\)', text)
for l in links:
    p = root / l
    assert p.exists() and p.stat().st_size > 0, f'broken/empty: {l}'
print('links OK:', links)
PY
```
Expected: 链接含第 1—4 章与 A1、A2，全部非空；第 5—17 章仍为无链接标题。再抽查四章术语一致（"并行环境""策略演示"等规范用词）、任务 ID 与命令路径一致。

- [ ] **Step 3: 提交（若有改动）**

```bash
git add topics/IsaacLab基础探究/1-认识IsaacLab3.0.md topics/IsaacLab基础探究/README.md
git commit -m "按新规范复核第 1 章并核对基础篇一致性

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
若 Step 1/2 无任何改动，跳过本提交。

- [ ] **Step 4: 交付用户审阅**

向用户报告：基础篇四章完成；列出实施中发现并按源码处理的设计出入（至少含 list_envs 五列、第 2 章安装命令以 profile 为准）；给出各章路径与提交。等待用户审阅，**不自行进入资产与场景篇（第 5—6 章）**。

---

## Self-Review

**1. Spec coverage:** 设计 §6.1 → Task 1；§6.2 → Task 2；§7 第 2/3/4 章 → Task 3/4/5；§8.2"每章通读审读" → 各 Task 的审读步骤；§8.4"每完成一章更新 README 链接" → Task 3/4/5 Step 5；§7 第 1 章保留/修改 → Task 6；§8.3"每篇交用户审阅" → Task 6 Step 4。§4 验证原则 → Task 1 落地＋各章运行步骤只保留设计规定的运行（第 2 章检查、第 3 章零动作、第 4 章可选 list_envs）。无遗漏。

**2. Step scan:** 每步一个可核对动作（核对事实/写作/运行/审读/更新导航/提交）。运行步骤都给命令与预期输出；写作步骤给大纲来源（设计 §7）与本计划的取舍决策，不代写正文。

**3. Type consistency:** 文件名全程一致（`4-创建ManagerBased工程.md` 等不改名）；README 链接检查脚本在 Task 2/3/4/5/6 复用同一形式；list_envs 五列、安装命令以 profile 为准在"已知出入"与各 Task 一致引用。

**4. Review Focus:** 五类失效分别钉在 Task 2—6 的链接检查（1）、Task 4 源码核对＋运行（2）、Task 3/4 数值溯源（3）、Task 4/5 作者核对定位源码行（4）、Task 6 通读（5）。

**5. Proportion:** 本计划钉死决策、事实来源与核对方法，章节正文大纲引用设计 §7 而不复述；代码块仅含规范替换文本与核对脚本，无章节正文转录。