# 第 1、2 章重写 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 重写第 2 章（按用户给定的安装流程）和第 1 章（范围同旧稿、文字重写），更新 README，确认第 3—17 章对两章的引用仍然成立。

**Architecture:** 文档批次，不改工程代码。先写第 2 章，再写第 1 章（第 1 章的“本例组合”须与第 2 章组件表一致），最后做跨章引用核对与 README 更新。

**Tech Stack:** Markdown 教程；事实来源为本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码、`~/.isaaclab/install_profile.yaml`、官方 v3.0.0 安装说明；检查命令在 Conda `isaaclab-3.0` 中实跑。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称“设计”），§0、§7 第 1、2 章条目、§8。

## Global Constraints

- 不修改 `projects/g1_locomotion/`、`IsaacLab/`、第 3—17 章、附录 A1/A2（跨章核对只读；如发现引用失效，先报告用户再决定改哪边）。
- **绝不执行安装命令**（`conda create`、`pip install`、`isaaclab.sh --install`、`git clone`），不重复安装、不重新解析依赖（CLAUDE.md）。安装命令只对照源码与 profile 核对；检查命令可实跑。
- 写作遵守 `topics/专题编写规范.md`，特别是：环境安装专题聚焦组件职责、前提条件、安装顺序和必要命令检查，不编写配套检查脚本，不展开仿真接口或可视化操作；命令首次出现先说来源与用法；原稿逐项对照的技术表格保留；正文不跳转其他专题、工程 docs 或框架源码路径。
- 旧稿在 `HEAD`：`git show HEAD:"topics/IsaacLab基础探究/1-认识IsaacLab3.0.md"`、`git show HEAD:"topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md"`。旧稿的技术事实可复用，但须重新核对。
- 非交互 shell 激活：`source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0`。GPU 检查前先 `nvidia-smi`，默认 `CUDA_VISIBLE_DEVICES=7`。
- 提交信息中文短句，结尾加 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。在 `codex/manager-course-06-14` 提交，只 `git add` 本批文件，不 push。工作树里用户已有的其他改动（删除的旧计划等）不顺带提交。

## Review Focus

1. **安装命令与本机/源码不符**：环境名、Isaac Sim 版本、`--install` 选项、工程包 `--no-deps`。
2. **把“检查通过”写成“安装命令已在本机重跑”**：验证边界必须如实。
3. **锚点丢失**：后续章节引用的第 1 章三个锚点、第 2 章组件表与安装链。
4. **第 1 章重写变成删减**：范围同旧稿八节，只改表达。

## 事实锚点（已核对，写作时再核一遍）

**安装流程（第 2 章主线）**

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
IsaacLab/isaaclab.sh --install 'rl[rsl-rl],visualizer[viser]'
python -m pip install --no-deps -e projects/g1_locomotion
```

- `isaaclab.sh --install` 的帮助（`IsaacLab/source/isaaclab/isaaclab/cli/__init__.py:277-300`）列出 `rl[rsl-rl|skrl|sb3|rl-games]`、`visualizer[kit|rerun|viser]`，默认 `all`。
- `command_install`（`IsaacLab/source/isaaclab/isaaclab/cli/commands/install.py:1126` 起）做的事：没有 `cmake` 时用 `sudo apt-get` 装 `cmake build-essential`（`_install_system_deps`，:73）；只有选项里写了 `isaacsim` 才装 Isaac Sim（所以第 3 步单独 pip 安装是必要的）；`_ensure_cuda_torch`（:290）从 `https://download.pytorch.org/whl/cu130` 装固定版本的 torch/torchvision（本机 2.11.0+cu130 / 0.26.0+cu130）；以可编辑方式安装 Isaac Lab 各子包，再装所选 extra 的依赖。
- 本机实测（2026-11-18）：Python 3.12.16，解释器 `/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python`；isaacsim 6.2.0.0、isaaclab 28.0.0、isaaclab-visualizers 2.1.0、rsl-rl-lib 5.5.1、torch 2.11.0+cu130（`torch.version.cuda` 13.0）、viser 1.1.1、g1_locomotion 0.1.0（可编辑，指向 `projects/g1_locomotion`）；GPU 7 上 1000×1000 全 1 矩阵相乘求和得 1e9，设备名 NVIDIA GeForce RTX 3090。
- `isaaclab list_envs` 选项：`--keyword`、`--all`、`--show_presets`。
- `install_profile.yaml`：`intentional_overrides` 记录 `fsspec`/`urllib3` 的有意覆盖（Isaac Lab 根 `pyproject.toml` `[tool.uv].override-dependencies`）；`compatibility_command`（numba/llvmlite/click/huggingface-hub 固定）不写入主线。

---

### Task 1: 第 2 章 搭建与检查 Isaac Lab 环境

**Files:** Create `topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md`

- [ ] **Step 1：读材料。** 读设计 §7 第 2 章条目、规范全文、旧稿第 2 章、`install_profile.yaml`、上面的 `install.py` 段落。
- [ ] **Step 2：写正文。** 结构建议（作者可调）：
  1. 开头：要在 Ubuntu 上装出能跑 G1 任务的环境，读完能做什么；本机已装好，命令供新机器复现。
  2. 安装前：组件与版本表（保留旧稿表格，补 `isaaclab-visualizers`/viser 一行）；机器要求与 `nvidia-smi`（驱动支持的 CUDA 版本 ≠ PyTorch 构建版本）；Isaac Sim 版本由 Isaac Lab 标签决定（官方 v3.0.0 安装说明链接）。
  3. 六步安装，按上面的流程逐条讲：命令来源、选项含义、执行效果。在首次相关处放短注：EULA；`git clone` 只取源码（本工作区用子模块固定 v3.0.0、同步用 `git submodule update --init --recursive`）；`--install` 会装 torch cu130 并可能 sudo 装 cmake；可编辑安装与 `--no-deps`（不让工程包重新解析依赖、覆盖已固定的版本）；激活钩子注入 `.runtime/` 图形库（所以先 `conda activate`，不直接调用环境内的 python 路径）；`pip check` 的 `fsspec`/`urllib3` 冲突是有意覆盖。
  4. 检查：解释器与 Python 版本；关键包版本（`python -m pip list` 过滤或 `pip show`）；CUDA 计算（`CUDA_VISIBLE_DEVICES=7 python -c ...` 做一次小矩阵运算）；`isaaclab list_envs --keyword G1Locomotion` 找到任务。每条写清应看到什么、证明了什么。
- [ ] **Step 3：实跑检查命令。** 在 `isaaclab-3.0` 中跑正文的每条检查命令，输出摘录按实际结果写入正文。不跑任何安装命令。
- [ ] **Step 4：核对。** 安装命令逐条对照事实锚点；正文里每条命令都在首次出现处解释；第 7、14 章引用的组件表与安装链存在（`grep -n "第 2 章" topics/IsaacLab基础探究/7-*.md topics/IsaacLab基础探究/14-*.md` 对照）。
- [ ] **Step 5：从头通读审读**（规范最后一节的清单）。
- [ ] **Step 6：提交。** `git add "topics/IsaacLab基础探究/2-搭建与检查IsaacLab环境.md"`，提交信息“重写第 2 章：按官方流程安装与检查环境”。

### Task 2: 第 1 章 认识 Isaac Lab 3.0

**Files:** Create `topics/IsaacLab基础探究/1-认识IsaacLab3.0.md`

- [ ] **Step 1：读材料。** 设计 §7 第 1 章条目、规范、旧稿第 1 章（八节）、新第 2 章组件表。
- [ ] **Step 2：写正文。** 范围同旧稿八节，改为讲课口吻、问题推动；成片表格改成段落，只留确需逐项对照的表；不出现后续章节的细节（例如课程采样范围）。
- [ ] **Step 3：锚点核对。** 逐条确认正文有：左膝默认 0.3 rad、动作 1 → 目标 0.3 + 0.25 × 1 = 0.55 rad、目标不等于实际角度；五类数据（命令、观测、动作、奖励、结束信息）；并行环境“相同模型与规则、各自保存状态、接收动作和处理回合重置”。“本例组合”与第 2 章组件表一致。
- [ ] **Step 4：从头通读审读。**
- [ ] **Step 5：提交。** 只 add 本章文件，提交信息“重写第 1 章：认识 Isaac Lab 3.0 的分工”。

### Task 3: 跨章引用核对与 README

**Files:** Modify `topics/IsaacLab基础探究/README.md`

- [ ] **Step 1：** `grep -n "第 1 章\|第 2 章" topics/IsaacLab基础探究/*.md`，逐处确认引用内容在新稿中存在、表述一致。失效处列出，交用户决定（不擅改第 3—17 章）。
- [ ] **Step 2：** README 补回第 1 章一行（链接 `1-认识IsaacLab3.0.md`），第 2 章一行与新稿核心问题一致；检查两处链接目标存在。
- [ ] **Step 3：** 提交 README（只 add README），提交信息“更新目录：补回第 1 章并同步第 2 章”。
- [ ] **Step 4：** 交用户审阅，汇报：实跑的检查与结果、未实跑的安装命令（只核对）、任何引用失效或与设计不一致处。

## Self-Review

- 设计 §7 第 1 章条目 → Task 2；第 2 章条目 → Task 1；§8 第 2、3 步 → Task 3。
- 锚点与验证边界各有对应核对步骤；没有安装命令被执行。
