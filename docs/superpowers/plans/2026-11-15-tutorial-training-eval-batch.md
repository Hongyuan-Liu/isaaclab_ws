# 教程训练与评估篇批次 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 写完训练与评估篇第 14—17 章（PPO 配置/训练链路/策略演示与导出/评估），更新 README 链接；这是教程最后一篇，完成后做整分支终审并统一交用户审阅。

**Architecture:** 文档批次，不改任何工程代码。四章各为一个任务。第 14 章讲 PPO 配置（不运行）；第 15/16/17 章是运行时章节，各含设计规定的运行（短训练/策略演示/评估）。运行产生的日志/权重/视频均被 .gitignore 排除，**绝不提交**；正文引用的日志路径是本机样例。运行依赖已装好的 Conda 环境与 GPU。

**Tech Stack:** Markdown 教程；事实核对依据本地 `IsaacLab/` v3.0.0（e3f7d9ff）源码、RSL-RL 5.5.1 与工程脚本；运行在 Conda `isaaclab-3.0`、物理 GPU 7（进程内 cuda:0）。

**Spec:** `docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md`（下称"设计"，§7 第 14–17 章）。实施者同时读设计与本计划；章节大纲以设计 §7 为准，本计划钉死事实来源、运行机制、设计未定的决策与核对方法。

## Global Constraints

每条任务都隐含包含本节全部约束。

- 不修改 `projects/g1_locomotion/` 的任何文件；教程只引用和摘录代码。发现注释与实际行为不符或疑似问题，记录交用户决定（设计 §2）。
- 不改动附录 A1、A2；不新增其他任务，不讨论改进算法（设计 §2）。
- 事实来源：本地 `IsaacLab/`（v3.0.0，e3f7d9ff）源码、RSL-RL 与工程脚本；正文外部链接只用官方公开文档和宇树官方模型库（设计 §3）。数值以源码为准，发现与设计不一致按源码写并告知用户（设计 §9）。
- 命令从工作区根目录执行，使用 `conda activate isaaclab-3.0`（非交互 shell 先 `source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh`）；GPU 默认物理卡 7（进程内 cuda:0）；**跑 GPU 任务前先 `nvidia-smi` 看负载并记录实际设备**（设计 §3、CLAUDE.md）。
- 章节独立：正文不跳转到其他专题、工程 docs 或框架源码路径；工程文件可以用代码链接引用（设计 §3）。不预告后续章节（本篇是最后一篇）。
- 验证从简（设计 §4）：第 14 章不运行；第 15 章一次短训练（32 环境 3 轮）、第 16 章一次演示、第 17 章按需评估比较；作者核对不写进正文。
- **运行产物（logs/权重/视频/导出网络）被 .gitignore 排除，绝不 git add/提交**；提交只触及章节文件与 README。正文日志路径标注为本机样例。
- 写作遵守 `topics/专题编写规范.md`（术语首现解释、技术对照表保留、事实与解释分开、验证边界等）。
- 反目标（设计 §2）：不逐行复述代码注释或只翻译配置字段；不每节机械附运行验证；不把推测写成事实。
- 环境已装好：绝不执行安装命令，不重复安装、不重新解析依赖（CLAUDE.md）。
- 短训练只能证明管线能跑，不能证明学会行走；固定基座检查不能证明浮动基座站稳；评估用已有检查点时如实说明其训练程度（设计 §6、CLAUDE.md）。
- 提交信息中文短句，结尾加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。在当前分支 `codex/manager-course-06-14` 提交，不 push。

## Review Focus

设计隐含、本篇最容易漏掉的五类失效，按最可能咬到读者的顺序排列；每条都在所属任务的核对步骤里钉住。

1. **运行命令跑不通或挂死**：play 默认无限运行直到 Ctrl+C，验证须有界（timeout）；训练/评估选项名错误；GPU/EULA 未设。→ ch15/16/17 运行步骤给确切命令与有界验证。
2. **把短训练/短检查点当成学会行走**：3 轮训练或 model_0/model_2 检查点不是收敛策略；评估结论须如实说明训练程度与验证边界。→ ch15/17 解读步骤钉住边界。
3. **PPO 参数语义错**：clip_param 是损失裁剪非动作裁剪、entropy_coef 非动作噪声、init_std 非目标角、value_loss_coef 非环境奖励权重、adaptive KL 阈值、num_learning_epochs×num_mini_batches=20 次更新。→ ch14 逐项对源码。
4. **检查点契约/续训条件错**：加载需 obs/action/网络一致（assert_same_interface）；续训恢复网络/优化器/迭代号、环境重建；--checkpoint latest 查找；params/env.yaml+agent.yaml。→ ch16/17 核对。
5. **评估变量控制错**：三模式 pd/untrained/trained 各控制什么；关闭课程/随机化/推扰/噪声、固定命令与初态；每环境相同完整回合配额；指标 pre-step 采样。→ ch17 对 evaluate.py 核对。

## File Structure

| 文件 | 职责 | 任务 |
| --- | --- | --- |
| `topics/IsaacLab基础探究/14-PPO与RSL-RL配置.md` | 第 14 章 PPO 配置 | Task 1 |
| `topics/IsaacLab基础探究/15-训练链路从命令到learn.md` | 第 15 章 训练链路＋短训练 | Task 2 |
| `topics/IsaacLab基础探究/16-策略演示与导出.md` | 第 16 章 演示与导出＋演示运行 | Task 3 |
| `topics/IsaacLab基础探究/17-评估G1是否学会了速度跟踪.md` | 第 17 章 评估＋评估运行 | Task 4 |
| `topics/IsaacLab基础探究/README.md` | 每完成一章把"待写"标题升级为带链接表格行 | 各任务 |

**文件名决策（我的调用）：** 如上（设计标题去全角冒号）。README 链接文字用设计 §7 标题措辞，链接目标为上述文件名。不动其他章节、A1/A2、projects/、IsaacLab/。

## 事实来源与关键锚点（我已核对；实施者写作时以源码再核对一遍）

**ch14 PPO**（`agents/rsl_rl_ppo_cfg.py`，`G1PPORunnerCfg(RslRlOnPolicyRunnerCfg)`）：seed 42、num_steps_per_env 24（×4096=98304 转移）、max_iterations 50000、save_interval 100、experiment_name g1_velocity、logger tensorboard、init_at_random_ep_len True（随机回合计步，不先推进仿真）、clip_actions None（wrapper 不裁剪，不改动作 0.25 缩放）。obs_groups {"actor":["policy"],"critic":["critic"]}（actor 480/critic 495）。actor/critic RslRlMLPModelCfg hidden_dims [512,256,128]、activation elu、obs_normalization False；actor distribution_cfg GaussianDistributionCfg init_std 1.0（可学习，非目标角）。algorithm RslRlPpoAlgorithmCfg：value_loss_coef 1.0、use_clipped_value_loss True、clip_param 0.2（概率比裁剪到[0.8,1.2]取较小损失，非保证实际比在范围）、entropy_coef 0.01、num_learning_epochs 5、num_mini_batches 4（5×4=20 次更新/轮）、learning_rate 1e-3、schedule adaptive、gamma 0.99、lam 0.95、desired_kl 0.01（KL>0.02 降 lr，0<KL<0.005 升）、max_grad_norm 1.0（actor/critic 梯度范数，非参数值）。一次迭代=每环境 24 步采样+PPO 更新，非一个回合。

**ch15 训练链路**（`scripts/train.sh`/`train.py`＋官方）：train.sh 设 CUDA_VISIBLE_DEVICES 默认 7、OMNI_KIT_ACCEPT_EULA=yes，默认 --num_envs 4096 --max_iterations 50000 --viz none，末尾参数覆盖。train.py `os.chdir(工程根)` 让日志落工程内，调 `run_train_cli()`。官方链路：解析任务配置→CLI 覆盖（--num_envs→scene.num_envs、--max_iterations→agent）→创建环境→RslRlVecEnvWrapper→create_rsl_rl_runner→OnPolicyRunner.learn（采样→计算回报→更新循环）。日志 `logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/`：model_N.pt、params/（env.yaml+agent.yaml）、run.json、events.out.tfevents.*。续训 --checkpoint latest/绝对路径，恢复网络/优化器/lr/迭代号，环境重建，输出新运行目录；无需 --resume。短训练 32 环境 3 轮只证明管线。

**ch16 演示与导出**（`scripts/play.sh`/`play.py`＋`env_cfg.play_mode()`＋官方 run_play_cli）：play.sh 默认 --checkpoint latest --num_envs 4 --viz viser。play.py chdir 工程根调 run_play_cli。play_mode()：num_envs 32、terrain num_rows 2/num_cols 10、commands.ranges=limit_ranges（不调父类，保留观测噪声/事件）。检查点查找 latest；加载需 obs/action/网络结构一致。play 自动导出 JIT/ONNX 到 exported/（policy.pt/policy.onnx）。--viz kit/viser/none、--real-time。play 无限运行直到 Ctrl+C（关浏览器不停仿真）。**验证须有界**（timeout  bounded run，--viz none 确认加载+步进后停）。

**ch17 评估**（`scripts/evaluate.py`/`evaluation_stats.py`/`check_model.py`）：evaluate.py --mode pd/untrained/trained（trained 需 --checkpoint）、--num_envs 4 --episodes 5 --seed 42 --command 0.5 0 0 --episode_length_s 20 --output（必填）。关闭课程/材质质量随机化/推扰/观测噪声，固定命令与初态（pose_range {}、joint velocity (0,0)、rel_standing_envs 0、ranges 固定为 command）。EpisodeQuota 每环境相同完整回合配额。指标 pre-step 采样：linear_error（root_lin_vel_b xy−target xy 范数）、yaw_error、posture_rms（关节相对默认 RMS）、tilt（acos(−projected_gravity_b z)）；episode 均值再等权平均完整回合。pd 模式零动作→默认姿态目标；trained 加载检查点并 assert_same_interface（model hashes+actions/observations/actor/critic/obs_groups/clip_actions/step_dt）。报告 JSON。check_model.py 离线核对 manifest 哈希+USD（29 关节 30 刚体），不启动仿真。**已有检查点为短训练（model_0/model_2），非收敛行走策略；结论须如实说明。**

## 运行机制（运行时章节共用）

- 激活：`source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0`。
- GPU：先 `nvidia-smi` 看负载（当前 8 卡空闲），默认物理 7（`CUDA_VISIBLE_DEVICES=7`，进程内 cuda:0），记录实际设备。
- 训练/评估脚本自带 EULA 与 GPU 默认（train.sh/play.sh）；直接 python 调 evaluate.py 需 `OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7`。
- play 无限运行：验证用 `timeout 60 bash projects/g1_locomotion/scripts/play.sh --viz none --checkpoint <abs>`（确认加载检查点、打印空间、步进，超时自动停）；正文说明实际演示用 --viz viser+SSH 隧道（端口见工程 README）或 --viz kit 远程桌面，Ctrl+C 结束。
- 检查点：ch15 短训练产生新运行目录与检查点（与当前配置兼容）；ch16/ch17 优先用 ch15 产生的检查点（绝对路径），或 latest。已有旧检查点（2026-11-10 model_0）可能与当前配置契约不一致，谨慎使用。
- 运行产物 git-ignored：绝不 git add logs/；提交只含章节＋README。

---

### Task 1: 第 14 章 PPO 与 RSL-RL 配置（设计 §7 第 14 章）

**Files:** Create `14-PPO与RSL-RL配置.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 14 章、ch14 锚点、rsl_rl_ppo_cfg.py、官方 RslRl*Cfg 源码、第 10 章 obs_groups。Produces 第 14 章＋README 行。

- [ ] **Step 1: 核对 PPO 事实** — Read rsl_rl_ppo_cfg.py 与官方 RslRlOnPolicyRunnerCfg/RslRlMLPModelCfg/RslRlPpoAlgorithmCfg；逐项核对锚点参数语义；记录不一致（按源码）。
- [ ] **Step 2: 写第 14 章** — 核心问题：谁收集数据并更新网络。一次迭代含义（24 步×4096）→obs_groups 映射 actor/critic→网络结构与 ELU→高斯分布 init_std→PPO 各参数（clip/熵/epoch/mini-batch/adaptive lr 与 KL/gamma/lam/梯度裁剪）含义与本例取值→init_at_random_ep_len。完整配置摘录。易混点（clip 损失非动作、entropy 非噪声、init_std 非目标角、value_loss_coef 非奖励权重）就近区分。
- [ ] **Step 3: 作者核对** — 参数语义对源码；20 次更新/轮推导；外部链接官方；无跨章/前向。不运行。
- [ ] **Step 4: 通读＋范围检查** — 规范清单；不展开训练链路内部（第 15 章）或评估（第 17 章）。
- [ ] **Step 5: 更新 README 链接** — 链接 `14-PPO与RSL-RL配置.md`；链接检查（系统 python3，期望 ch1–14+A1/A2 非空）。
- [ ] **Step 6: 提交** — 中文提交信息＋Co-Authored-By。

### Task 2: 第 15 章 训练链路：从命令到 learn（设计 §7 第 15 章）

**Files:** Create `15-训练链路从命令到learn.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 15 章、ch15 锚点、train.sh/train.py、官方 run_train_cli/RslRlVecEnvWrapper/OnPolicyRunner 源码、第 14 章 PPO。Produces 第 15 章＋README 行＋一个短训练运行目录（git-ignored，供 ch16/17 用检查点）。

- [ ] **Step 1: 核对训练链路事实** — Read train.sh/train.py 与官方 run_train_cli、RslRlVecEnvWrapper、create_rsl_rl_runner、OnPolicyRunner.learn；核对 shell→chdir→CLI 覆盖→环境→wrapper→runner→learn 链路与日志结构；记录不一致。
- [ ] **Step 2: 写第 15 章** — 核心问题：从命令到 learn 内部发生什么。shell 设 GPU/EULA→chdir 工程根→CLI 覆盖配置→环境创建→wrapper→OnPolicyRunner→learn 循环（采样/计算回报/更新）→日志目录 params/run.json/检查点→续训 --checkpoint latest。代码摘录关键入口。
- [ ] **Step 3: 运行短训练并解读** — `nvidia-smi` 后：
```bash
source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name tutorial_ch15
```
Expected: 创建 `logs/rsl_rl/g1_velocity/<时间戳>_tutorial_ch15/`，含 model_*.pt、params/env.yaml+agent.yaml、run.json、events；打印迭代/奖励。记录实际 GPU 与运行目录路径（供 ch16/17）。正文命令/输出/目录以实跑为准；**明确短训练只证明管线能跑，不证明学会行走**。绝不提交 logs。
- [ ] **Step 4: 作者核对＋通读** — 链路对源码；续训条件正确；运行边界说明；外部链接官方；无跨章/前向；规范清单通读。
- [ ] **Step 5: 更新 README 链接** — 链接 `15-训练链路从命令到learn.md`；链接检查期望 ch1–15+A1/A2。
- [ ] **Step 6: 提交** — 只 add 章节＋README（不含 logs）；中文提交信息＋Co-Authored-By。

### Task 3: 第 16 章 策略演示与导出（设计 §7 第 16 章）

**Files:** Create `16-策略演示与导出.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 16 章、ch16 锚点、play.sh/play.py、env_cfg.play_mode、官方 run_play_cli、第 15 章检查点。Produces 第 16 章＋README 行。

- [ ] **Step 1: 核对演示链路事实** — Read play.sh/play.py、play_mode()、官方 run_play_cli（检查点查找/加载/导出）；核对演示与训练配置差异、加载契约、JIT/ONNX 导出、--viz/--real-time；记录不一致。
- [ ] **Step 2: 写第 16 章** — 核心问题：怎样加载策略并演示。演示与训练配置差异（play_mode）→检查点查找与加载条件（obs/action/网络一致）→JIT/ONNX 导出→--viz 选择与 --real-time（查看器细节引附录 A1 知识但正文独立讲清当前操作）。代码摘录 play_mode 与入口。
- [ ] **Step 3: 有界运行演示核对** — `nvidia-smi` 后，用第 15 章检查点（绝对路径）有界验证：
```bash
source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0
timeout 60 bash projects/g1_locomotion/scripts/play.sh --viz none --checkpoint <第15章检查点绝对路径>
```
Expected: 加载检查点、打印空间、步进，timeout 自动停（退出码 124 属正常有界停止）；exported/ 生成 policy.pt/policy.onnx。正文说明实际演示用 --viz viser+SSH 隧道或 kit 远程桌面、Ctrl+C 结束；本次为有界管线验证。绝不提交 logs/exported。
- [ ] **Step 4: 作者核对＋通读** — 加载契约/导出对源码；演示边界；外部链接官方；无跨章/前向；规范清单。
- [ ] **Step 5: 更新 README 链接** — 链接 `16-策略演示与导出.md`；链接检查期望 ch1–16+A1/A2。
- [ ] **Step 6: 提交** — 只 add 章节＋README；中文提交信息＋Co-Authored-By。

### Task 4: 第 17 章 评估：G1 是否学会了速度跟踪（设计 §7 第 17 章）

**Files:** Create `17-评估G1是否学会了速度跟踪.md`；Modify README。
**Interfaces:** Consumes 设计 §7 第 17 章、ch17 锚点、evaluate.py/evaluation_stats.py/check_model.py、第 15 章检查点。Produces 第 17 章＋README 行。训练与评估篇凑齐。

- [ ] **Step 1: 核对评估事实** — Read evaluate.py/evaluation_stats.py/check_model.py；核对三模式控制变量、关闭随机化/课程/推扰/噪声、固定命令初态、EpisodeQuota 配额、指标 pre-step 采样与计算、assert_same_interface、check_model 离线核对；记录不一致。
- [ ] **Step 2: 写第 17 章** — 核心问题：默认姿态/初始网络/训练后网络表现差异。为何每环境相同完整回合配额→三模式各控制什么变量→指标（速度误差/存活时长/失败比例/姿态）→怎样读结论→check_model 离线核对。代码摘录关键评估逻辑。
- [ ] **Step 3: 按需运行评估比较** — `nvidia-smi` 后，用第 15 章检查点跑三模式（每模式 --num_envs 4 --episodes 5 --output 到 git-ignored 路径如 logs/eval_ch17_<mode>.json）：
```bash
source /home/liuhongyuan/miniconda3/etc/profile.d/conda.sh && conda activate isaaclab-3.0
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python projects/g1_locomotion/scripts/evaluate.py --mode pd --num_envs 4 --episodes 5 --output logs/eval_ch17_pd.json --device cuda:0 --viz none
# untrained 同上 --mode untrained；trained 加 --checkpoint <第15章检查点绝对路径> --mode trained
python projects/g1_locomotion/scripts/check_model.py
```
Expected: 各模式输出 JSON 指标；check_model 离线核对通过。**如实说明所用检查点是短训练（3 轮），非收敛行走策略；比较展示的是评估方法与变量控制，不是"已学会行走"的结论。** 若检查点契约不一致导致 trained 失败，如实记录并说明加载条件。绝不提交 logs/评估输出。
- [ ] **Step 4: 作者核对＋通读** — 变量控制/指标/配额对源码；评估边界与检查点训练程度如实；外部链接官方；无跨章/前向；规范清单。
- [ ] **Step 5: 更新 README 链接** — 链接 `17-评估G1是否学会了速度跟踪.md`；链接检查期望 ch1–17+A1/A2 全非空；17 章目录齐。
- [ ] **Step 6: 提交** — 只 add 章节＋README；中文提交信息＋Co-Authored-By。

---

## Self-Review

**1. Spec coverage:** 设计 §7 第 14/15/16/17 章 → Task 1–4；§8.4 每章更新 README → 各 Task Step 5；§4 运行时章节（15 短训练/16 演示/17 评估）→ 各 Task Step 3；§6 验证边界（短训练/固定基座/检查点训练程度）→ ch15/17 解读。无遗漏。

**2. Step scan:** 每步一个可核对动作；运行步骤给确切命令＋有界验证＋预期输出；锚点给配置事实供溯源；写作给大纲来源（设计 §7）与取舍，不代写正文。

**3. Type consistency:** 文件名全程一致；链接检查脚本复用前篇；检查点跨任务传递（ch15→ch16/17）明确；base_velocity/obs_groups 等跨章引用一致。

**4. Review Focus:** 五类失效钉在 ch15/16/17 运行机制（1）、ch15/17 边界（2）、ch14 参数语义（3）、ch16/17 契约（4）、ch17 变量控制（5）。

**5. Proportion:** 四章计划；锚点与运行机制是实施者所需事实地图（非正文转录）；大纲引用设计 §7；代码块仅运行命令与链接检查脚本。