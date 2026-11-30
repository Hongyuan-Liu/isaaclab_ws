# 训练链路：从命令到 learn

![第 17 章封面：训练链路：从命令到 learn](images/17-00-封面.svg)

第 16 章讲了训练循环 `learn` 里一次迭代做什么。可是从敲下训练命令，到 `learn` 开始第一次迭代，中间经过了哪些程序、各做了什么？日志、检查点为什么出现在工程目录下？正式训练要多久，训练曲线怎么读？续训时又从哪里接着来？本章回答：一条训练命令按下之后，到 `learn` 循环开始，每一步由谁执行？

讲解对象是 [scripts/train.sh](../../projects/g1_locomotion/scripts/train.sh)、[scripts/train.py](../../projects/g1_locomotion/scripts/train.py)，以及它们调用的官方训练入口 `run_train_cli`。第 1 节先跑一次短训练；第 2—5 节沿调用顺序逐层往下看；第 6 节看输出目录；第 7 节跑一次正式训练并读日志曲线；第 8 节讲续训并接着第 7 节继续训练。

## 1. 先跑一次短训练

先用 32 个并行环境跑 3 次迭代（运行名 `smoke`），确认整条训练链路能跑通：

```bash
CUDA_VISIBLE_DEVICES=0 bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke
```

终端依次打印日志目录、环境构造信息和 3 段训练日志，看到 `Training time: …` 即正常结束；输出落在 `projects/g1_locomotion/logs/rsl_rl/g1_velocity/<时间戳>_smoke/`（含检查点 `model_0.pt`、`model_2.pt`）。这次运行只证明管线通了，3 次迭代学不会走路。

这条命令背后按五层依次调用——本工程只写最外层两个小脚本，其余全部复用官方代码：

```text
train.sh          本例：选 GPU、接受许可、填默认参数、用工程的 Python 启动
  └─ train.py     本例：切换工作目录，调用官方入口
      └─ run_train_cli                 官方：按 --rl_library 选学习库
          └─ RSL-RL 训练后端           官方：配置、环境、包装器、运行器
              └─ OnPolicyRunner.learn  RSL-RL：第 16 章的训练循环
```

## 2. 第一层：`train.sh`

[scripts/train.sh](../../projects/g1_locomotion/scripts/train.sh) 是本例写的 shell 脚本，放在工程的 `projects/g1_locomotion/scripts/` 下，是训练的命令入口：它准备运行环境并填好默认参数，再交给同目录的 `train.py`。主体如下：

```bash
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA=yes

exec "${PROJECT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --viz none \
    "$@"
```

它做三件事：

| 做什么 | 说明 |
| --- | --- |
| 选 GPU | 没设置 `CUDA_VISIBLE_DEVICES` 时默认用物理 0 号卡。进程里只看得见这一张卡，所以它的编号是 `cuda:0`，`--device cuda:0` 就是它；多卡机器换卡时在命令前写 `CUDA_VISIBLE_DEVICES=<卡号>` |
| 接受许可 | `OMNI_KIT_ACCEPT_EULA=yes` 表示接受 NVIDIA 软件许可，否则首次启动会停下来等待确认 |
| 用工程的 Python 运行 `train.py` | 直接用 `projects/g1_locomotion/.venv/bin/python`，所以不需要先激活环境，在任何目录下启动都一样 |

默认参数就是正式训练的设置：4096 个环境、50000 次迭代、不开查看器。`"$@"` 把命令行上追加的参数原样接在后面。同一个选项出现两次时，后出现的值生效，所以第 1 节追加的 `--num_envs 32 --max_iterations 3` 覆盖了默认值。

## 3. 第二层：`train.py`

[scripts/train.py](../../projects/g1_locomotion/scripts/train.py) 也是本例写的，和 `train.sh` 在同一目录，由 `train.sh` 用工程的 Python 启动。全文如下：

```python
import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_train_cli

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_train_cli())
```

只有两步：把工作目录切到工程根目录 `projects/g1_locomotion/`，然后调用官方训练入口 `run_train_cli`。

为什么要切换工作目录？官方入口按当前工作目录拼出日志位置：`logs/rsl_rl/<experiment_name>`，这是一个相对路径。不切换的话，从工作区根目录启动，日志会写到 `isaaclab_ws/logs/…`；从别的目录启动又会写到别处。切到工程根目录后，日志总是落在 `projects/g1_locomotion/logs/` 下，归属这个工程。

由此带来一个要求：`--checkpoint` 如果写相对路径，会按工程根目录解析，而不是按你启动命令的目录。所以指定具体检查点文件时，建议直接写绝对路径。

`run_train_cli` 就是第 3 章 `isaaclab train` 背后的函数，`train.py` 和 `isaaclab train` 走的是同一条官方链路，只是多了切换目录这一步。

## 4. 第三层：`run_train_cli` 选择学习库

`run_train_cli` 是 Isaac Lab 官方的训练入口函数，实现在子模块的 `IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/dispatch.py`。它本身很短，交给同文件的 `run_cli("train", …)`：

1. 加载外部工程登记的任务：读取第 4 章讲的插件入口，导入 `g1_locomotion.tasks`，任务就进了注册表。
2. 读出 `--rl_library rsl_rl`，在官方的后端表里找到 RSL-RL 的训练后端。
3. 把剩下的参数交给这个后端。

Isaac Lab 为六个学习库各写了一个训练后端，`--rl_library` 只决定用哪一个。之后的事都在 RSL-RL 训练后端里。

## 5. 第四层：RSL-RL 训练后端

RSL-RL 训练后端也是 Isaac Lab 官方代码，实现在子模块的 `IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py`。它按下面的顺序准备一切，最后调用 `learn`：

| 顺序 | 做什么 | 结果 |
| --- | --- | --- |
| 1 | 解析配置：按任务 ID 取出环境配置和 `rsl_rl_cfg_entry_point` 指向的算法配置 | `G1VelocityEnvCfg`、`G1PPORunnerCfg` 两个配置对象 |
| 2 | 启动仿真程序 | |
| 3 | 命令行改写算法配置 | `--seed`、`--run_name`、`--checkpoint`、`--logger` 等写进 `G1PPORunnerCfg` |
| 4 | 命令行改写环境配置 | `--num_envs`、`--device` 写进环境配置；`--max_iterations` 写进算法配置 |
| 5 | 统一种子 | 环境配置的 `seed` 设为算法配置的 `seed`，本例都是 42 |
| 6 | 定日志目录，写 `run.json` | `logs/rsl_rl/g1_velocity/<时间>_<run_name>/` |
| 7 | 找续训的检查点 | 没给 `--checkpoint` 时为空，从头训练 |
| 8 | 构造环境 | 即第 8 章的 `gym.make` 与构造顺序 |
| 9 | 包装环境 | 用 `RslRlVecEnvWrapper` 把环境接口转成 RSL-RL 要求的格式，并执行首次 `reset` |
| 10 | 创建运行器 | `OnPolicyRunner`，按算法配置建两个网络和 PPO |
| 11 | 加载检查点 | 只在续训时 |
| 12 | 保存配置快照 | `params/env.yaml`、`params/agent.yaml` |
| 13 | `runner.learn(max_iterations, init_at_random_ep_len)` | 第 16 章的训练循环 |

## 6. 输出目录

一次训练的输出都在它自己的运行目录里：

```text
projects/g1_locomotion/logs/rsl_rl/g1_velocity/2026-11-19_12-42-19_smoke/
├── model_0.pt                         # 检查点
├── model_2.pt
├── params/
│   ├── env.yaml                       # 环境配置快照
│   └── agent.yaml                     # 算法配置快照
├── run.json                           # 运行清单：任务、学习库、算法配置入口
├── events.out.tfevents.…              # TensorBoard 事件文件
└── git/                               # 启动时各仓库的提交号、状态和未提交的改动
```

| 文件 | 内容与用途 |
| --- | --- |
| `model_<N>.pt` | 第 N 次迭代后的策略网络、价值网络、优化器状态和迭代号。迭代号是 100 的整数倍时保存，训练结束时再存最后一次；本次只有 3 次迭代（0、1、2），所以是 `model_0` 和 `model_2` |
| `params/` | 训练开始时的完整配置，包括命令行覆盖后的值，例如 `agent.yaml` 里的 `max_iterations: 3`、`run_name: smoke` |
| `run.json` | 记录任务 ID、学习库和创建时间，续训时用来自动查找最近一次同任务训练的检查点 |
| 事件文件 | 用 `tensorboard --logdir projects/g1_locomotion/logs/rsl_rl/g1_velocity` 查看各项日志曲线 |

这些文件都被 `.gitignore` 排除，不提交到仓库。把检查点拷到别处时，要连同同目录的 `params/` 和 `run.json` 一起拷，分别用于保留当时的完整配置和按任务查找最新运行。

## 7. 正式训练与读曲线

正式训练使用默认的 4096 个环境。完整 50000 次迭代在单张 RTX 3090 上要跑数天，本机先训 3000 次：

```bash
CUDA_VISIBLE_DEVICES=0 bash projects/g1_locomotion/scripts/train.sh --max_iterations 3000 --run_name ch17
```

运行目录是 `logs/rsl_rl/g1_velocity/2026-11-20_01-57-20_ch17/`，耗时约 3.7 h。在 TensorBoard 里查看几个关键指标的变化：

| 迭代 | `Mean episode length` | `Episode_Termination/timeout` | `Curriculum/velocity` | `Mean reward` |
| --- | --- | --- | --- | --- |
| 0 | 13 | 0.01 | 0.1 | −0.98 |
| 1000 | 463 | 0.07 | 0.1 | 7.05 |
| 2000 | 792 | 0.56 | 0.3 | 19.81 |
| 2999 | 848 | 0.64 | 0.4 | 23.99 |

把表里四列指标对应起来看：

- **看 `Mean episode length` 和 `Episode_Termination/timeout`：摔得少了，超六成回合能撑满 20 s。** `Episode_Termination/timeout` 是“因撑满 20 s（1000 步）正常超时结束”的回合占比：从 `0.01`（1%）升到 `0.64`（64%），说明到第 2999 次迭代，已有约六成多回合不再中途倒下、能一直撑到 20 s 超时；另外约三成多仍会提前摔倒，因此平均回合长度 `Mean episode length` 从 `13` 步涨到 `848` 步（约 17 s，尚未到满回合 1000 步）。
- **看 `Mean reward` 和 `Curriculum/velocity`：总分涨了，速度课程扩到 `0.4`。** 平均回合总奖励从 `−0.98` 涨到 `23.99`；前进速度上界从 `0.1` 扩到第 2000 次时的 `0.3`、第 2999 次时的 `0.4`（在 TensorBoard 完整曲线里可以看到：前 1666 次一直停在 `0.1`，之后扩大三次，第 2208 次升到 `0.4` 后不再继续扩大）。课程能扩大，说明 `track_linear` 成绩超过了 0.8 门槛。

**但这里有个坑：初期命令速度很小，机器人原地站着不动也能拿很高分，所以四个指标全在涨，并不代表它学会走路了。**

原因很简单：只要站稳不摔倒，回合长度和 `timeout` 就会涨；而速度跟踪奖励的公式是 `exp(−(vx误差² + vy误差²) / 0.25)`（满分 `1.0`），速度命令很小时误差本来就很小——比如要求前进 `0.1 m/s` 时，站着不动（实际速度 `0`）误差只有 `0.1`，依然能拿 `exp(−0.01 / 0.25) ≈ 0.96` 分。

假设机器人全程站着不动（实际速度一直是 `(0, 0)`），在各课程阶段的 `(vx, vy)` 范围内均匀随机抽命令，直接用上面公式算出的**理论平均跟踪分**如下（不是仿真测出来的，而是公式理论值；其中 `vy` 上限是 `±0.3`，到第 4 阶段不再扩大）：

| 课程阶段（m/s） | `vx, vy ∈ ±0.1` | `vx, vy ∈ ±0.2` | `vx, vy ∈ ±0.3` | `vx ∈ ±0.4, vy ∈ ±0.3` |
| --- | --- | --- | --- | --- |
| 站着不动的理论平均分 | `0.97` | `0.90` | `0.80` | `0.73` |
| 对比课程门槛 `0.8` | 高于 `0.8` → 扩到 `0.2` | 高于 `0.8` → 扩到 `0.3` | 达到 `0.8` → 扩到 `0.4` | 低于 `0.8` → 不再扩大 |

这组数字正好解释了上面训练日志里的现象：机器人哪怕一步不迈，只靠站稳就能在前三个阶段达到 `0.8` 门槛，把课程推到 `0.4 m/s`；到了 `0.4 m/s`，站着不动只剩 `0.73` 分，达不到 `0.8`，所以课程范围就停在 `0.4 m/s` 不再继续扩大（训练本身仍在继续，直到策略真正开始学走路、把误差降下来，课程才会继续往上涨）。

**本节结论：**

1. **仅凭训练曲线，现在还无法验证机器人到底会不会走。** 回合长度、总奖励和前期课程上涨，单靠站稳不动就能做到；要确认走得怎么样，还需要专门的演示和固定条件评估，本章不涉及。
2. **3000 次迭代明显还没训完。** 速度课程停在 `0.4 m/s`，距离上限 `1.0 m/s` 还很远，需要先从 `model_2999.pt` 继续续训。

## 8. 续训

从已有检查点接着训练，只需传 `--checkpoint`，不需要额外开关：

- `--checkpoint latest`：在 `logs/rsl_rl/g1_velocity/` 下按 `run.json` 的创建时间找最新一次同任务、同学习库的运行，取其中迭代号最大的检查点。
- `--checkpoint <绝对路径>`：直接加载指定检查点文件。

对应第 5 节表里的第 11 步，续训加载检查点时会恢复两个网络的参数、优化器状态和迭代号，有三点需要注意：

- **写进新目录**：生成新的时间戳目录，不改动原运行目录。
- **迭代号接着数**：从 `model_2999.pt` 再训 7000 次，迭代号从 2999 数到 9998，最终保存为 `model_9998.pt`。
- **环境从头开始**：检查点只存网络与优化器状态；环境是新构造的，课程速度范围和地形等级都会回到初值。

本机接着第 7 节的 `model_2999.pt` 再训 7000 次：

```bash
CUDA_VISIBLE_DEVICES=0 bash projects/g1_locomotion/scripts/train.sh --max_iterations 7000 --run_name resume \
  --checkpoint /…/projects/g1_locomotion/logs/rsl_rl/g1_velocity/2026-11-20_01-57-20_ch17/model_2999.pt
```

新运行目录是 `logs/rsl_rl/g1_velocity/2026-11-20_09-47-33_resume/`，耗时约 5.6 h（两次合计 10000 次迭代，约 9.3 h）。把两次训练的曲线接在一起，从上到下看三条曲线：

![两次训练的日志曲线：回合长度、速度课程和水平速度误差](images/17-01-训练曲线.svg)

- **回合长度（上图）**：续训第一轮掉回 `13` 步，并非重新摔倒——重建环境后 `init_at_random_ep_len` 再次打散步数计数，首轮 24 步里只有刚好触发超时的短回合被计入。策略参数已恢复，100 次迭代内便回升到 900 步以上。
- **速度课程（中图）**：环境重建后，前进速度上界重新回到 `0.1 m/s`。但策略已经有了基础，课程升得很快：第 3207 次迭代就追平之前的 `0.4 m/s`，第 4291 次扩到上限 `1.0 m/s`。
- **水平速度误差（下图）**：曲线对应日志项 `Metrics/base_velocity/error_vel_xy`，即水平速度的平均跟踪误差。课程扩大阶段，目标速度越来越大，误差也跟着升到 `0.3 m/s` 左右；课程扩到上限、任务难度固定下来后，误差一路下降，训练结束时降到约 `0.14 m/s`。

课程扩满后速度误差仍在下降，说明训练整体在向好收敛。但训练日志混着随机命令、推扰和探索噪声，仅凭曲线仍无法确认机器人实际走得稳不稳、跟得准不准，需要通过专门的策略演示和固定条件评估来检验。

## 官方参考

- [Isaac Lab v3.0.0 强化学习训练：RSL-RL](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/overview/reinforcement-learning/rl_existing_scripts.html)
- [Isaac Lab v3.0.0 强化学习库封装：isaaclab_rl](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab_rl/isaaclab_rl.html)
