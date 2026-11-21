# 训练链路：从命令到 learn

![第 17 章封面：训练链路：从命令到 learn](images/17-00-封面.svg)

第 16 章讲了训练循环 `learn` 里一次迭代做什么。可是从敲下训练命令，到 `learn` 开始第一次迭代，中间经过了哪些程序、各做了什么？日志、检查点为什么出现在工程目录下？正式训练要多久，训练曲线怎么读？续训时又从哪里接着来？本章回答：一条训练命令按下之后，到 `learn` 循环开始，每一步由谁执行？

讲解对象是 [scripts/train.sh](../../projects/g1_locomotion/scripts/train.sh)、[scripts/train.py](../../projects/g1_locomotion/scripts/train.py)，以及它们调用的官方训练入口 `run_train_cli`。第 1 节先跑一次短训练；第 2—5 节沿调用顺序逐层往下看；第 6 节看输出目录；第 7 节跑一次正式训练并读日志曲线；第 8 节讲续训，并接着第 7 节训练到策略学会走路。

## 1. 先跑一次短训练

先用很小的规模跑通整条链路：32 个并行环境，训练 3 次迭代，运行名取 `smoke`。

```bash
CUDA_VISIBLE_DEVICES=7 bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke
```

`train.sh` 不需要先激活环境，第 2 节说明原因。输出里先是任务和仿真的启动信息，然后是日志目录：

```text
[INFO] Logging experiment in directory: /…/isaaclab_ws/projects/g1_locomotion/logs/rsl_rl/g1_velocity
Exact experiment name requested from command line: 2026-11-19_12-42-19
```

接着是第 8 章讲过的环境构造信息，然后每次迭代打印一段第 16 章讲过的训练日志，共 3 段，最后一行 `Training time: …` 表示训练正常结束。运行目录是 `logs/rsl_rl/g1_velocity/2026-11-19_12-42-19_smoke/`，里面有两个检查点 `model_0.pt` 和 `model_2.pt`，内容见第 6 节。

这次运行只能说明管线通了：环境能构造，策略能输出动作，PPO 能更新，检查点能保存。3 次迭代不可能学会走路，`Mean reward` 是负的，回合平均只有四十多步。

管线跑通了，再看这条链路由哪几层组成、为什么这样分。一次训练要做的事可以分成三类：准备进程的运行环境（用哪张 GPU、接受软件许可、用哪个 Python）；让输出落在工程目录里；真正的训练逻辑（解析配置、构造环境、创建运行器、调用 `learn`）。前两类是本工程的需求，由本例写的两个小脚本负责；第三类所有任务都一样，由 Isaac Lab 官方入口负责，本例不重写：

```text
train.sh          本例：选 GPU、接受许可、填默认参数、用工程的 Python 启动
  └─ train.py     本例：切换工作目录，调用官方入口
      └─ run_train_cli                 官方：按 --rl_library 选学习库
          └─ RSL-RL 训练后端           官方：配置、环境、包装器、运行器
              └─ OnPolicyRunner.learn  RSL-RL：第 16 章的训练循环
```

第 2—5 节从上往下逐层看。

## 2. 第一层：`train.sh`

[scripts/train.sh](../../projects/g1_locomotion/scripts/train.sh) 是本例写的 shell 脚本，放在工程的 `projects/g1_locomotion/scripts/` 下，是训练的命令入口：它准备运行环境并填好默认参数，再交给同目录的 `train.py`。主体如下：

```bash
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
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
| 选 GPU | 没设置 `CUDA_VISIBLE_DEVICES` 时默认用物理 7 号卡。进程里只看得见这一张卡，所以它的编号是 `cuda:0`，`--device cuda:0` 就是它；换卡时在命令前写 `CUDA_VISIBLE_DEVICES=6` |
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

由此带来一个要求：`--checkpoint` 如果写相对路径，会按工程根目录解析，而不是按你启动命令的目录。所以要么写绝对路径，要么用第 8 节的 `latest`。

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
| 9 | 包装环境 | `RslRlVecEnvWrapper` |
| 10 | 创建运行器 | `OnPolicyRunner`，按算法配置建两个网络和 PPO |
| 11 | 加载检查点 | 只在续训时 |
| 12 | 保存配置快照 | `params/env.yaml`、`params/agent.yaml` |
| 13 | `runner.learn(max_iterations, init_at_random_ep_len)` | 第 16 章的训练循环 |

第 9 步的包装器 `RslRlVecEnvWrapper` 来自 Isaac Lab 的 `isaaclab_rl.rsl_rl`，是环境和学习库之间的转换层。Isaac Lab 的环境按 Gymnasium 的约定返回五项，RSL-RL 要的格式不同，包装器负责换算：

| 包装器做什么 | 原因 |
| --- | --- |
| 创建时调用一次 `env.reset()` | RSL-RL 的运行器不调用 `reset`；这就是第 8 章说的“构造后先 reset 一次” |
| 把观测各组打包成一个按组名索引的字典 | 运行器再按第 16 章的 `obs_groups` 分给两个网络 |
| 按 `clip_actions` 裁剪动作 | 本例为 `None`，不裁剪 |
| 把失败终止和超时截断合并成一个 `dones` | RSL-RL 只用一个结束标记 |
| 把超时截断另放进 `extras["time_outs"]` | 让 PPO 能按第 16 章的方式补上超时那一步的未来价值 |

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
| `params/` | 训练开始时的完整配置，包括命令行覆盖后的值，例如 `agent.yaml` 里的 `max_iterations: 3`、`run_name: smoke`。它是开始时的快照：第 15 章的课程在训练中扩大的速度范围不会写回这里 |
| `run.json` | 第 8 节的 `latest` 靠它找到同一任务、同一学习库的运行 |
| 事件文件 | 用 `tensorboard --logdir projects/g1_locomotion/logs/rsl_rl/g1_velocity` 查看各项日志曲线 |

这些文件都被 `.gitignore` 排除，不提交到仓库。把检查点拷到别处时，要连同同目录的 `params/` 和 `run.json` 一起拷：`latest` 靠 `run.json` 找运行，本工程的评估脚本按 `params/` 核对检查点与当前配置是否一致。

## 7. 正式训练与读曲线

第 1 节的 3 次迭代只能检查管线。正式训练用 `train.sh` 的默认规模：4096 个环境。默认的 50000 次迭代在一张 RTX 3090 上要跑好几天，本机先训练 3000 次，看看效果：

```bash
CUDA_VISIBLE_DEVICES=6 bash projects/g1_locomotion/scripts/train.sh --max_iterations 3000 --run_name ch17
```

运行目录是 `logs/rsl_rl/g1_velocity/2026-11-20_01-57-20_ch17/`，用时约 3.7 h（13173 s）。每次迭代的日志项都写进了事件文件，用 TensorBoard 看曲线，比翻终端输出方便：

```bash
tensorboard --logdir projects/g1_locomotion/logs/rsl_rl/g1_velocity
```

几个关键日志项在不同迭代的值：

| 迭代 | `Mean episode length` | `Episode_Termination/timeout` | `Curriculum/velocity` | `Mean reward` |
| --- | --- | --- | --- | --- |
| 0 | 13 | 0.01 | 0.1 | −0.98 |
| 1000 | 463 | 0.07 | 0.1 | 7.05 |
| 2000 | 792 | 0.56 | 0.3 | 19.81 |
| 2999 | 848 | 0.64 | 0.4 | 23.99 |

**回合变长，说明摔得少了。** 回合上限是 1000 个环境步，即 20 s。第 14 章讲过，`Episode_Termination/timeout` 是以超时结束的回合所占的比例。它从 0.01 升到 0.64，说明大部分回合已经能撑满 20 s，不再中途倒下。

**课程扩大，说明跟踪成绩过了门槛。** 第 15 章的速度课程在跟踪成绩超过 0.8 时扩大命令范围。前 1666 次迭代，前进速度的上界一直是 0.1；之后扩大了三次，第 2208 次到 0.4，此后到训练结束没有再变。

**但这些曲线说明不了它会走。** 第 13 章讲过，跟踪奖励是 exp(−e / 0.5²)，e 是速度误差的平方和。命令很小时，站着不动的误差也很小，成绩照样高。按课程当时的范围均匀采样命令，可以算出“完全站着不动”能拿到的平均跟踪成绩：

| 前进速度上界（m/s） | 0.1 | 0.2 | 0.3 | 0.4 |
| --- | --- | --- | --- | --- |
| 站着不动的跟踪成绩 | 0.97 | 0.90 | 0.80 | 0.73 |

上界到 0.3 之前，站着不动的成绩都在门槛 0.8 附近或以上，课程照样会扩大。到了 0.4，站着就不够了，课程在这里停了近 800 次迭代。

要知道它到底会不会走，得在固定条件下实测。用工程的评估脚本 `scripts/evaluate.py` 测 `model_2999.pt`：命令固定为前进 0.5 m/s，关掉推扰和随机化，4 个环境各跑 5 个回合。20 个回合都撑满了 20 s，水平速度误差却是 0.50 m/s，等于命令本身。机器人站得很稳，但没有向前走。

3000 次迭代还不够，需要接着训练。

## 8. 续训

从已有的检查点接着训练，给 `--checkpoint` 即可，不需要另外的开关：

```bash
bash projects/g1_locomotion/scripts/train.sh --checkpoint latest --max_iterations 100
```

| `--checkpoint` 的写法 | 找哪个检查点 |
| --- | --- |
| `latest` | 在 `logs/rsl_rl/g1_velocity/` 下，按 `run.json` 的创建时间找最新的一次同任务、同学习库的运行，取其中迭代号最大的检查点 |
| 绝对路径 | 就用这个文件 |

续训时第 11 步加载检查点：两个网络的参数、优化器状态和迭代号都恢复。有三点要知道：

- **写进新目录。** 续训是一次新的运行，有新的时间戳目录，原来的运行目录不会被改动。
- **迭代号接着数。** 从 `model_2999.pt` 续训 7000 次，循环从 2999 跑到 9998，保存的文件名也接着编号，最后一个是 `model_9998.pt`。
- **环境从头开始。** 检查点里只有学习这一侧的状态。环境是新构造的，课程扩大的速度范围、地形等级都回到初值。

本机就是这样接着第 7 节训练的，再训 7000 次：

```bash
CUDA_VISIBLE_DEVICES=6 bash projects/g1_locomotion/scripts/train.sh --max_iterations 7000 --run_name resume \
  --checkpoint /…/projects/g1_locomotion/logs/rsl_rl/g1_velocity/2026-11-20_01-57-20_ch17/model_2999.pt
```

新的运行目录是 `logs/rsl_rl/g1_velocity/2026-11-20_09-47-33_resume/`，用时约 5.6 h（20100 s）。两次合计 10000 次迭代，约 9.3 h。下图把两次训练的曲线接在一起：

![两次训练的日志曲线：回合长度、速度课程和水平速度误差](images/17-02-训练曲线.svg)

**续训开头的下跌是环境重新开始。** 续训的第一次迭代，回合长度和第 0 次迭代一样是 13 步：这次迭代每个环境只推进了 24 步，期间结束的只有很短的回合。网络本身已经会站，所以回合长度在 100 次迭代内回到 900 步以上。课程也回到 0.1，这正是上面说的“环境从头开始”。

**课程很快扩到上限。** 前进速度的上界在第 3207 次回到 0.4，然后继续扩大，第 4291 次到上限 1.0。

**速度误差先升后降。** 课程扩大时，命令变大，`Metrics/base_velocity/error_vel_xy` 跟着升到 0.3 左右。范围到上限以后，命令不再变难，误差开始下降，训练结束时约 0.14 m/s。范围固定后误差还在下降，说明跟踪确实在变好。

用同样的固定命令实测各个检查点：

| 检查点 | 水平速度误差（命令 0.5 m/s） | 失败比例 | 状态 |
| --- | --- | --- | --- |
| `model_3500.pt` | 0.50 m/s | 0 | 站着不走 |
| `model_4000.pt` | 0.50 m/s | 0 | 站着不走 |
| `model_4500.pt` | 0.10 m/s | 0 | 开始走 |
| `model_5000.pt` | 0.05 m/s | 0 | 会走 |
| `model_7000.pt` | 0.07 m/s | 0 | 会走 |
| `model_9998.pt` | 0.06 m/s | 0 | 会走 |

到第 4000 次迭代，回合已经全部撑满 20 s，`Mean reward` 是 38.6，离最后的 43 不远，它却仍然站着不走。会走出现在第 4500 次前后：课程已经扩到上限，速度误差开始下降。所以只看回合长度和奖励，判断不了策略学会了没有。要下结论，得在固定条件下测量。

## 官方参考

- [Isaac Lab v3.0.0 强化学习训练：RSL-RL](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/overview/reinforcement-learning/rl_existing_scripts.html)
- [Isaac Lab v3.0.0 强化学习库封装：isaaclab_rl](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab_rl/isaaclab_rl.html)
