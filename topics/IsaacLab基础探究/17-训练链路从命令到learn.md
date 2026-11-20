# 训练链路：从命令到 learn

![第 17 章封面：训练链路：从命令到 learn](images/17-00-封面.svg)

第 16 章讲了训练循环 `learn` 里一次迭代做什么。可是从敲下训练命令，到 `learn` 开始第一次迭代，中间经过了哪些程序、各做了什么？日志、检查点为什么出现在工程目录下？续训时又从哪里接着来？本章回答：一条训练命令按下之后，到 `learn` 循环开始，每一步由谁执行？

讲解对象是 [scripts/train.sh](../../projects/g1_locomotion/scripts/train.sh)、[scripts/train.py](../../projects/g1_locomotion/scripts/train.py)，以及它们调用的官方训练入口 `run_train_cli`。第 1 节先跑一次短训练；第 2—5 节沿调用顺序逐层往下看；第 6 节看输出目录；第 7 节讲续训。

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

由此带来一个要求：`--checkpoint` 如果写相对路径，会按工程根目录解析，而不是按你启动命令的目录。所以要么写绝对路径，要么用第 7 节的 `latest`。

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
| `run.json` | 第 7 节的 `latest` 靠它找到同一任务、同一学习库的运行 |
| 事件文件 | 用 `tensorboard --logdir projects/g1_locomotion/logs/rsl_rl/g1_velocity` 查看各项日志曲线 |

这些文件都被 `.gitignore` 排除，不提交到仓库。把检查点拷到别处时，要连同同目录的 `params/` 和 `run.json` 一起拷：`latest` 靠 `run.json` 找运行，本工程的评估脚本按 `params/` 核对检查点与当前配置是否一致。

## 7. 续训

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
- **迭代号接着数。** 从第 300 次迭代的检查点续训 100 次，循环从 300 跑到 399，保存的文件名也接着编号。
- **环境从头开始。** 检查点里只有学习这一侧的状态。环境是新构造的，课程扩大的速度范围、地形等级都回到初值。

## 官方参考

- [Isaac Lab v3.0.0 强化学习训练：RSL-RL](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/overview/reinforcement-learning/rl_existing_scripts.html)
- [Isaac Lab v3.0.0 强化学习库封装：isaaclab_rl](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab_rl/isaaclab_rl.html)
