# 训练链路：从命令到 learn

第 14 章读完了学习侧的配置：`G1PPORunnerCfg` 声明了每轮采多少数据、两个网络长什么样、PPO 按什么参数更新。但配置仍只是清单——谁去读它、谁把网络和优化器真正构造出来、训练循环由谁持有，配置文件里一概没有。第 7 章讲过另一半：任务 ID 怎样变成环境对象、每个环境步内部按什么顺序执行。本章把两半接起来，补上中间缺失的一段。

核心问题一句话：在终端敲下一条训练命令之后，到 RSL-RL 的 `OnPolicyRunner.learn()` 循环开始转动，中间每一站由谁执行、各做什么？训练结束后磁盘上多了什么？续训时又从哪里恢复？答案分五站：`train.sh` 设 GPU 与许可、`train.py` 切换工作目录、官方入口分发后端、后端按三个阶段搭起训练、`learn` 循环反复采样与更新。本章是运行章：第 7 节实际跑一次 32 个并行环境、3 轮的短训练，用实际输出和日志目录验证这条链。

导读：第 1 节先把五站画成一张总图，立住三个最容易想错的事实；第 2、3 节讲工程自己的两个入口文件；第 4、5 节沿官方源码讲入口分发和后端三阶段，命令行参数在哪里覆盖配置、日志目录怎样定名；第 6 节拆 `learn` 循环内部；第 7 节运行短训练并逐行解读输出与产物；第 8 节讲断点续训。练习和完成标准在最后。

三点说明。下文的工程路径省略前缀 `projects/g1_locomotion/`，从工程根目录写起；官方代码摘自本地 Isaac Lab v3.0.0 源码的 `isaaclab_rl` 包和本机安装的 RSL-RL 5.5.1，摘录用 `...` 略去与当前机制无关的行，保留的语句严格按源码顺序排列；第 7 节的命令与输出在本机实际执行，正文里的运行目录路径是本机样例，读者自己跑会得到不同的时间戳。

## 1. 全貌：五站一张图

```mermaid
flowchart TD
    SH["train.sh<br/>设 CUDA_VISIBLE_DEVICES 与 OMNI_KIT_ACCEPT_EULA<br/>带默认参数，末尾参数可覆盖"] --> PY["train.py<br/>chdir 到工程根，调用 run_train_cli()"]
    PY --> DI["run_train_cli（官方入口分发）<br/>导入 entry points 注册的外部任务<br/>按 --rl_library 选后端模块"]
    DI --> BE
    subgraph BE["train_rsl_rl 后端（三个阶段）"]
        B0["解析任务配置<br/>两个字符串入口实例化 env_cfg 与 agent_cfg"] --> B1["[1/3] 启动仿真运行时"]
        B1 --> B2["命令行覆盖写回配置<br/>定日志目录名，写 run.json"]
        B2 --> B3["[2/3] gym.make 创建环境<br/>（第 7 章的构造链）"]
        B3 --> B4["[3/3] RslRlVecEnvWrapper 包装<br/>创建 OnPolicyRunner，dump 配置"]
    end
    B4 --> LR
    subgraph LR["OnPolicyRunner.learn 循环（每轮迭代）"]
        L1["采样：每个环境 24 步<br/>act → env.step → 存转移"] --> L2["compute_returns：算回报与优势"]
        L2 --> L3["update：20 次梯度更新"]
        L3 --> L4["打印与写 TensorBoard<br/>按 save_interval 存 model_N.pt"]
        L4 -->|下一轮| L1
    end
```

先立住三个事实，后面各节逐一验证。

**日志目录按"当前工作目录"解析。**后端拼日志根目录用的是相对路径 `logs/rsl_rl/<experiment_name>`，再取绝对路径。不先切换目录，日志就会落在启动命令所在的目录。第 3 节讲 `train.py` 为什么、怎样切。

**命令行覆盖发生在配置实例化之后、环境创建之前。**先按第 4 章的字符串入口实例化 `G1VelocityEnvCfg` 和 `G1PPORunnerCfg`，再把 `--num_envs`、`--max_iterations` 等值写回这两个对象，然后才用它们创建环境与 runner。所以配置文件里的值是"默认"，命令行的值最终生效——但覆盖的只有被点名的字段，其余仍按配置文件走。

**训练不改变环境的执行方式。**`learn` 循环里每个环境步调用的就是第 7 章那条步序：动作处理、4 个物理步、终止、奖励、重置、命令、观测，一样不少、顺序不变。训练入口没有另一套物理循环，它只是在循环外面包了采样、回报计算和网络更新。

## 2. 第一站 train.sh：选 GPU、接受许可、带默认参数

先看工程侧的两个入口文件，它们都很短。`scripts/train.sh` 全文：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 运行本脚本前先激活 isaaclab-3.0 环境；本脚本只定位入口，不负责激活环境。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 默认使用正式训练配置；末尾参数直接交给官方 CLI，可覆盖下面的选项。
exec python "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --viz none \
    "$@"
```

三件事按顺序说。**选 GPU**：`CUDA_VISIBLE_DEVICES` 只在外层没设时才默认 7，先设过就沿用——想换卡时在命令前面临时指定即可，例如 `CUDA_VISIBLE_DEVICES=6 bash projects/g1_locomotion/scripts/train.sh`。这个变量让进程只看得见物理 7 号卡，进程内部它就是 0 号卡，所以 `--device` 固定写 `cuda:0`；两者合起来才是完整的设备选择。

**接受许可**：`OMNI_KIT_ACCEPT_EULA=yes` 表示接受 NVIDIA 软件许可。不设它，Isaac Sim 启动时会停下来等交互确认，无人值守的服务器训练会被卡住；脚本提前设好，启动就不再询问。

**带默认参数**：`exec` 让 shell 进程直接被 Python 替换，不残留一层 shell；传给 `train.py` 的参数就是脚本的默认值加上 `"$@"`——命令末尾追加的参数原样接在后面。同名选项后出现的值在参数解析时胜出，所以 `--num_envs 32` 追加在末尾就覆盖了前面的 4096。这套默认值是本工程为正式训练选的，不是官方 CLI 的缺省：

| 选项 | 脚本默认值 | 含义 |
| --- | --- | --- |
| `--rl_library` | `rsl_rl` | 学习库，决定走官方入口的哪个后端 |
| `--task` | `G1Locomotion-Velocity-Flat-G1` | 已注册的任务 ID |
| `--device` | `cuda:0` | 进程内的计算设备；物理卡由 `CUDA_VISIBLE_DEVICES` 决定 |
| `--num_envs` | `4096` | 并行环境数量 |
| `--max_iterations` | `50000` | 采样加更新的轮数（第 14 章讲过一轮的含义） |
| `--viz` | `none` | 关闭全部查看器；正式训练不需要画面 |

## 3. 第二站 train.py：切到工程根再交棒

`scripts/train.py` 全文：

```python
"""官方训练入口：按任务配置创建环境与算法，采样并更新策略；通过--task选择任务。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_train_cli

if __name__ == "__main__":
    # 让官方日志归属工程；--checkpoint使用绝对路径。
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_train_cli())
```

只有两个动作。`os.chdir(Path(__file__).resolve().parents[1])` 把当前工作目录切到 `train.py` 所在目录的上一级，即工程根 `projects/g1_locomotion/`。后端随后用相对路径 `logs/rsl_rl/g1_velocity` 拼日志根目录并取绝对路径，`chdir` 保证了它展开后在工程内——第 7 节运行时打印的绝对路径可以直接验证这一点。不切目录会怎样？从工作区根直接运行官方命令，日志就会落到工作区根下的 `logs/`，与工程分离。

`raise SystemExit(run_train_cli())` 把官方入口的返回值作为进程退出码传出：0 表示正常结束，非 0 表示命令行错误或训练异常中断。这个文件不做任何训练逻辑，它的职责只有定位日志归属和转发调用——官方入口能做的事，工程不另写一套。

## 4. 第三站：run_train_cli 按参数分发后端

`run_train_cli` 是 Isaac Lab 官方统一训练入口，定义在 `isaaclab_rl` 包的 `entrypoints/dispatch.py`。`train.py` 调它，命令行的 `isaaclab train` 命令最终也走到它，两个入口到这里是同一条路。它本体只有一行，转发给 `run_cli("train", argv)`；`run_cli` 做三件事（摘录）：

```python
load_external_tasks()
...
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--rl_library", choices=sorted(backends))
selected, backend_argv = parser.parse_known_args(argv)
...
status = _run_backend(backends[library], backend_argv)
```

**导入外部任务**：`load_external_tasks()` 遍历 `isaaclab.tasks` entry points 并逐个导入。第 4 章讲过，本工程在 `pyproject.toml` 里注册了这个 entry point，指向 `g1_locomotion.tasks`；导入触发任务包里的 `gym.register`，`G1Locomotion-Velocity-Flat-G1` 由此进入 Gym 注册表。没有这一步，后面按任务 ID 查配置会直接报"任务不存在"——注册靠的是安装过的包和这里的导入，不是路径扫描。

**选后端**：`--rl_library` 从预置的对照表里选出后端模块（`rsl_rl` 对应 `train_rsl_rl`），其余参数原样传给它。`_run_backend` 导入该模块并调用其 `run(argv)`。工程选 RSL-RL，下面第五站就在这个模块里。

## 5. 第四站：后端按三个阶段搭起训练

`train_rsl_rl.py` 的 `run()` 先解析全部命令行参数，再进入主流程 `_run()`。它用一个带三个阶段提示的启动画面组织输出，启动时终端里的 `[1/3]`、`[2/3]`、`[3/3]` 就来自这里。按实际顺序拆开讲。

### 5.1 阶段之前：两个字符串入口被实例化

进第一个阶段前，后端调用 `resolve_task_config(args_cli.task, args_cli.agent)` 解析任务配置。它按任务 ID 查 Gym 注册表，找到第 4 章讲过的两个字符串入口，导入并实例化，终端最先打印的就是这两行：

```text
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg
```

此时手里是两个配置对象：环境配置 `G1VelocityEnvCfg` 和算法配置 `G1PPORunnerCfg`，内容即第 6 章到第 14 章逐个读过的那些字段。紧接着打印的启动摘要框（Task、Workflow、RL library、Device、Environments 各行）读的是命令行与配置的当前值，纯展示，不执行任何操作。命令行里没被 argparse 认领的 `env.某路径=某值` 形式参数会交给 Hydra 写进配置树，属于更细粒度的覆盖，本例用不到。

### 5.2 [1/3] 启动仿真运行时

`launch_simulation(env_cfg, args_cli)` 启动 Isaac Sim 运行时：加载 Kit 扩展、初始化物理与渲染后端。它以上下文管理器的方式使用——训练结束或中途退出时自动清理，不留驻后台进程。启动过程中 Warp 会打印设备清单，本机的一次运行显示 `"cuda:0" : "NVIDIA GeForce RTX 3090" (24 GiB, sm_86, ...)`，确认进程确实落在选定的物理卡上。

### 5.3 覆盖配置、定名日志目录

运行时启动后、创建环境前，是一段决定"本次训练到底用什么值"的代码（摘自 `_run`，顺序即源码顺序）：

```python
agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
apply_env_overrides(args_cli, env_cfg)
validate_distributed_device(args_cli)
if args_cli.max_iterations is not None:
    agent_cfg.max_iterations = args_cli.max_iterations
...
env_cfg.seed = agent_cfg.seed

log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
print(f"[INFO] Logging experiment in directory: {log_root_path}")
run_name = args_cli.run_timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
print(f"Exact experiment name requested from command line: {run_name}")
if agent_cfg.run_name:
    run_name += f"_{agent_cfg.run_name}"
log_dir = os.path.join(log_root_path, run_name)
...
if rank in (None, 0):
    write_run_manifest(log_dir, library="rsl_rl", task=args_cli.task, metadata={"agent": args_cli.agent})
```

覆盖分两路写回。`update_rsl_rl_cfg` 改算法配置：`--seed`、`--experiment_name`、`--run_name`、`--logger`、`--checkpoint` 各自写进 `agent_cfg` 的对应字段，没传就保持配置文件的值。`apply_env_overrides` 改环境配置：`--num_envs` 写 `env_cfg.scene.num_envs`，`--device` 写 `env_cfg.sim.device`。`--max_iterations` 单独一行赋给 `agent_cfg.max_iterations`。最后 `env_cfg.seed = agent_cfg.seed` 把种子统一到环境侧——短训练没传 `--seed`，两边都是配置里的 42。汇总成表：

| 命令行选项 | 写入的配置字段 | 不传时的值 |
| --- | --- | --- |
| `--num_envs` | `env_cfg.scene.num_envs` | 配置文件值（4096） |
| `--device` | `env_cfg.sim.device` | 配置文件值 |
| `--max_iterations` | `agent_cfg.max_iterations` | 配置文件值（50000） |
| `--seed` | `agent_cfg.seed`，并同步到 `env_cfg.seed` | 42 |
| `--experiment_name` | `agent_cfg.experiment_name` | `g1_velocity` |
| `--run_name` | `agent_cfg.run_name` | 未设置，目录名不带后缀 |
| `--logger` | `agent_cfg.logger` | `tensorboard` |
| `--checkpoint` | `agent_cfg.load_checkpoint`，并触发第 8 节的加载 | 不设置，从头训练 |

日志目录的名字也在这段定下：根目录是当前工作目录下的 `logs/rsl_rl/<experiment_name>`（`chdir` 保证了它在工程内），运行目录名是启动时间戳，追加了 `--run_name` 就接在时间戳后面。`write_run_manifest` 在运行目录里写下 `run.json`，内容是版本号、学习库、任务 ID、创建时间和 agent 入口名——它是第 8 节 `--checkpoint latest` 查找检查点的依据。

### 5.4 [2/3] 创建环境

`create_isaaclab_env` 在默认的 torch 前端下就是 `gym.make(task, cfg=env_cfg)`：用覆盖后的环境配置构造 `ManagerBasedRLEnv`，构造阶段场景、各管理器、startup 事件的创建顺序全部如第 7 章所述，本章不重复。终端在这段打印 `Base environment` 信息（设备、种子、物理步长 0.005、环境步长 0.02）和 `Scene manager` 的场景摘要。环境通过一个清理回调注册进退出栈，训练结束或异常退出时自动关闭。

### 5.5 [3/3] 包装环境、创建 runner、落盘配置

算法库不能直接使用 Gym 接口的环境，先包一层。`RslRlVecEnvWrapper` 来自 Isaac Lab 的 `isaaclab_rl` 包，构造时（摘录）：

```python
self.num_envs = self.unwrapped.num_envs
self.device = self.unwrapped.device
self.max_episode_length = self.unwrapped.max_episode_length
...
if hasattr(self.unwrapped, "action_manager"):
    self.num_actions = self.unwrapped.action_manager.total_action_dim
...
self._modify_action_space()
...
# reset at the start since the RSL-RL runner does not call reset
self.env.reset()
```

它把环境规模参数（环境数、设备、最大回合步数、动作维数）抄到自己身上，让 RSL-RL 不必理解 Isaac Lab 的接口；`clip_actions` 配置非空时还会在 `step` 里对动作做 clamp，本工程是 `None`，动作原样转交（第 14 章第 5 节区分过它与损失裁剪）。最后那句注释值得注意：**runner 从不调用 `reset`**，所以包装器构造时先把全部环境重置一遍，拿到合法的初始状态——这就是第 7 章"首次重置"在训练链路里的实际触发点。`step` 里还有两处翻译：把 `terminated | truncated` 合并成 RSL-RL 认识的 `dones`（两类结束都算回合边界），并把超时标志放进 `extras["time_outs"]` 传给算法——第 14 章讲超时补值时用的就是这份标志。

包装完就建 runner：`create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)` 内部按配置的类名构造（摘自 `isaaclab_rl/rsl_rl/utils.py`）：

```python
if agent_cfg.class_name == "OnPolicyRunner":
    return OnPolicyRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
```

`to_dict` 把配置类转成 RSL-RL 要的字典形式。`OnPolicyRunner` 的构造函数向环境要一份当前观测（据此确定网络的输入宽度），创建 PPO 算法对象——网络、优化器、动作分布都在这一刻真正构造——再创建写 TensorBoard 的 Logger。终端在这段打印 `Resolved observation sets`（actor 接 `policy` 组、critic 接 `critic` 组，第 14 章第 3 节的 `obs_groups` 在此生效）和两个网络的结构。

随后三件收尾：`runner.add_git_repo_to_log(__file__)` 把 IsaacLab 仓库的本地改动存成运行目录里的 `git/IsaacLab.diff`；传了 `--checkpoint` 就调 `runner.load` 恢复训练状态（第 8 节展开）；`dump_train_configs` 把覆盖后的最终环境与算法配置分别写成 `params/env.yaml` 和 `params/agent.yaml`——第 7 节运行后可以直接查这两个文件，核对 32 个环境、3 轮这些值有没有真的生效。

## 6. 第五站：learn 循环——采样、算回报、更新、保存

前四站都是一次性铺垫，真正反复执行的是 `OnPolicyRunner.learn`（摘自本机 RSL-RL 5.5.1，`...` 略去分布式同步等分支；本工程未启用 RND，`intrinsic_rewards` 恒为 `None`）：

```python
def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    if init_at_random_ep_len:
        self.env.episode_length_buf = torch.randint_like(
            self.env.episode_length_buf, high=int(self.env.max_episode_length)
        )
    ...
    obs = self.env.get_observations().to(self.device)
    self.alg.train_mode()
    ...
    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations
    for it in range(start_it, total_it):
        start = time.time()
        # Rollout
        with torch.inference_mode():
            for _ in range(self.cfg["num_steps_per_env"]):
                # Sample actions
                actions = self.alg.act(obs)
                # Step the environment
                obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                ...
                # Process the step
                self.alg.process_env_step(obs, rewards, dones, extras)
                # Extract intrinsic rewards if RND is used (only for logging)
                intrinsic_rewards = self.alg.intrinsic_rewards if self.cfg["algorithm"].get("rnd_cfg") else None
                # Book keeping
                self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)
        ...
            # Compute returns
            self.alg.compute_returns(obs)

        # Update policy
        loss_dict = self.alg.update()
        ...
        # Log information
        self.logger.log(...)
        # Save model
        if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
            self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

    # Save the final model after training and stop the logging writer
    if self.logger.writer is not None:
        self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
        self.logger.stop_logging_writer()
```

循环体逐段说清。**采样段**包在 `torch.inference_mode()` 里——网络只前向、不记梯度，梯度留给更新段。每个环境步：`alg.act(obs)` 用当前观测算动作分布的均值、再从高斯分布**采样**出 29 维原始动作（第 14 章第 4 节的标准差参数此时起作用）；`env.step` 走包装器进第 7 章的步序；`process_env_step` 把观测、动作、奖励、结束标志存进算法的转移缓冲；`process_env_step`（Logger 的同名方法）累计回合奖励与长度，环境结束时把完整回合的统计收进缓冲。一轮迭代重复 `num_steps_per_env`（本例 24）次。

**更新段**两步：`compute_returns(obs)` 用最后一份观测做 GAE 递推，算出每条转移的优势和价值回归目标（第 14 章第 5 节的 `gamma`、`lam` 在这里生效）；`update()` 把整批数据过 5 遍、分 4 个小批，共 20 次梯度更新，返回各项损失。**记账与保存**：`logger.log` 打印终端的迭代报告块并写 TensorBoard 事件文件；`it % save_interval == 0` 时保存 `model_<轮号>.pt`——本例 `save_interval=100`，只有第 0 轮命中一次。循环结束后再存一个以最后一轮编号命名的检查点，所以 3 轮短训练最终有两个文件：`model_0.pt` 和 `model_2.pt`。检查点里存的是 actor、critic 的网络参数和优化器状态，加上当前轮号——这决定了第 8 节续训能恢复什么。

官方后端在调用 `learn` 的外面还包了一句 `contextlib.suppress(KeyboardInterrupt)`：训练中按 Ctrl+C 不抛异常，而是跳出循环、走环境清理后退出；终端的 `Training time` 汇总行属于循环正常走完才打印的部分，中断退出时看不到它。

## 7. 运行：32 个并行环境、3 轮短训练

现在实际跑一遍这条链。目的只有一个：确认五站全部走通，并看清运行目录里落了什么。命令沿用工程惯例，先检查 GPU 负载（本机 8 张 RTX 3090，实跑时各卡空闲，用脚本默认的物理 7 号卡，进程内是 `cuda:0`），从工作区根目录执行：

```bash
conda activate isaaclab-3.0
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name tutorial_ch15
```

`--num_envs 32` 把并行环境压到 32 个，`--max_iterations 3` 只跑 3 轮，`--run_name tutorial_ch15` 给运行目录名追加可辨识的后缀。启动要花一段时间（加载运行时、创建场景），随后终端依次出现第 5 节讲过的各段，摘录关键行：

```text
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg
...
[1/3] Launching simulation
...
[INFO] Logging experiment in directory: /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/projects/g1_locomotion/logs/rsl_rl/g1_velocity
Exact experiment name requested from command line: 2026-11-15_11-04-04
[2/3] Creating environment
[INFO]: Base environment:
	Environment device    : cuda:0
	Environment seed      : 42
	Physics step-size     : 0.005
	Environment step-size : 0.02
...
[INFO]: Scene manager:  <class InteractiveScene>
	Number of environments: 32
...
[3/3] Preparing agent
--------------------------------------------------------------------------------
Resolved observation sets:
	 actor :  ['policy']
	 critic :  ['critic']
...
Storing git diff for 'IsaacLab' in: .../2026-11-15_11-04-04_tutorial_ch15/git/IsaacLab.diff
```

对照第 5 节逐行可读：两行 `Parsing configuration` 对应字符串入口的实例化；`Logging experiment` 打印的绝对路径落在工程内的 `logs/rsl_rl/g1_velocity/`，验证了 `train.py` 的 `chdir` 生效；`Base environment` 的种子 42、步长 0.005/0.02 来自配置；`Number of environments: 32` 说明覆盖写进了环境；`Resolved observation sets` 的两行就是 `obs_groups` 的接线结果，后面跟着 actor（480→512→256→128→29）和 critic（495→512→256→128→1）两个网络的结构打印。

训练循环的输出是三块迭代报告，摘第 1、2 轮的数字：

```text
                    Learning iteration 1/3
                            Run name: tutorial_ch15
                            Total steps: 1536
                       Collection time: 1.810s
                          Learning time: 0.331s
                    Mean value loss: 0.5377
                    Mean entropy loss: 41.1358
                    Mean reward: -4.37
                    Mean episode length: 42.60
                        Mean action std: 1.00
                    Curriculum/velocity: 0.1000
                    Metrics/success_rate: 0.5000
    Metrics/base_velocity/error_vel_xy: 0.2542
            Episode_Termination/tilt: 0.1667
...
                    Learning iteration 2/3
                            Total steps: 2304
                    Mean reward: -4.77
                    Mean episode length: 46.66
                        Mean action std: 1.00
                    Metrics/success_rate: 0.0000
    Metrics/base_velocity/error_vel_xy: 0.5389
            Episode_Termination/tilt: 0.9310

Training time: 6.53 seconds
```

这些数字值得逐项读懂，因为正式训练看的就是同一套指标。

**步数账**：`Total steps` 是所有并行环境的步数总和，第 0/1/2 轮末分别是 768、1536、2304——每轮增加 32 × 24 = 768，第 14 章的采样账在这里对上。`Mean episode length` 42.60、46.66 是已结束回合的平均步数，折合仿真时间不到 1 秒（42.6 × 0.02 ≈ 0.85 s）；`Episode_Termination/tilt` 是最近一个回合以倾斜终止（第 12 章的两个失败终止之一）的环境占比，从 0.17 升到 0.93。合起来是一致的图景：**初始策略接近随机，机器人平均不到 1 秒就摔倒**；`success_rate` 从 0.5 掉到 0、速度误差在增大，也是同一件事的不同侧面。`Mean reward` -4.37、-4.77 是已结束回合的总奖励平均，除以回合步数约每步 -0.1——19 项奖励里 14 项是惩罚（第 11 章），随机动作下惩罚压过得分，每步净奖励为负是合理量级。

**没动的量**：`Mean action std` 两轮都是 1.00——29 个可学习标准差经过 60 次梯度更新几乎没变，第 14 章第 4 节的 `init_std=1.0` 还停在初始值。`Mean entropy loss` 约 41.14 也可以直接验算：标准差为 1 的 29 维对角高斯，每维熵是 0.5 × ln(2πe) ≈ 1.419，29 维合计 ≈ 41.1，与打印值吻合。`Curriculum/velocity` 停在 0.1000（前向目标速度上界的初始档，第 13 章）：课程扩大范围要求全局步数（`common_step_counter`，每个环境步加一，与并行环境数无关）到 1000 的整数倍且成绩达标，3 轮累计 72 步根本没到第一个门槛。第 0 轮的报告块里没有 `Mean reward` 和 `Mean episode length` 两行——首轮 24 步内没有任何环境走完回合，回合统计从第 1 轮才开始出现；首轮即使出现回合分项，也还没有真实完成的回合可统计。

训练结束后看运行目录（路径为本机样例）：

```text
projects/g1_locomotion/logs/rsl_rl/g1_velocity/2026-11-15_11-04-04_tutorial_ch15/
├── model_0.pt                        # 第 0 轮命中 save_interval 存的检查点
├── model_2.pt                        # 训练结束保存的最终检查点
├── params/
│   ├── env.yaml                      # 覆盖后的环境配置快照（num_envs: 32、seed: 42）
│   └── agent.yaml                    # 覆盖后的算法配置快照（max_iterations: 3）
├── run.json                          # 运行元数据：库、任务 ID、创建时间
├── events.out.tfevents.*             # TensorBoard 事件文件，即终端报告块的数据源
└── git/
    └── IsaacLab.diff                 # 启动时 IsaacLab 仓库的本地改动快照
```

两个检查点的来历见第 6 节的保存规则；`params/` 里能直接查到 32 与 3，确认 CLI 覆盖真的落到了最终配置。`events.out.tfevents.*` 与终端报告是同一份数据的两个出口，用 TensorBoard 打开可按轮次画曲线。

最后划清这次运行证明了什么。五站链路——脚本设卡、切目录、解析配置、启动仿真、覆盖、创建环境、包装、建 runner、三轮"采样→回报→更新→保存"——全部走通，产物齐全。但 3 轮只有每个环境 72 个环境步、1.44 秒仿真时间，与正式训练的 50000 轮差四个数量级；奖励在降、机器人在摔，都是"还没学"的正常表现。**短训练只证明管线能跑，不证明学会了行走**——这 1.44 秒的仿真数据里没有任何证据支持后一个结论。

## 8. 断点续训：--checkpoint latest 与新的运行目录

训练中断或想接着上次的成果继续时，给 `train.sh` 追加 `--checkpoint`：

```bash
bash projects/g1_locomotion/scripts/train.sh --checkpoint latest --max_iterations 100 --run_name continued
```

不需要额外的 `--resume` 开关：传了 `--checkpoint`，第 5.5 节的 `runner.load` 就会执行。`latest` 的解析靠第 5.3 节写入的 `run.json`：入口在 `logs/rsl_rl/g1_velocity/` 下扫描带清单的运行目录，筛出版本、学习库、任务 ID 和 agent 入口都匹配的那些，按创建时间取最新，再在其中的 `model_*.pt` 里按编号自然排序取最大——也就是最近保存的检查点。也可以不走查找，直接传检查点的绝对路径。

加载恢复四样东西：actor 与 critic 的网络参数、优化器状态、当前学习率（随优化器状态一起恢复）和迭代轮号。轮号进 `learn` 的 `start_it`，循环从检查点的轮次继续——所以命令行的 `--max_iterations 100` 指**额外**再跑 100 轮，不是"跑到第 100 轮"。有一样东西不恢复：仿真环境。环境总是按当前配置重新创建，机器人状态从初始采样开始，不回到中断瞬间的姿态；因为策略的全部记忆都在网络参数里，环境状态丢了不影响学习连续性。同理，续训的输出写进一个**新的**时间戳运行目录，不追加进旧目录。

两个使用要点。其一，`latest` 依赖 `run.json` 找检查点，把一个 `.pt` 文件单独拷到别处它就找不到了——迁移检查点时应把整个运行目录连同 `params/` 和 `run.json` 一起带走，`params/` 里的配置快照也是核对"这份权重是用什么配置训的"的依据。其二，想保留网络但重置优化器与学习率（例如换用新的学习率做实验），追加 `--no-resume_optimizer_state`：网络参数和轮号照常恢复，优化器按当前配置新建。

## 9. 练习

1. 顺序：不看正文，写出从 `bash .../train.sh` 到 `learn` 循环开始之间的五站，每站一句话说清它做什么。
2. 覆盖：`--num_envs`、`--max_iterations`、`--device`、`--seed` 各写入哪个配置对象的哪个字段？哪个选项只改算法配置、不改环境配置？
3. 目录：不执行 `train.py` 的 `chdir`，从工作区根目录直接运行官方训练命令，日志会落在哪里？`run.json` 会跟着落在哪里？
4. 输出：短训练第 0 轮的报告为什么没有 `Mean reward` 行？`Total steps` 每轮增加多少，这个数由哪两个量相乘而来？
5. 检查点：3 轮短训练为什么产生 `model_0.pt` 和 `model_2.pt` 两个文件？跑满 50000 轮，最后一个周期性检查点与最终检查点的文件名分别是什么？
6. 续训：`--checkpoint latest` 靠哪个文件、按什么规则找到检查点？续训后 `--max_iterations 100` 从第几轮跑到第几轮？哪四样状态被恢复、哪样不被恢复？

## 10. 完成标准

- 能按顺序说清五站职责：shell 设 GPU 与许可并带默认参数；`train.py` 切到工程根再调官方入口；`run_train_cli` 导入 entry points 任务并按 `--rl_library` 分发后端；后端解析配置、覆盖、建环境、包装、建 runner；`learn` 循环采样、算回报、更新、保存。
- 能说清覆盖时机与归属：覆盖发生在配置实例化之后、环境创建之前；`--num_envs`/`--device` 写环境配置，`--max_iterations`/`--seed`/`--run_name`/`--checkpoint` 写算法配置，种子最终同步到环境。
- 能解释日志目录的构成：根目录相对当前工作目录解析（`chdir` 的作用），运行目录 = 时间戳[_run_name]，`params/` 存覆盖后的配置快照，`run.json` 供 `latest` 查找，`git/` 存框架改动。
- 能讲 `learn` 循环每轮的账目：24 步 × 32 环境的采样（inference 前向、动作从分布采样、环境步与第 7 章一致）、GAE 回报、20 次更新、按 `save_interval` 与结束各存一次检查点。
- 能解读短训练输出并划清边界：初始策略不到 1 秒摔倒、action std 停在 1.0、课程未到触发门槛；3 轮 = 每环境 1.44 秒仿真时间，只证明管线能跑。
- 能说清续训条件：`latest` 按 `run.json` 找最新兼容运行的最大编号检查点；恢复网络、优化器、学习率、轮号，环境重建，输出进新目录；`--max_iterations` 是额外轮数；迁移要带走整个运行目录。

## 11. 官方参考资料

| 官方资料 | 适合查阅的内容 |
| --- | --- |
| [Isaac Lab v3.0.0 统一入口分发源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/entrypoints/dispatch.py) | `run_train_cli` 怎样加载外部任务并按 `--rl_library` 分发后端 |
| [Isaac Lab v3.0.0 RSL-RL 训练后端源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py) | 三阶段的实际顺序、CLI 覆盖、日志目录定名、`run.json` 与配置快照的写出、续训加载 |
| [Isaac Lab v3.0.0 RSL-RL 环境包装器源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py) | `RslRlVecEnvWrapper` 的职责、构造时的首次重置、`dones` 与 `time_outs` 的翻译 |
| [Isaac Lab v3.0.0 RSL-RL runner 工厂源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/utils.py) | `create_rsl_rl_runner` 按类名构造 runner、配置转字典 |
| [RSL-RL 官方仓库](https://github.com/leggedrobotics/rsl_rl) | `OnPolicyRunner.learn` 的采样/更新循环与检查点的保存、加载（本机安装 5.5.1） |
