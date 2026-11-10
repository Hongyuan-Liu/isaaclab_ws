# 用PPO训练G1站立并保存实验

## 1. 本节要完成什么

06已经定义了一个能接收动作、推进物理并返回奖励的G1站立环境。现在需要一个学习过程：根据观测选择动作，收集交互数据，用奖励判断动作是否值得保留，再更新产生动作的网络。本章接入**PPO强化学习算法**，完成训练、记录日志、保存检查点和兼容续训。

本章使用独立工程[g1_standing_training](../g1_standing_training/README.md)，独立复制06所需的模型和任务，不导入06的运行代码。模型仍是浮动基座G1 29DOF，12个腿部关节接受位置残差动作，其余17个关节保持默认PD目标；观测仍为80维，回合上限10秒，包含小速度扰动。

本节先检查小规模训练管线，再进行有意义的训练观察。训练回报上升能提示发生学习，机器人是否稳定完成任务还要结合完整回合检查和基线比较；全面评估、回放与导出是08的主题。

## 2. 一次训练需要哪些东西

### 2.1 环境、策略、算法和训练执行器

| 内容 | 通用职责 | 本例采用什么 |
| --- | --- | --- |
| 环境 | 规定机器人、观测、动作、奖励和结束规则，提供交互 | Isaac Lab的ManagerBasedRLEnv |
| actor策略网络 | 把观测变成动作或动作分布 | RSL-RL的MLPModel，高斯动作分布 |
| critic价值网络 | 估计从当前状态出发的未来折扣回报，辅助学习 | 另一份MLPModel，输出1个价值 |
| PPO算法 | 利用采样数据更新actor和critic | RSL-RL的PPO |
| wrapper适配器 | 转换环境与算法之间的数据接口 | Isaac Lab的RslRlVecEnvWrapper |
| runner训练执行器 | 组织采样、计算回报、更新、日志与检查点的循环 | RSL-RL的OnPolicyRunner |

Isaac Lab提供环境和适配接口，RSL-RL是当前已安装的第三方学习库。这里复用它的PPO实现，没有另写优化算法。

**环境配置规定“学什么”，算法配置规定“怎样学”。**前者选择机器人、物理、目标与评分规则；后者选择网络、采样长度、优化参数和训练轮数。训练得到的权重是运行产物，与这两份配置都不是同一种东西。

### 2.2 从观测到网络更新

一轮训练按以下顺序执行：

1. 从环境取得一批观测，actor产生动作分布，采样各副本的动作。
2. 动作经过wrapper和环境动作项，变成腿部关节的位置目标，PD与物理后端执行。
3. 环境返回新观测、奖励与结束信息，runner把交互数据放入采样缓存。
4. 重复以上过程，直到每副本收集到24个环境步。
5. critic辅助计算折扣回报和优势，PPO使用这些数据更新网络，写日志并按间隔保存。

“优势”可以先理解为某个动作相对当前价值估计好多少；它不是另一项环境奖励。PPO在更新目标中裁剪新旧策略的概率比，降低过大更新的影响；这不等于裁剪机器人的动作。

actor在采样阶段保留随机探索，训练中的机器人动作会变化。更新阶段才进行反向传播；入口只调用learn，具体采样和更新循环由runner持有。

## 3. 本任务和训练数据的契约

### 3.1 继续使用06的环境定义

[env_cfg.py](../g1_standing_training/src/g1_standing_training/tasks/standing/config/g1/env_cfg.py)是本任务环境的组合位置，按职责组织场景、动作、观测、奖励、终止和事件。事件配置负责安排在指定时机修改状态，本例包含重置和定时速度扰动；终止配置负责回合边界，本例区分根过低/倾斜失败与10秒超时。

| 数据或设置 | 本例含义 |
| --- | --- |
| policy观测 | (N,80)：高度1、COM机体线速度3、缩放角速度3、单位重力方向3、相对默认关节角29、缩放关节速度29、上一动作12 |
| actor动作 | (N,12)，依次左腿6关节、右腿6关节：hip_pitch/roll/yaw、knee、ankle_pitch/roll |
| 动作转换 | 默认关节角+0.25×raw动作，再按环境动作项的rad目标区间限制 |
| 时间 | 物理dt=.005s，decimation=4，所以环境步长=.02s |
| 奖励 | 存活、竖直、高度、水平/角运动、动作变化及失败；官方奖励管理器乘环境步长 |
| 复位 | 结束副本恢复根、关节及所有PD目标，其他副本继续运行 |

根COM速度与根连杆位置、动作关节顺序与全部关节顺序分别看待。完整接口和单位见[06环境教程](../../06_rl_environment/docs/把G1站立写成强化学习环境.md)；本章的实际配置和模型均在自己的工程中。

### 3.2 两种动作限制分别发生在哪里

本章算法配置增加`clip_actions=1.0`。wrapper先把送入环境的raw动作限制到[-1,1]；环境随后执行默认角+.25×动作，再按各类关节的rad区间限制目标。

所以wrapper的限制作用于无量纲输入，JointPositionAction的clip作用于处理后的rad目标，两者不能混为一谈。actor采样分布本身仍是高斯分布，限制不改变策略输出层的定义。

## 4. 怎样配置“如何学习”

打开[PPO配置](../g1_standing_training/src/g1_standing_training/tasks/standing/config/g1/agents/rsl_rl_ppo_cfg.py)。PPORunnerCfg是本工程的配置类，继承官方RslRlOnPolicyRunnerCfg，使用RSL-RL需要的字段。

### 4.1 网络输入、输出与归一化

actor和critic都通过`obs_groups`读取环境的policy组，输入80维。两者各有两层128神经元隐藏层，ELU激活；actor输出12维动作分布，critic输出一个价值。actor初始高斯标准差为0.5，用于探索，不是动作上限。

`obs_normalization=True`在模型输入侧维护观测的统计归一化。环境仍返回前述单位/缩放下的80维数据；归一化统计跟随模型检查点保存，加载时不能只搬线性层权重。

### 4.2 采样长度、训练轮数和回合长度

| 参数 | 通用含义 | 本例值与效果 |
| --- | --- | --- |
| num_steps_per_env | 每轮每个副本采样的环境步数 | 24步，每副本推进.48秒仿真时间 |
| num_envs | 并行副本数，来自环境配置/入口参数 | 本章训练命令用128，一轮共128×24=3072条交互数据 |
| max_iterations | 本次采样与更新轮数 | 默认300；不是300个回合 |
| num_learning_epochs | 对同一轮数据重复学习几遍 | 5遍 |
| num_mini_batches | 每遍拆多少小批次 | 4批，本配置每批768条数据 |
| episode_length_s | 单回合仿真时长上限，属于环境配置 | 10秒，即500环境步；回合可因失败提前结束 |

采样轮次可以跨回合，多个副本也可能在不同步结束。24步是训练数据批次的长度，不会把环境回合改成24步。`init_at_random_ep_len=False`使初始回合从真实计数起点开始，避免初期日志混入随机指定的回合长度。

### 4.3 PPO参数怎样分工

| 参数 | 用途与本例选择 |
| --- | --- |
| learning_rate=1e-3 | 初始优化学习率；schedule=adaptive按策略差异调整，desired_kl=.01为参考目标 |
| clip_param=.2 | PPO策略目标中概率比的裁剪幅度，帮助限制更新幅度 |
| gamma=.99、lam=.95 | 折扣因子与GAE优势估计参数 |
| value_loss_coef=1、use_clipped_value_loss=True | 价值预测损失权重与裁剪设置 |
| entropy_coef=.005 | 鼓励动作分布保留探索 |
| max_grad_norm=1 | 梯度范数裁剪上限 |
| save_interval=50、logger=tensorboard | 周期保存与本地日志设置 |

这些是本例初始训练设置，不是已经证明最优的参数。环境奖励与算法损失不同：奖励来自任务，损失是PPO用采样数据构造的网络更新目标。

## 5. 官方入口怎样把任务和PPO连接起来

本章[train.py](../g1_standing_training/scripts/train.py)调用官方`run_train_cli(arguments)`。它是Isaac Lab统一的训练命令行入口：根据任务名称找到配置，根据算法库选项选择训练后端，再组织仿真、环境和学习循环。返回整数进程退出码；`raise SystemExit(...)`把这个退出码交给终端。

```python
from isaaclab_rl.entrypoints import run_train_cli

# arguments来自sys.argv[1:]，即脚本名后面的命令行参数。
raise SystemExit(run_train_cli(arguments))
```

脚本还将日志工作目录定位到本工程，并在切换目录前把现有本地检查点转成绝对路径，因此仍可从工作区根目录运行。它不创建第二套环境或训练循环。

### 从一条命令追到实际执行者

以`--rl_library rsl_rl --task G1StandingTraining-Stand-G1`为例：

1. 官方[dispatch.py](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/dispatch.py)的`run_train_cli`调用`run_cli("train", ...)`。后者先通过安装包的`isaaclab.tasks`入口加载任务注册，再选择RSL-RL训练后端。
2. 官方[train_rsl_rl.py](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py)解析训练选项，调用`resolve_task_config(task, agent)`。任务ID在[注册文件](../g1_standing_training/src/g1_standing_training/tasks/standing/config/g1/__init__.py)中对应环境配置G1StandingEnvCfg和算法配置PPORunnerCfg；这一步取得两份配置，尚未开始训练。
3. `launch_simulation(env_cfg, args_cli)`启动运行时，后端应用副本数、设备、seed、轮数等覆盖值，准备本次日志目录。
4. `create_isaaclab_env(...)`在本例torch前端调用`gym.make(task, cfg=env_cfg)`。Gym读取注册的环境入口`isaaclab.envs:ManagerBasedRLEnv`，实际构造环境；环境读取env_cfg创建地面、G1、执行器及管理器。
5. `RslRlVecEnvWrapper(env, clip_actions=...)`把环境接口适配成RSL-RL需要的形式。
6. `create_rsl_rl_runner(env, agent_cfg, log_dir)`读取算法配置的class_name。本例为OnPolicyRunner，因此调用第三方RSL-RL的`OnPolicyRunner(...)`。工厂返回runner后，官方后端另行调用`runner.load(...)`恢复检查点状态。
7. 后端调用`runner.learn(...)`，开始反复采样和PPO更新。

下面是**官方后端中的核心调用关系节选**，用于源码阅读；这些调用由框架执行，不在本工程train.py中重复实现：

```python
env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
with launch_simulation(env_cfg, args_cli):
    # 期间还会应用参数、建立日志目录并注册退出清理。
    env = create_isaaclab_env(...)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations,
                 init_at_random_ep_len=agent_cfg.init_at_random_ep_len)
```

所以train.py虽然很短，机器人加载、物理属性、观测、动作和奖励仍然都存在：它们由选中任务的配置描述，由官方环境及管理器执行。任务注册负责让官方入口找到这些配置，不执行PPO更新。

### 5.1 wrapper做了什么

原环境step返回`(观测字典, reward, terminated, truncated, info)`。RSL-RL需要的接口是`(TensorDict, reward, dones, extras)`；wrapper将观测字典转为第三方TensorDict，将两个结束标志合并为dones，并在本例无限时域设置下通过extras['time_outs']保留超时信息。

wrapper构造时会调用一次环境reset，因此入口不再重复重置。环境在同一步内自动重置结束的副本，返回给策略的观测已经属于新回合。超时与失败的区别用于算法对时间截断做价值补偿，不应自己把所有done都当作失败。

### 5.2 runner和learn的接口

| 调用 | 输入与职责 | 返回/副作用 |
| --- | --- | --- |
| OnPolicyRunner(...) | wrapped_env为适配后环境，train_cfg为算法配置字典，log_dir为当前实验目录，device为学习设备 | 创建actor、critic、PPO、采样缓存及日志器，返回runner |
| runner.learn(...) | num_learning_iterations为本次轮数；init_at_random_ep_len选择是否随机初始回合计数 | 执行采样和更新，写日志及检查点；无策略数据返回 |
| runner.load(path, strict=True, map_location=...) | 读取兼容检查点，将张量映射到当前设备；默认恢复模型、优化器及迭代状态 | 改变runner训练状态，返回附加infos |
| runner.save(path, infos=...) | 保存当前训练状态到指定文件 | 写检查点，无数据返回 |

OnPolicyRunner来自第三方RSL-RL。官方Isaac Lab的create_rsl_rl_runner在选择OnPolicyRunner时也是执行同样的构造调用。本章由官方后端调用该工厂，并通过handle_deprecated_rsl_rl_cfg适配已安装的RSL-RL版本。

实际一次learn内，runner调用PPO的act采样动作，调用wrapped_env.step交互，将数据放入缓存；采样结束后compute_returns估计回报/优势，再调用update更新网络。这里才开始学习，登记任务或实例化配置本身不会开始训练。

## 6. 日志、检查点与续训怎样组织

### 6.1 一个实验保留哪些东西

官方后端负责建立日志目录和保存配置。本工程入口将相对日志目录放在本工程中：

```text
g1_standing_training/logs/rsl_rl/g1_standing/<时间_标签>/
├── run.json              # 官方任务ID、算法库和运行时间
├── params/
│   ├── env.yaml          # 本次实际环境配置
│   └── agent.yaml        # 本次实际算法及网络配置
├── events.out.tfevents.* # TensorBoard标量
└── model_数字.pt         # actor、critic、归一化、优化器与轮次
```

`g1_standing`来自算法配置experiment_name，标签由`--run_name`设置。时间按服务器本地时区生成，本机为UTC。检查点不包含机器人USD，也不包含完整物理现场；需保留匹配的模型、代码版本和整个运行目录。官方YAML提供参数快照，不等于自动保存模型字节和项目源码。

本章保留的已训练模型配有config.json、contract.json等审计记录，供后续评估使用；评估入口同时识别这些记录和官方params快照。新训练不再创建一套自定义训练记录格式。

### 6.2 日志怎样判断

| TensorBoard指标 | 含义 | 怎样看 |
| --- | --- | --- |
| Train/mean_reward | 最近已结束回合的累计回报均值 | 是否改善；不是每个物理步的即时奖励 |
| Train/mean_episode_length | 最近结束回合的长度，单位环境步 | 乘.02得到秒；上限500步；不能只看回报而忽略是否很快结束 |
| Episode_Reward/* | Isaac Lab奖励管理器记录的分项回合奖励率统计 | 核对哪一项主导；本地实现为结束副本的分项累计奖励均值÷回合时长上限10s，不是÷实际存活时长 |
| Episode_Termination/* | 各结束条件的回合统计 | 区分跌倒/倾斜/超时 |
| Loss/value、Loss/surrogate | 价值拟合与策略目标的损失 | 核对有限性与异常跳变，不要求单调下降 |
| Policy/mean_std、Loss/learning_rate | 探索强度与实际学习率 | 检查分布是否异常、KL调整是否过激 |
| Perf/total_fps | 采样吞吐统计 | 用于性能观察，不表示机器人完成任务的质量 |

短时间内还没有完整回合结束时，部分Train指标可能尚无数据。日志均值按最近完成回合统计，副本贡献数量可能不同；它们用于训练诊断，严格评估需要每副本相同完整回合配额，后续专题会提供正式评估入口。

### 6.3 续训恢复什么

官方入口使用`--checkpoint 路径`继续训练，默认恢复actor、critic、归一化、优化器状态、学习率和轮次。`--max_iterations`表示本次额外执行的采样/更新轮数。`--no-resume_optimizer_state`可显式选择不恢复策略优化器，通常续训不加这个选项。

本地RSL-RL5.5.1保存的iter是最后完成的0基编号。**官方后端直接恢复该编号，没有手动加1**：新训练2轮保存model_1.pt，从它再学习2轮执行编号1、2，保存model_2.pt。轮次编号不是累计执行次数；输出在新的运行目录中，不覆盖原检查点。应同时用日志和优化器状态核对实际训练进度。

续训前要确认任务、模型、动作/观测和网络配置匹配。官方加载器不替我们做自定义任务函数哈希审计；不能因为张量形状一样就把其他任务权重当作本任务继续训练。后续评估入口提供配置核对，源代码版本仍需随实验保留。

检查点不保存完整物理状态、随机数状态或采样缓存；续训是重新创建环境后继续优化。Ctrl+C保留已完成保存的周期检查点。

## 7. 安装与运行

### 7.1 接入已有环境

所有命令从工作区根目录执行。只安装本工程，不重新安装仿真依赖：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e ./topics/07_ppo_training/g1_standing_training
export OMNI_KIT_ACCEPT_EULA=yes
```

许可变量表示接受NVIDIA软件许可。模型及来源记录在本包assets/data，沿用已核验资源。查看入口选项：

```bash
python topics/07_ppo_training/g1_standing_training/scripts/train.py --rl_library rsl_rl --help
```

这些参数都交给官方入口解析：

| 参数 | 功能 |
| --- | --- |
| `--rl_library rsl_rl` | 选择RSL-RL训练后端 |
| `--task G1StandingTraining-Stand-G1` | 用任务ID选择本章的环境与PPO配置 |
| `--num_envs` | 覆盖并行副本数 |
| `--max_iterations` | 本次采样和更新轮数 |
| `--run_name` | 本次运行目录的标签 |
| `--checkpoint` | 加载检查点继续训练；本地路径按启动目录解释 |
| `--device cuda:0`、`--viz none/viser` | 仿真设备及显示方式 |

训练选项使用官方下划线写法；后续evaluate.py等评估脚本的自定义选项仍按各自帮助使用。

### 7.2 先做小规模检查

```bash
CUDA_VISIBLE_DEVICES=7 python topics/07_ppo_training/g1_standing_training/scripts/train.py \
  --rl_library rsl_rl --task G1StandingTraining-Stand-G1 \
  --device cuda:0 --num_envs 16 --max_iterations 3 --run_name smoke --viz none
```

观察官方环境摘要、80维观测和12维动作、每轮损失及Training time；日志目录会保存model_2.pt和params配置。这只证明采样和更新管线可用。

### 7.3 运行站立训练

```bash
CUDA_VISIBLE_DEVICES=7 python topics/07_ppo_training/g1_standing_training/scripts/train.py \
  --rl_library rsl_rl --task G1StandingTraining-Stand-G1 \
  --device cuda:0 --num_envs 128 --max_iterations 300 --run_name standing --viz none
```

程序打印Logging experiment in directory和Exact experiment name，再输出每轮指标；检查点保存在相应目录。命令显式关闭显示；根据真实日志判断是否还需要更多轮数，不能把300轮当成通用收敛保证。

### 7.4 从检查点继续

下面用本章验证保留的300轮检查点演示续训，可直接执行。自行训练时，将CHECKPOINT换成自己运行目录中的检查点路径：

```bash
CHECKPOINT=topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing/2026-11-09_10-54-39_586545_standing_validation/model_299.pt
CUDA_VISIBLE_DEVICES=7 python topics/07_ppo_training/g1_standing_training/scripts/train.py \
  --rl_library rsl_rl --task G1StandingTraining-Stand-G1 \
  --device cuda:0 --num_envs 128 --max_iterations 100 --run_name continued \
  --checkpoint "$CHECKPOINT" --viz none
```

CHECKPOINT是这里设置的终端变量，不是框架自动提供的变量。上例从model_299.pt再学习100轮，按本地官方入口编号得到model_398.pt；输出位于新的continued目录中。

### 7.5 查看TensorBoard

TensorBoard是读取训练事件文件的工具，网页只显示日志，不控制仿真。服务器运行：

```bash
tensorboard --logdir topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing \
  --host 127.0.0.1 --port 6006
```

本地另开终端建立转发：

```bash
ssh -N -L 6006:127.0.0.1:6006 -p 24022 liuhongyuan@120.224.26.55
```

本地浏览器打开http://127.0.0.1:6006，比较多个运行目录的标量。看完停止本次TensorBoard和隧道；它们与训练进程独立，关闭网页不会停止训练。

### 7.6 用Viser观察训练

Viser是显示仿真状态的浏览器工具。先在本地建立转发：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 24022 liuhongyuan@120.224.26.55
```

服务器运行同一个训练入口：

```bash
CUDA_VISIBLE_DEVICES=7 python topics/07_ppo_training/g1_standing_training/scripts/train.py \
  --rl_library rsl_rl --task G1StandingTraining-Stand-G1 \
  --device cuda:0 --num_envs 32 --max_iterations 300 --run_name visual_check --viz viser
```

本地打开http://127.0.0.1:8080。这里看到真实训练中的探索动作，不是确定性策略回放。短暂观察场景、姿态和动作后可以Ctrl+C停止；正式训练用--viz none减去显示开销。

如8080占用，在训练命令末尾追加`env.sim.visualizer_cfgs.port=8081`，本地转发及访问地址也改为8081。这是官方配置覆盖：env指环境配置，port设置显示配置的端口；它不改变训练任务。Viser是同一环境内部的可选显示，没有第二套场景或物理循环。

### 7.7 检查任务是否可被入口发现

```bash
isaaclab list_envs --keyword G1StandingTraining
```

本工程登记了G1StandingTraining-Stand-G1，记录环境和RSL-RL配置入口，便于官方工具发现。本章train通过任务ID查找配置，登记本身不会开始PPO训练。

## 8. 实际验证结果

本地GPU7（进程内cuda:0）、已有Conda和PhysX验证如下，未升级原有依赖。

| 检查 | 实际结果 | 说明 |
| --- | --- | --- |
| 小规模训练 | 官方入口8副本2轮，保存model_1.pt；优化器step=40，模型及损失有限 | PPO确实执行网络更新 |
| 官方入口与续训 | 8副本2轮保存model_1.pt，再用4副本额外2轮得到model_2.pt；优化器步数接续 | 官方编号语义见6.3，原实验保留 |
| 正常规模训练 | 128副本300轮，共921600条交互数据，保存model_299.pt；actor/critic及日志标量有限 | 完成一次有学习意义的实验 |
| 训练日志趋势 | 前20个回合统计点的回报均值约0.150，最后20点约4.132；相应回合时长约1.126s→5.507s | 随机探索中的训练指标明显改善；它们仍是最近结束回合的统计 |
| 显示与日志工具 | 同一train.py的Viser HTTP/网格/4实例/动态位姿和PPO更新通过；TensorBoard网页读取标量通过 | 工具实际可用；本次服务均已停止并释放端口 |

训练曲线如下。浅色是原始记录，深色是最近20个记录点的均值，横轴为0基训练轮次。训练早期回合可能很快失败，因此并不是每轮都经历10秒完整站立。

![训练回报与回合时长](../../../work_records/07_ppo_training/learning_curve.png)

为了区分策略贡献与默认PD，额外做了一次有明确条件的小规模检查：3组分别用独立进程、相同测试seed=2026、16副本，每副本采集2个完整回合，包含原任务速度扰动；策略网络使用确定性输出。完成配额后的副本不再贡献额外回合，避免快失败的副本占据更多统计权重。

| 控制方式 | 完整回合数 | 平均回报 | 平均回合时长 | 达到10秒上限 | 失败 |
| --- | --- | --- | --- | --- | --- |
| 训练前网络 | 32 | 0.450 | 1.18s | 0 | 32 |
| 零动作默认PD | 32 | 0.436 | 1.16s | 0 | 32 |
| 训练后model_299 | 32 | 9.046 | 9.81s | 28 | 4 |

训练日志包含随机探索和近期回合的滑动统计，这次完整回合检查使用确定性输出及等配额，两个均值不要求相同。

本次条件下，训练后网络明显优于训练前网络和默认PD，说明改善包含策略学习的贡献。32回合中仍有4次失败；10秒超时只表示在本任务阈值内存活到回合上限，不代表姿态完美、长期稳定或实机可用。这里仅检查一个测试种子和当前扰动范围，不能替代08中的正式评估。

本章保留了[训练检查点](../g1_standing_training/logs/rsl_rl/g1_standing/2026-11-09_10-54-39_586545_standing_validation/model_299.pt)、相邻的config/contract/run记录与源码快照，可按7.4继续训练。详细证据见[验证记录](../../../work_records/07_ppo_training/VALIDATION.md)。

## 9. 练习与源码入口

1. 从train.py的run_train_cli沿官方dispatch和train_rsl_rl源码，找到配置、环境、wrapper、runner与learn，指出谁持有env.step循环。
2. 修改副本数为64，计算每轮24步时的数据量；区分轮数、环境步数与回合数。
3. 在TensorBoard同时查看回合回报、回合长度、失败统计和损失，解释仅回报上升还不能证明什么。
4. 找到某个检查点的iter，预测续训10轮后的编号，核对优化器和学习率是否恢复。
5. 指出wrapper的raw动作裁剪和环境的rad目标限制分别发生在哪里。

| 核对问题 | 本地源码 |
| --- | --- |
| 官方训练入口的相同调用 | [train_rsl_rl](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py) |
| wrapper如何转观测、done与time_outs | [RslRlVecEnvWrapper](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py) |
| 官方配置与runner工厂 | [rl_cfg.py](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py)、[utils.py](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/utils.py) |
| 环境内部的物理、奖励和重置 | [ManagerBasedRLEnv](../../../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py) |

RSL-RL的实际learn、save、load在当前Conda安装目录的rsl_rl/runners/on_policy_runner.py，PPO更新在rsl_rl/algorithms/ppo.py；本章结论以已安装5.5.1为准。下一章：[评估、回放与导出G1策略](../../08_evaluation/docs/评估回放与导出G1策略.md)，继续核对完整回合效果与推理接口。
