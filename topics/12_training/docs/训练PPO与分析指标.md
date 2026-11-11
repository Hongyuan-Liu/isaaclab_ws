# 训练PPO与分析指标

## 1. 本章目标

前面的专题定义了机器人如何接收动作、产生观测、获得奖励和重置。本章让PPO根据这些数据更新策略，并能回答三个问题：配置最终由谁读取，日志中的变化代表什么，怎样正确继续一个训练实验。

完成后，应能运行本章独立任务`G1PpoTraining-Velocity-G1`，找到配置快照、TensorBoard事件和检查点，并沿本地v3.0.0源码说明一次训练迭代。短训练用于验证管线；是否学会站立和速度跟踪，要按[下一章的完整回合评估](../../13_policy_playback/docs/策略演示评估与可视化.md)判断。

## 2. 环境、算法与网络分别做什么

| 对象 | 职责 | 本例来源 |
| --- | --- | --- |
| 机器人模型与资产配置 | 定义刚体、关节、初态和执行器 | 包内`assets/data/`与`assets/g1.py` |
| 环境配置 | 组合场景、命令、动作、观测、奖励、事件、终止和课程 | [G1VelocityEnvCfg](../g1_ppo_training/src/g1_ppo_training/tasks/velocity/config/g1/env_cfg.py) |
| 任务注册 | 将任务ID对应到环境及算法配置入口 | [注册文件](../g1_ppo_training/src/g1_ppo_training/tasks/velocity/config/g1/__init__.py) |
| PPO配置 | 决定采样长度、折扣、更新批次、学习率和网络结构 | [G1PPORunnerCfg](../g1_ppo_training/src/g1_ppo_training/tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py) |
| actor/critic网络 | actor从观测产生动作分布，critic估计未来回报 | 由RSL-RL按配置构造的PyTorch模块 |
| 检查点 | 保存网络、优化器及迭代编号等训练状态 | `model_<编号>.pt` |

目录名用于组织代码。框架依靠Gym注册的入口字符串、配置字段和明确的函数引用寻找实现；把文件夹改名本身不会改变学习目标。机器人USD不含PPO网络，网络权重也不能替代机器人和环境配置。

环境每步给出`(observations, reward, terminated, truncated, extras)`。算法需要的是批量数据和连续的采样循环，Isaac Lab的RSL-RL wrapper负责接口转换，RSL-RL的runner负责收集和学习。环境内部的Manager负责物理和任务机制；runner不重新实现关节控制、奖励或重置。

## 3. 真实训练执行链

本章[train.py](../g1_ppo_training/scripts/train.py)只有工程日志定位和官方`run_train_cli()`调用。它把工作目录设为工程根目录，因此日志归本工程；没有另一套环境、wrapper或学习循环。

按下面顺序阅读本地源码：

1. [dispatch.run_train_cli → run_cli](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/dispatch.py)调用`load_external_tasks()`发现已安装包的`isaaclab.tasks`入口。`--rl_library rsl_rl`选择`train_rsl_rl`后端，剩余参数交给它。
2. [train_rsl_rl._parse_args/_run](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py)解析官方选项。`resolve_task_config(task, agent)`从注册表取得环境类和`rsl_rl_cfg_entry_point`，实例化配置并应用Hydra覆盖，返回两个配置对象，此时尚未创建物理环境。
3. [launch_simulation](../../../IsaacLab/source/isaaclab/isaaclab/app/sim_launcher.py)进入运行时上下文，处理物理预设、设备和查看器，启动必要运行时。此后后端更新RSL-RL配置、应用`--num_envs`等环境覆盖，并令`env_cfg.seed=agent_cfg.seed`。
4. [create_isaaclab_env](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/common.py)在默认`--frontend torch`下执行`gym.make(task, cfg=env_cfg)`。本任务Gym入口是`isaaclab.envs:ManagerBasedRLEnv`，由它创建场景和各Manager；不能把配置解析误当成对象已经创建。
5. [RslRlVecEnvWrapper(env, clip_actions=None)](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py)执行一次reset，记录`num_envs/num_actions`等属性，把观测转成`TensorDict`，把失败和超时合并为整数`dones`。无限时域配置下另外保留`extras['time_outs']`，供算法处理超时自举。`None`表示wrapper不裁剪动作。
6. [create_rsl_rl_runner](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/utils.py)读取`agent_cfg.class_name='OnPolicyRunner'`，调用第三方`rsl_rl.runners.OnPolicyRunner(env, to_dict(agent_cfg), log_dir, device)`；由runner/PPO创建actor、critic、优化器和rollout存储。`log_dir`指定日志目录，函数返回runner对象。
7. 后端按需`runner.load(...)`，保存最终环境与算法配置，然后调用`runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)`。采样、回报估计、梯度更新、日志和定期保存都在这个真实消费者中完成。

RSL-RL来自既有Conda环境，不在IsaacLab子模块里。可定位当前安装的真实文件：

```bash
python -c "import inspect; from rsl_rl.runners import OnPolicyRunner; print(inspect.getfile(OnPolicyRunner))"
python -c "import inspect; from rsl_rl.algorithms import PPO; print(inspect.getfile(PPO))"
```

不要根据旧版本的`policy`字段推断当前配置。这里使用RSL-RL 5.5.1的独立`actor`和`critic`字段。

## 4. 一次迭代怎样得到一个PPO批次

本例物理步长`sim.dt=0.005 s`，`decimation=4`。一个动作保持4个物理步，环境步长为`0.02 s`，控制频率50 Hz。`num_steps_per_env=24`表示每个并行环境连续收集24个环境步，再更新网络；每轮每环境对应0.48 s仿真时间。

正式配置`N=4096`，因此一轮包含`4096×24=98304`条状态转移。`num_mini_batches=4`把该批次分为4份，每份24576条；`num_learning_epochs=5`在同一批数据上进行5轮更新，每轮迭代共20次小批量优化。使用少量并行环境验证，设`N=16`时，批次为384，每个小批次96，优化次数仍为20。

一次完整回合最长20 s，即1000个环境步。采样窗口24步可以跨回合边界；rollout长度不是回合长度。环境在失败或超时时自动重置对应环境，算法用`done`和超时标记处理回报边界。

`init_at_random_ep_len=True`在`learn`开头，把每个环境的回合计数器独立置为`[0, max_episode_length)`内随机整数，分散首次超时。它不把机器人推进到某个随机物理时刻，也不替代reset事件中的初态采样。因此最初完成的回合可能不足20 s，不适合作为完整回合能力评估。

## 5. 本例网络及关键算法参数

### 5.1 输入、输出与控制

[观测配置](../g1_ppo_training/src/g1_ppo_training/tasks/velocity/config/g1/observations_cfg.py)把同一项的五步历史排列在一起，`history_order='term'`。actor每帧包含角速度3维、投影重力3维、命令3维、关节位置29维、关节速度29维、上一动作29维，共96维，五帧为480维；critic额外包含基座线速度3维，五帧为495维。批量输入分别为`(N,480)`和`(N,495)`，由`obs_groups={'actor':['policy'], 'critic':['critic']}`明确连接。观测噪声/缩放和历史机制见专题08，改变顺序即改变输入含义，即使总维度相同也不能沿用权重。

actor和critic各自用隐藏层`[512,256,128]`、ELU激活。actor输出29维高斯动作分布，初始标准差为1.0，训练时采样产生探索；critic输出每个环境的标量价值。`obs_normalization=False`表示网络不另加运行均值方差归一化，仍保留环境观测项自身的缩放。策略推理使用确定性输出，不把训练探索噪声当成外部推扰。

[动作配置](../g1_ppo_training/src/g1_ppo_training/tasks/velocity/config/g1/actions_cfg.py)接收`(N,29)`无单位原始动作，按仿真关节顺序计算`q_target = q_default + 0.25 × action`，目标单位rad。原始动作1对应默认角增加0.25 rad。wrapper的`clip_actions=None`和动作项未设置clip意味着这里不额外裁剪；PD执行器的力矩/速度限制仍各自生效。不要把`clip_param=0.2`理解为动作裁剪。

### 5.2 PPO参数的消费者

这些参数由第三方`PPO.compute_returns/update`消费，作用在学习过程；除另有说明均无单位，按每个环境步解释。

| 字段及本例值 | 含义与作用时机 |
| --- | --- |
| `gamma=0.99` | 计算回报时的未来折扣，每经过一个0.02 s环境步乘一次 |
| `lam=0.95` | GAE优势估计中传播后续TD误差的系数，与gamma共同作用 |
| `clip_param=0.2` | 更新时限制重要性比率的代理目标区间为`[0.8,1.2]`，并用于本例价值裁剪；不裁剪原始动作 |
| `value_loss_coef=1.0`、`use_clipped_value_loss=True` | 总损失中价值误差的权重与价值裁剪开关 |
| `entropy_coef=0.01` | 总损失减去0.01倍动作分布熵，鼓励探索；不是环境奖励项 |
| `learning_rate=1e-3` | 新优化器初始学习率；从含优化器的检查点恢复时会被保存值覆盖 |
| `schedule='adaptive'`、`desired_kl=0.01` | 每个小批次比较新旧动作分布KL，超过0.02时学习率除以1.5，小于0.005且大于0时乘1.5；当前实现限制在`[1e-5,1e-2]` |
| `max_grad_norm=1.0` | 反向传播后分别裁剪actor与critic参数的梯度范数 |
| `save_interval=100` | runner每逢迭代编号整除100保存；正常结束还会保存最终模型 |
| `max_iterations=50000` | 本次`learn`的迭代次数；命令行可以覆盖，续训时也是追加次数 |

PPO总损失是`surrogate_loss + value_loss_coef × value_loss − entropy_coef × entropy`。代理损失使用优势估计和新旧策略概率比，价值损失拟合估计回报。损失变小不能单独证明机器人更好：训练分布、课程和价值目标也在改变。

## 6. 安装与运行入口

沿用已有Conda环境，所有命令从工作区根目录执行。本章工程是已生成并填充的External/src包，只需首次可编辑安装；普通源码修改不必重复安装：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/12_training/g1_ppo_training
```

`--no-deps`保留已有Isaac Lab/Isaac Sim运行依赖。pip仍在临时隔离构建环境中取得模板需要的构建后端，这不会升级当前Conda的仿真运行包。

Python脚本是本工程的薄入口，选项由官方CLI提供。调用形式为`python <脚本> --task <任务ID> --rl_library rsl_rl [选项] [Hydra覆盖]`。可先查看训练帮助和任务发现：

```bash
python topics/12_training/g1_ppo_training/scripts/train.py --rl_library rsl_rl --help
isaaclab list_envs --keyword G1PpoTraining
```

运行前检查`nvidia-smi`，沿用物理GPU7。`CUDA_VISIBLE_DEVICES=7`只向进程暴露该卡，进程中的设备名是`cuda:0`。`OMNI_KIT_ACCEPT_EULA=yes`明确表示接受NVIDIA软件许可。

先做有限管线检查：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
python topics/12_training/g1_ppo_training/scripts/train.py \
  --task G1PpoTraining-Velocity-G1 --rl_library rsl_rl \
  --device cuda:0 --num_envs 16 --max_iterations 2 \
  --run_name pipeline_check --viz none
```

`--num_envs`覆盖场景环境数；`--max_iterations`覆盖本次学习轮数；`--run_name`追加日志名；`--viz none`关闭查看器；本章环境已显式指定PhysxCfg，由Isaac Sim/PhysX执行。2轮仅推进每环境48个环境步，无法说明20 s回合能力。

正式训练示例复用[train.sh](../g1_ppo_training/scripts/train.sh)：

```bash
bash topics/12_training/g1_ppo_training/scripts/train.sh
```

脚本默认GPU7、4096环境、50000轮、无显示，也设置许可变量；可在末尾追加相同官方选项覆盖，例如`--num_envs 1024 --max_iterations 1000 --run_name first_run`。4096是参考训练规模，不保证任何GPU都能容纳；先查负载，再决定本次规模，不凭启动成功认定配置最优。训练正常到达轮数后退出，提前停止用Ctrl+C；突发中断只能使用此前已落盘的检查点。

## 7. 从日志读出问题

日志根目录为`topics/12_training/g1_ppo_training/logs/rsl_rl/g1_ppo_training/`。每次运行单独建`时间戳_运行名/`，含`params/env.yaml`、`params/agent.yaml`、TensorBoard事件、检查点及官方运行元数据。最终配置快照优先于对默认值的猜测。

TensorBoard是第三方日志查看工具，只读取事件，不执行仿真。形式为`tensorboard --logdir <日志目录> --port <端口>`，帮助为`tensorboard --help`：

```bash
tensorboard --logdir topics/12_training/g1_ppo_training/logs/rsl_rl/g1_ppo_training --port 6006
```

SSH访问方式见[查看器与录制附录](../../appendix/01_visualization/docs/选择查看器与录制方式.md)，对6006建立相同形式的端口转发，然后访问本地6006；结束后停止TensorBoard服务。

| 实际标签 | 怎样解释 |
| --- | --- |
| `Train/mean_reward` | 近期已完成回合的奖励和；受回合长度与命令难度影响，不能只比较一个最高点 |
| `Train/mean_episode_length` | 近期完成回合的平均环境步数，乘0.02得到秒；不是程序耗时 |
| `Episode_Reward/<奖励名>` | RewardManager在reset时记录的该项加权累计量除以最大回合秒数；与该函数未加权原值不同 |
| `Episode_Termination/<终止名>` | 各环境最近回合终止项的均值（reset日志），可区分低高度、倾斜与超时；看实际标签及输出，不把超时都归为摔倒 |
| `Metrics/base_velocity/...`、`Curriculum/...` | 命令跟踪和难度更新，具体键由对应Manager写入；先确认目标范围是否变化再比较回报 |
| `Loss/value`、`Loss/surrogate`、`Loss/entropy` | critic误差、PPO代理损失和分布熵；是学习诊断量，不是机器人速度误差 |
| `Loss/learning_rate`、`Policy/mean_std` | 当前自适应学习率与探索标准差，帮助发现过快更新或探索衰减 |
| `Perf/total_fps`、`Perf/collection_time`、`Perf/learning_time` | 总状态转移/现实秒、采样秒和学习秒；FPS已包含并行环境，不能当成单环境控制频率 |

先检查NaN、关节顺序、动作目标与失败项，再调整算法。回报升高但回合变短时，检查是否只在短时间拿到高奖励；回报下降同时课程变难时，先按相同命令条件做评估。为了比较学习率等超参数，应固定环境/奖励/命令/环境数/训练预算和评估种子，一次只改变明确因素。单种子曲线只能说明这次实验。

本机验证已从训练与续训事件中各读出39项标量，临时端口的TensorBoard页面和标量标签接口返回HTTP200，测试服务随后关闭。证据见[标量读取](../../../work_records/course_completion/learning_artifacts.json)与[服务检查](../../../work_records/course_completion/tensorboard.json)。这证明指标文件可读取，不代替对曲线和行为的分析。

## 8. 继续训练与权重边界

先核对检查点旁的环境和算法快照：机器人模型及依赖、仿真关节顺序、动作缩放/偏置、观测项顺序/历史/噪声、控制周期、网络结构及任务目标。张量维度相同仍可能语义不同。专题13的专项评估会核对其中的接口字段，官方训练入口本身不自动证明任务语义兼容。

正式实验应把训练开始时的模型文件清单/SHA256和代码版本随检查点归档。评估时重新读取保存路径下当前USD和manifest，只能核对当前文件；训练后若同时替换模型和清单，这个检查不能证明训练时的模型身份。官方配置快照保存路径和参数，不自动提供不可变的模型哈希快照。

`--checkpoint`直接触发加载，不需要另加`--resume`。绝对路径避免薄入口改变工作目录造成歧义。下面将`/绝对路径/运行目录/model_100.pt`替换为实际文件：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
python topics/12_training/g1_ppo_training/scripts/train.py \
  --task G1PpoTraining-Velocity-G1 --rl_library rsl_rl \
  --checkpoint /绝对路径/运行目录/model_100.pt \
  --device cuda:0 --num_envs 16 --max_iterations 10 \
  --run_name continued --viz none
```

本地RSL-RL令`total_it=loaded_iteration+num_learning_iterations`，从保存的编号开始循环。因此保存编号100，再运行10轮，最终编号通常为109，而不是简单推断成110。`model_0.pt`已包含第0轮更新，不是未经训练的网络。

默认恢复actor、critic、优化器和迭代编号，优化器中的学习率也恢复；希望使用当前配置的新优化器时，明确加`--no-resume_optimizer_state`。这适合有意改变优化策略的实验，不能把它记录成完全连续训练。环境物理状态和随机过程不随普通PPO检查点完整恢复，机器人仍从新建环境开始，不应声称逐位接上中断时刻。

`--checkpoint latest`只搜索当前工程实验目录及匹配任务元数据；`best`依赖已有评分记录，不能假定任意权重都被评过。跨工程使用本章权重时传明确路径、保留相邻配置，并做接口核对。

## 9. 验证范围与自查

本章配置、薄入口和官方消费者已完成源码核对。2026-11-11在物理GPU7上以8个环境、2轮、`--viz none`运行官方训练，exit 0，生成`model_1.pt`；保存编号为1，含actor、critic及优化器状态。每轮192条状态转移，共384条，仅验证创建、采样、反传与保存管线。证据见[训练日志](../../../work_records/course_completion/12_train.log)和[检查点字段核对](../../../work_records/course_completion/checkpoints.json)。随后从保存编号1的检查点追加2轮，exit 0，新`course_resume`运行保存`model_2.pt`，现实耗时18.61 s，见[续训日志](../../../work_records/course_completion/12_resume.log)和[实际命令](../../../work_records/course_completion/smokes.json)。这与从保存编号开始循环的源码行为一致；验证了加载及继续学习，完整回合能力仍不能由短训练推断。CPU语法、配置/模型及其他运行记录见[本组验收记录](../../../work_records/course_12_14/VALIDATION.md)。

练习：将环境数从16改为32，先算出批次与小批次大小；再说明为什么每环境0.48 s采样窗口不变。找到一次实际运行的`params/agent.yaml`与事件文件，核对学习率、动作标准差和回合步数。最后按下一章方法比较PD、初始化网络和学习后网络，解释学习贡献与尚未覆盖的扰动条件。

[上一专题](../../11_curriculum/docs/课程与难度调整.md) · [专题目录](../../README.md) · [下一专题](../../13_policy_playback/docs/策略演示评估与可视化.md)
