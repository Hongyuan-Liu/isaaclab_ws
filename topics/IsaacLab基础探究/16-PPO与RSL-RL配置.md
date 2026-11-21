# PPO 与 RSL-RL 配置

![第 16 章封面：PPO 与 RSL-RL 配置](images/16-00-封面.svg)

任务篇讲完了环境：每个环境步给出观测、奖励和结束信息。学习这一侧拿这些数据做什么？本章回答：一次训练迭代里谁采数据，网络长什么样，PPO 按什么规则更新网络？

讲解对象是算法配置 [agents/rsl_rl_ppo_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py) 中的 `G1PPORunnerCfg`。本例用的学习库是 RSL-RL，算法是 PPO（近端策略优化）。第 1 节先说明 PPO 在做什么，再看一次训练迭代做了什么；第 2 节讲顶层字段；第 3 节讲两个网络；第 4 节讲 PPO 的更新规则和参数；第 5 节对照训练日志读这些量。本章引用的日志来自一次 32 个环境、3 轮的短训练。

## 1. 一次训练迭代

### 1.1 PPO 在做什么

先从整体上看策略是怎样“学”的。策略网络给出动作时带一点随机性，同样的观测，每次执行的动作略有不同。有的动作带来的后续奖励比预想的高，有的比预想的低。训练要做的，就是让“比预想好”的动作以后更容易被选中，让“比预想差”的动作更少出现。这类方法叫策略梯度。

“预想”从哪来？靠第二个网络：价值网络（critic）估计“从这个状态开始，往后大概能拿多少累计奖励”。实际拿到的比它的估计高，说明这一步的动作比平均水平好。策略网络（actor）负责做动作，价值网络负责给动作打一个相对的分，这种结构叫 actor-critic。

PPO（Proximal Policy Optimization，近端策略优化）是一种 actor-critic 算法，有两个特点：

- **只用当前策略采的数据。** 每次迭代先用当前策略采一批新数据，用完就丢，下一次迭代重新采。
- **每次只改一点。** 一批数据会反复用几遍来更新网络，但更新规则限制了策略一次能变多少。改得太多，刚采的数据就不再能代表新的策略，训练容易崩。

所以训练是一个循环：采一批数据 → 用价值网络算出每个动作“比预想好多少” → 小步更新两个网络 → 再采一批。

### 1.2 RSL-RL 的训练循环

RSL-RL 是苏黎世联邦理工学院机器人系统实验室开源的强化学习库，作为第三方依赖装在工程的 `.venv` 里（版本 5.5.1），不在 Isaac Lab 子模块中。它的训练由运行器（runner）`OnPolicyRunner` 组织，代码在 RSL-RL 包的 `rsl_rl/runners/on_policy_runner.py`。下面是它的 `learn` 循环去掉日志和保存后的主体，每一轮（一次训练迭代）做三件事：

```python
for it in range(start_it, total_it):
    with torch.inference_mode():
        for _ in range(num_steps_per_env):                   # 1 采样：每个环境推进 24 步
            actions = self.alg.act(obs)                      #   策略网络给出动作（带探索）
            obs, rewards, dones, extras = self.env.step(actions)
            self.alg.process_env_step(obs, rewards, dones, extras)   # 存下这一步
        self.alg.compute_returns(obs)                        # 2 计算回报和优势
    loss_dict = self.alg.update()                            # 3 用这批数据更新两个网络
```

| 阶段 | 做什么 | 本例的量 |
| --- | --- | --- |
| 采样 | 所有环境同时推进 `num_steps_per_env` 个环境步，存下观测、动作、奖励、结束标记和价值估计 | 4096 个环境 × 24 步 = 98304 条数据 |
| 计算回报 | 用奖励和价值估计，算出每条数据的“回报”和“优势” | 见第 4 节 |
| 更新 | 把这批数据反复用几遍，按 PPO 的损失做梯度下降 | 5 遍 × 4 批 = 20 次梯度更新 |

24 个环境步只有 24 × 0.02 = 0.48 s 仿真时间，远短于一个 20 s 的回合。所以一次迭代采到的是每个环境回合中的一小段；一个完整回合要跨四十多次迭代。这也是为什么训练要靠价值网络估计“这一段之后还能得多少分”，而不是等回合结束再算。

一次迭代就是“采一批、算一次、更一次”。配置里的 `max_iterations=50000` 就是这个循环的次数，不是回合数，也不是环境步数。

## 2. 顶层字段

第 1 节的 `num_steps_per_env`、`max_iterations` 这些量都写在算法配置里。本例的算法配置是工程的 [tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py)。它定义 `G1PPORunnerCfg`，继承 Isaac Lab 官方的 `RslRlOnPolicyRunnerCfg`（来自 `isaaclab_rl.rsl_rl`，把 RSL-RL 运行器的参数写成配置类）。任务注册时，它作为 `rsl_rl_cfg_entry_point` 登记在任务 ID 下；训练和演示入口按任务 ID 找到它，再交给 RSL-RL 的运行器。

`G1PPORunnerCfg` 的字段分四部分：顶层字段管采样、保存和日志（本节）；`obs_groups`、`actor`、`critic` 管两个网络（第 3 节）；`algorithm` 管 PPO 的更新参数（第 4 节）。顶层字段：

| 参数 | 是什么 | 本例 |
| --- | --- | --- |
| `seed` | 随机种子，决定网络初始化、动作采样等随机过程；训练入口还会把它写进环境配置的 `seed`，环境与算法用同一个种子 | 42 |
| `num_steps_per_env` | 每次迭代里，每个环境先采多少个环境步的数据再更新网络 | 24 |
| `max_iterations` | 训练一共做多少次迭代；命令行 `--max_iterations` 可覆盖 | 50000 |
| `save_interval` | 每隔多少次迭代保存一个检查点 `model_<迭代号>.pt`；训练结束时再保存最后一次 | 100 |
| `experiment_name` | 实验名，作为日志目录 `logs/rsl_rl/<实验名>/` 的最后一级 | `g1_velocity` |
| `logger` | 训练指标写成哪种日志 | TensorBoard 事件文件 |
| `init_at_random_ep_len` | 训练开始前，是否把每个环境的回合步数随机打散，见下文 | 是 |
| `clip_actions` | 包装器是否把动作裁剪到 [−c, c]（第 11 章） | 不裁剪 |
| `obs_groups` | 观测组到网络的映射（第 3 节） | |

`init_at_random_ep_len` 需要说明。环境构造后，所有环境的回合步数都从 0 开始；如果不处理，4096 个环境会在同一步一起超时、一起重置，之后每 1000 步再集体重置一次。把回合步数随机打散后，第一个回合在不同时刻超时，此后各环境的回合起点就错开了，每一步都只有一小部分环境在重置，每批数据里都混有回合各阶段的状态。它只改计数，不先推进仿真，所以第一个回合可能远不足 20 s。

## 3. 两个网络

第 1.1 节说过，PPO 要两个网络：策略网络做动作，价值网络给动作打分。它们在配置里由三个字段描述：

```python
obs_groups = {"actor": ["policy"], "critic": ["critic"]}

actor = RslRlMLPModelCfg(
    hidden_dims=[512, 256, 128],
    activation="elu",
    obs_normalization=False,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
)
critic = RslRlMLPModelCfg(
    hidden_dims=[512, 256, 128],
    activation="elu",
    obs_normalization=False,
)
```

`obs_groups` 指定两个网络的输入来自哪个观测组，第 12 章讲过：策略网络读 `policy` 组（480 维），价值网络读 `critic` 组（495 维）。`actor`、`critic` 两个字段配置网络本身的结构，都用官方的 `RslRlMLPModelCfg`（同样来自 `isaaclab_rl.rsl_rl`），即多层全连接网络（MLP）：

| 参数 | 是什么 | 本例 |
| --- | --- | --- |
| `hidden_dims` | 各隐藏层的宽度（神经元个数）；层数就是列表长度。输入、输出维度由环境决定，不用写 | `[512, 256, 128]`，三层 |
| `activation` | 隐藏层的激活函数，让网络能表示非线性关系 | ELU：输入为正时原样输出，为负时输出 eˣ − 1，平滑地趋向 −1 |
| `obs_normalization` | 是否按训练中统计的均值、方差把观测归一化后再送进网络 | 否；第 12 章的 `scale` 已经把各项量级调到相近 |
| `distribution_cfg` | 输出的概率分布；有它时网络输出的不是一个确定的动作，而是一个分布，只有策略网络需要 | 高斯分布，初始标准差 1.0 |

两个网络的结构：

| 网络 | 输入 | 隐藏层 | 输出 | 参数个数 |
| --- | --- | --- | --- | --- |
| 策略网络 | 480 | 512 → 256 → 128 | 29 个动作均值，另有 29 个标准差参数 | 414,266 |
| 价值网络 | 495 | 512 → 256 → 128 | 1 个价值估计 | 418,305 |

参数个数按“输入 × 输出 + 偏置”逐层相加得到，例如策略网络第一层是 480 × 512 + 512 = 246,272。

**高斯动作分布。** 策略网络输出 29 个均值 μ，另有 29 个可学习的标准差 σ，初值是 `init_std=1.0`。训练采样时，每个动作从 N(μ, σ²) 中抽取，这就是第 12 章说的探索噪声：同样的观测，每次执行的动作略有不同，训练才能比较哪种动作更好。σ 随训练更新：本机一次正式训练的检查点里，σ 的平均值在第 0、100、200、300 次迭代分别是 0.996、0.547、0.441、0.510，总体变小，但不是单调下降；到第 9998 次迭代是 0.305。策略演示和导出的网络只输出均值 μ，不再采样。

σ = 1 的含义要结合第 11 章：动作乘 0.25 才是角度变化，所以初始探索相当于在每个关节的目标角上加标准差 0.25 rad 的随机扰动，幅度不小。

## 4. PPO 怎样更新

### 4.1 回报与优势

本节的参数都在 `G1PPORunnerCfg` 的 `algorithm` 字段里，由官方的 `RslRlPpoAlgorithmCfg`（来自 `isaaclab_rl.rsl_rl`）配置，交给 RSL-RL 的 PPO 算法类使用（RSL-RL 包的 `rsl_rl/algorithms/ppo.py`）。

PPO 要判断“这一步做的动作，比平均水平好多少”，这个量叫优势（advantage）。它由奖励和价值网络的估计算出：

```text
δₜ = rₜ + γ · V(sₜ₊₁) · (1 − doneₜ) − V(sₜ)          一步的“意外”：实际得分加后续估计，减去原来的估计
Aₜ = δₜ + γλ · (1 − doneₜ) · Aₜ₊₁                    优势：把后面的意外按 γλ 逐步打折累加（GAE）
回报 = Aₜ + V(sₜ)                                    价值网络的学习目标
```

式中 sₜ、rₜ 是第 t 步的状态和奖励；V(s) 是价值网络对状态 s 的估计；doneₜ 在这一步回合结束时为 1，否则为 0，结束后的估计不再计入；γ、λ 是两个系数，见下表。计算从这批数据的最后一步往前倒推。

| 参数 | 是什么 | 本例 |
| --- | --- | --- |
| `gamma` | 折扣因子：越往后的奖励打折越多，每往后一步再乘一次 γ。它决定策略有多看重远期，有效视野约 1 / (1 − γ) 步 | 0.99，约 100 步，即 2 s 仿真时间 |
| `lam` | GAE 系数 λ：越大，优势越多地使用后续步的实际奖励，偏差小、方差大；越小，越依赖价值网络的估计 | 0.95 |

第 14 章讲过超时截断与失败终止的区别在这里起作用：失败终止的那一步 done = 1，后面的价值不计入；超时截断时，RSL-RL 先把 γ · V(s) 加进这一步的奖励，补上被截掉的未来。算完后，全部优势在整批数据上归一化成均值 0、标准差 1。

### 4.2 损失与更新

每次更新把 98304 条数据打乱，分成 `num_mini_batches=4` 批，每批 24576 条；整批数据重复用 `num_learning_epochs=5` 遍。每一批算一次损失、做一次梯度下降：

```text
r = π_新(a | s) / π_旧(a | s)                                  概率比
策略损失 = −min( r · A,  clip(r, 1 − 0.2, 1 + 0.2) · A )
价值损失 = (回报 − V(s))²，使用裁剪版本时取裁剪前后的较大者
总损失 = 策略损失 + 1.0 × 价值损失 − 0.01 × 熵
```

π(a | s) 是策略在状态 s 下选中动作 a 的概率（连续动作是概率密度）；π_旧 是采这批数据时的策略，π_新 是正在更新的策略；A 是 4.1 节的优势。概率比 r 大于 1，说明更新后这个动作更容易被选中。优势为正时，策略损失鼓励 r 变大；优势为负时，鼓励 r 变小；`clip` 让 r 超出 [0.8, 1.2] 之后不再有继续改动的动力。

| 参数 | 是什么 | 本例 |
| --- | --- | --- |
| `clip_param` | 概率比的裁剪范围 [1 − ε, 1 + ε]：概率比超出这个范围后，继续朝同方向改动不再降低损失，从而限制一次更新改动策略的幅度；它是损失函数里的规则，不保证更新后概率比一定在范围内 | ε = 0.2，即 [0.8, 1.2] |
| `value_loss_coef` | 价值损失在总损失中的权重，决定训练多重视“把价值估准” | 1.0 |
| `use_clipped_value_loss` | 是否也限制价值预测一次能变多少：预测相对采样时的变化按 `clip_param` 裁剪，取裁剪前后误差的较大者 | 是 |
| `entropy_coef` | 熵奖励的系数。熵衡量分布有多“宽”，减去熵使损失更小，从而鼓励策略保留探索，不要太早变得确定 | 0.01 |
| `num_learning_epochs`、`num_mini_batches` | 一批数据重复用几遍、每遍分成几小批；每小批做一次梯度下降 | 5 遍 × 4 批 = 每次迭代 20 次梯度更新 |
| `learning_rate` | 学习率：每次梯度下降沿梯度方向走多大一步。太大容易震荡甚至发散，太小学得慢 | 初始 10⁻³ |
| `schedule`、`desired_kl` | 学习率怎样随训练调整。`"adaptive"` 在每批更新后计算新旧动作分布的 KL 散度，用它衡量策略改了多少：大于 2 × `desired_kl` 时学习率除以 1.5（不低于 10⁻⁵），小于 `desired_kl` / 2 时乘 1.5（不高于 10⁻²），否则不变 | `"adaptive"`，`desired_kl` = 0.01 |
| `max_grad_norm` | 梯度裁剪：梯度的总范数超过它时按比例缩小，防止一次更新过猛；策略网络、价值网络各自裁剪 | 1.0 |

自适应学习率和裁剪做的是同一件事：PPO 每次只用当前策略采到的数据，策略一次改太多，旧数据就不再能代表新策略。用 KL 散度直接量“改了多少”，改多了就降学习率。

## 5. 对照训练日志

RSL-RL 每次迭代打印一段日志。短训练的第 2 次迭代（编号 1）中，与本章有关的几行是：

```text
                            Total steps: 1536
                        Mean value loss: 0.5377
                    Mean surrogate loss: -0.0791
                      Mean entropy loss: 41.1358
                            Mean reward: -4.37
                    Mean episode length: 42.60
                        Mean action std: 1.00
```

| 日志项 | 含义 |
| --- | --- |
| `Total steps` | 累计采样的数据条数：32 个环境 × 24 步 × 2 次迭代 = 1536 |
| `Mean value loss` | 本次 20 次更新的平均价值损失 |
| `Mean surrogate loss` | 平均策略损失 |
| `Mean entropy loss` | 动作分布的熵。29 维、σ = 1 的高斯分布，熵是 29 × ½ln(2πe) ≈ 41.15，与日志一致，说明 σ 还几乎是初值 |
| `Mean reward` | 最近结束的回合的总奖励平均值 |
| `Mean episode length` | 最近结束的回合的平均步数；刚开始时受 `init_at_random_ep_len` 和频繁倒下影响，很短 |
| `Mean action std` | σ 的平均值 |

后面还有 `Episode_Reward/…`、`Curriculum/…`、`Metrics/…`、`Episode_Termination/…` 各行，就是任务篇各章讲过的日志项，由环境的各个管理器在重置时写出，运行器只是转打印。

## 官方参考

- [Isaac Lab v3.0.0 强化学习库封装：isaaclab_rl](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab_rl/isaaclab_rl.html)
- [RSL-RL 官方仓库](https://github.com/leggedrobotics/rsl_rl)
- [PPO 原论文：Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
