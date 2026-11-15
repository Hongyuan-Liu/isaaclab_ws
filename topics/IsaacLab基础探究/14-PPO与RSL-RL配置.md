# PPO 与 RSL-RL 配置

任务篇六章把环境的侧面讲完了：命令给出目标、动作变成关节角、观测喂给网络、奖励打分、终止收尾、课程调难度。但学习侧一直是黑盒：第 9 章动作链的起点写着"网络输出的 29 个原始数"，这 29 个数从哪个网络来、网络有几层、输出的是动作还是别的、谁拿环境给的分数去改网络参数——都没讲。这一章打开它。

核心问题一句话：一次训练迭代里，谁收集数据、网络长什么样、PPO 按什么规则更新网络？答案集中在 `src/g1_locomotion/tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py`：类 `G1PPORunnerCfg` 不写任何计算，只声明学习侧的安排——每轮采多少数据、观测怎样接给网络、两个网络的结构、更新算法的参数。执行者是学习库 RSL-RL（第 2 章组件表里与 Isaac Lab 搭配的那一项，本机装 5.5.1），算法是它实现的 PPO（Proximal Policy Optimization，近端策略优化）。第 4 章的职责地图把"算法"指到这个文件，本章逐项读它。

本章不运行仿真：一轮采多少条转移、更新多少次、裁剪范围多宽，都能从配置和源码推导，没有需要启动训练才能看到的结论。导读：第 1 节看配置全貌与顶层字段；第 2 节算清"一次迭代"的含义；第 3 节讲 `obs_groups` 怎样把第 10 章的两组观测接给两个网络；第 4 节拆网络结构和高斯输出分布；第 5 节逐项读 PPO 的更新参数；第 6 节讲 `init_at_random_ep_len` 这个起点开关。练习和完成标准在最后，参数集中列在文末。

下文的工程路径省略前缀 `projects/g1_locomotion/`，从工程根目录写起；RSL-RL 的行为摘自本机安装的 5.5.1 源码，Isaac Lab 的接口摘自本地 v3.0.0 官方源码，摘录时用 `...` 略去与当前机制无关的行，保留的语句严格按源码顺序排列。

## 1. 全貌：一个配置类声明训练的四个方面

先交代这份配置从哪里被用起来。第 4 章讲过，任务注册项里除了环境配置入口，还有一个字符串入口 `rsl_rl_cfg_entry_point`，指向 `tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg:G1PPORunnerCfg`。官方训练命令按任务 ID 解析这个字符串，导入并实例化该类，作为学习侧的配置；它与环境配置相互独立，改动奖励不需要动这里，反之亦然。

`G1PPORunnerCfg` 继承官方 `RslRlOnPolicyRunnerCfg`。类名里的 **on-policy（在线策略）**是一类算法的统称：训练数据必须由当前策略自己采样产生，一批数据更新完就丢弃，不能攒着旧策略的数据反复用——PPO 属于这类。与之相对的 off-policy 算法可以复用历史数据，本工程不用。完整配置（省去逐项中文注释）：

```python
@configclass
class G1PPORunnerCfg(RslRlOnPolicyRunnerCfg):

    seed = 42
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = "g1_velocity"
    logger = "tensorboard"

    init_at_random_ep_len = True
    clip_actions = None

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

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
```

四块各管一面：顶层字段管采样节奏与保存安排，`obs_groups` 管观测接线，`actor`/`critic` 管两个网络，`algorithm` 管更新规则。这份类只做声明——网络、优化器、数据缓冲都在训练启动时才构造，配置文件里没有任何对象被创建（第 4 章"配置 ≠ 运行对象"）。

顶层字段逐个过一遍。**`seed=42`** 是实验随机种子：训练入口把它传给环境并统一设置随机源，网络初始化、动作采样、命令与初态抽样的结果由此可以复现；官方训练命令的 `--seed` 选项可以覆盖它。**`num_steps_per_env=24`** 决定一轮迭代采多少数据，第 2 节展开。**`max_iterations=50000`** 是"采样加更新"的轮数上限，同样可被命令行的 `--max_iterations` 覆盖——工程的短跑检查就靠它把轮数压到个位。**`save_interval=100`** 每 100 轮保存一个检查点 `model_N.pt`，跑满 50000 轮共约 500 个。**`experiment_name="g1_velocity"`** 决定日志落在 `logs/rsl_rl/g1_velocity/` 下（第 4 章讲过的目录结构）。**`logger="tensorboard"`** 把奖励、损失等指标写进 TensorBoard 事件文件。

剩下两个开关各有一节：`clip_actions` 放到第 5 节与 `clip_param` 就近区分，`init_at_random_ep_len` 是第 6 节的主题。

## 2. 一次迭代：24 个环境步 × 4096 个环境

训练按**迭代**计数。一轮迭代分两段：先采样，后更新。采样段里，4096 个并行环境各自走 24 个环境步；每步策略网络按第 4 节的分布算出 29 维动作，环境按第 7 章的步序照常运转——动作处理、四个物理步、终止、奖励、重置、观测，训练不改变环境的任何执行方式。更新段里，PPO 用这批数据修改网络参数；下一轮迭代用改过的网络继续采。

数量账：24 步 × 4096 个环境 = **98304 条状态转移**。一条转移记录一次交互的核心数据——观测（命令已在观测里）、动作、奖励、是否结束，对应第 1 章五类数据中的四类。每个环境每轮走 24 × 0.02 s = 0.48 s 仿真时间。

"迭代"和"回合"是两套计数，别混。回合以环境的生死计，上限 1000 个环境步（第 12 章：20 s ÷ 0.02 s）；一轮迭代只有 24 步，远不满一个回合——一个从不失败的环境要跨约 42 轮迭代才走满 1000 步（1000 ÷ 24 ≈ 41.7），提前失败的环境更短。`max_iterations=50000` 折合每个环境 120 万个环境步、24000 s 仿真时间（不计提前失败）。

## 3. obs_groups：把第 10 章的两组观测接给两个网络

```python
obs_groups = {"actor": ["policy"], "critic": ["critic"]}
```

左侧 `actor`、`critic` 是算法侧预定义的两个观测集合名；右侧 `policy`、`critic` 是第 10 章观测配置定义的组名。构造网络时按这张表接线：**actor 的输入是 policy 组的 480 维，critic 的输入是 critic 组的 495 维**。组名两边必须一致——第 3 章打印的观测空间里那两个名字，右边这列就是它们的出处。右侧是列表，可以并列多个组（官方示例把图像组也接给 actor）；本例各接一组。

两组输入不同，是第 10 章讲过的**非对称 actor-critic**：critic 比 actor 多读 3 维根部线速度（每帧 3 维，5 帧历史共 15 维，即 495−480），整组不加观测噪声。当时只讲了输入侧，这里补上输出侧和用途。两个网络的名字对应两种角色：

- **actor（策略网络）**输出 29 个数——动作分布的均值，经第 9 章的链路（乘 0.25、加默认角、PD 驱动）变成关节目标。它是唯一进环境的网络，训练之外的演示、导出加载的也是它。
- **critic（价值网络）**输出每个环境 1 个标量——**价值估计 V(s)**，含义是"从当前状态出发、按当前策略继续走，未来折扣累计奖励的期望"。它不输出动作、不进环境，只在学习内部使用：PPO 拿它当参照，判断一步的实际结果比预期好多少（第 5 节的优势）。

构造时输出维度自动对上：actor 的输出宽度取环境的动作数 29，critic 固定为 1——都不需要在这份配置里写。

## 4. 两个网络与高斯输出分布

结构：actor 是 480 → 512 → 256 → 128 → 29 的全连接网络，critic 是 495 → 512 → 256 → 128 → 1。相邻层之间用 **ELU** 激活，输出层不加激活。两个网络结构相同、参数各自独立。没有激活函数的话，多层线性层叠起来仍等价于一层线性变换，表达不了"关节角、姿态到合理动作"这类非线性关系；ELU 在正区是恒等、负区平滑趋近一个小负值，相比 ReLU 在 0 处不折断、负区保留小梯度。输出层不设激活，因为均值和价值都可以是任意实数。

`obs_normalization=False`：模型内部一个可选的观测归一化开关——启用时按运行统计的均值和标准差把输入归一。本例关闭，网络输入就是第 10 章处理完的 480/495 维；各项配置里的 `scale` 照常生效，这个开关管不到它们。

**actor 的输出不是动作，是分布的均值。**`distribution_cfg` 声明一个 29 维对角高斯分布：均值来自网络的 29 维输出；标准差是另外 29 个**可学习参数**，初始值 `init_std=1.0`，与观测无关——对任何输入都是同一组标准差，训练中随梯度更新。训练采样时，动作 = 均值 + 标准差 × 标准高斯噪声；第 10 章第 6 节说策略探索噪声"由算法配置控制"、当时没展开具体形式，源头就是这里。模型前向默认输出均值，采样只在训练需要时进行；导出的网络取均值。critic 没配 `distribution_cfg`，输出就是回归值，没有分布。

`init_std=1.0` 容易被读成"目标关节角 1.0 rad"——不是。1 rad 的目标角经第 9 章 0.25 缩放意味着默认角 +0.25 rad（第 1 章的例子），而 `init_std` 是分布在**原始动作空间**的标准差：初始时网络输出还没学到任何东西，均值接近 0、标准差 1.0，采样出的原始动作大致散布在 ±1 量级，乘 0.25 后对应默认角 ±0.25 rad 的探索幅度。两个数连量纲都不挨着。

## 5. PPO 的更新：一轮数据改 20 次网络

更新次数先算出来：`num_learning_epochs=5`、`num_mini_batches=4`。把一轮的 98304 条转移平铺后分成 4 个小批，每批 98304 ÷ 4 = **24576 条**；整套数据重复过 5 遍，共 5 × 4 = **20 次梯度更新**。一轮迭代的完整账目：采 98304 条 → 20 次更新 → 数据丢弃（on-policy，用完即清）。20 次更新共用同一个优化器——一个 Adam 同时持有 actor 和 critic 的全部参数，学习率对两者相同。

更新改的是三项损失的加权和（摘自 RSL-RL 5.5.1 的 `PPO.update`，略去与机制无关的行）：

```python
ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
surrogate = -torch.squeeze(batch.advantages) * ratio
surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
...
loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
```

逐项拆开。

**概率比与 `clip_param=0.2`。**`ratio` 是同一个动作在两个策略下的概率比：新策略（正在更新）对当时那个动作的概率密度，除以采样时旧策略的概率密度；大于 1 表示更新后的策略更倾向选这个动作。策略目标是"优势 × 概率比"——优势为正的动作希望比例变大，为负的希望变小。损失里把概率比先 clamp 到 [1 − 0.2, 1 + 0.2] = **[0.8, 1.2]** 再算一份目标，两份候选取目标较小的那份（源码对两个取负后的项取 `max`，即保守的那份）。两点就近区分：

- 裁的是**损失里的比例**，不是动作本身——没有哪个动作因 `clip_param` 被截断。动作侧真正的裁剪开关是顶层 `clip_actions`，本例 `None`：环境包装器收到动作后原样转交，不做任何 clamp。它也不影响第 9 章的 0.25 缩放——缩放是线性变换，从来不是裁剪，原始动作多大都能乘。
- 它**不保证**更新后的实际概率比落在 [0.8, 1.2]——一轮 20 次更新累计下来策略可以走远。这条规则限制的是每次更新里"被计入的目标收益"：比例出界时，朝同方向继续加大比例不再有回报，防止一步把策略改得离采样分布太远。

**优势从哪来：`gamma=0.99` 与 `lam=0.95`。**PPO 用 **GAE（广义优势估计）**算优势：先由 critic 的价值估计算每步的 TD 误差——`delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)`，即"实际奖励加下一步估值，与当前估值之差"；再沿时间反向递推 `A_t = delta_t + gamma * lam * A_{t+1}`。`gamma` 是折扣因子，每往后一步奖励和价值的权重乘 0.99，越接近 1 越重视远期；`lam` 控制优势里往后看多远——越大越倚重后续多步的误差，越小越接近单步 TD。优势的直观含义：这一步的结果比 critic 的预期好多少。递推里失败终止的环境下一步价值记 0；**超时截断**的环境（第 12 章的 time_out）源码里会在该步奖励上补 `gamma * V(s_t)`——补的是**当前步**的估值：采样时 critic 在 env.step 之前用当步观测算出 V(s_t)、随转移一起存下，补值用的正是这份存值，不是 delta_t 公式里下一步的 V(s_{t+1})。超时不是失败，回合之后仍有价值，这条补值避免把"走满 20 s"当成坏事学。优势算完对整批数据做标准化。

**价值损失与 `value_loss_coef=1.0`。**critic 的回归目标是折扣累计回报 `R_t`，由同一套递推从环境奖励折出来。损失取 `(V - R)²`；`use_clipped_value_loss=True` 时再算一份"把新旧价值之差 clamp 到 ±0.2 后"的误差，两份取较大者——与策略损失同一思路，防 critic 一步跳太远。`value_loss_coef=1.0` 是价值损失在总损失里的权重。容易混的一点：它**不是环境奖励的权重**——奖励权重在第 11 章 `rewards_cfg`，两套权重互不相见；环境不给价值网络打分，价值网络学的"标准答案" `R_t` 由 `gamma` 从环境奖励折算出来。

**`entropy_coef=0.01`：熵奖金。**总损失减去 0.01 × 动作分布的熵。熵衡量分布摊开的程度：熵高，采样敢试不同动作；熵低，分布收拢到少数动作。损失里减熵等价于奖励探索，防止策略过早收敛到一招。就近区分：它**不是**"往动作上加 0.01 的噪声"——动作的随机幅度由第 4 节那 29 个标准差参数决定；熵系数只是拉扯它们的方向之一，分布若收得太快、熵太低，这项损失就把参数往摊开的方向拽。

**`learning_rate=1e-3` 与 `schedule="adaptive"`。**1e-3 是初始学习率，控制每次参数更新的步幅。`adaptive` 按新旧动作分布的差异调：每个小批上都重算一次两个分布的平均 **KL 散度**（衡量分布差异的量，均值和标准差都接近就小），与 `desired_kl=0.01` 比较——KL > 0.02（目标的 2 倍）时学习率除以 1.5，下限 1e-5；0 < KL < 0.005（目标的一半）时乘 1.5，上限 1e-2；其间保持。含义：策略一步变得太快就收油门，太慢就踩油门，让每批更新新旧分布的差距盯在 0.01 附近。

**`max_grad_norm=1.0`：梯度裁剪。**反向传播之后、优化器步进之前，把 actor 的全部参数梯度的整体范数、critic 的全部参数梯度的整体范数**各自**算一遍，超过 1.0 就等比例缩小。防个别异常批把参数推出正常范围。它限制的是梯度，不是参数值本身——训练后的网络权重可以远大于 1。

## 6. init_at_random_ep_len：让首批回合错峰超时

`init_at_random_ep_len=True` 只在训练开始时生效一次：把每个环境的回合计步缓冲设成 0～999 的随机整数。**只改计数，不推进任何仿真**——机器人不会被"快进"几百步，初始状态仍由 reset 事件采样，这一项只动数字。

效果用反面想最清楚。若从 0 开始计，4096 个环境会在同一个全局步上集体走满 1000 步、集体超时重置，回合边界全部对齐；随机化之后，各环境先后错峰超时。源码注释写明这是为探索服务：错峰让训练早期的数据里回合长短不一、重置时机散开。一个读日志要知道的副作用：前 1000 个全局步里记录的回合多数不满 20 s——这是计步起点造成的，不代表策略差。官方字段说明还给出一个反面用法：若要求课程最先记录的成绩来自完整回合，应把它设为 False；本工程保持默认 True。

## 7. 练习

1. 算账：一轮迭代采多少条转移？分成 4 个小批后每批多少条？一轮里优化器步进多少次？一个从不失败的环境跑满 50000 轮，累计走多少仿真秒？
2. 迭代与回合：一个从未失败的环境第一次超时发生在第几轮迭代内？超时那一刻全局步数是多少？它这一回合走满 1000 步了吗？
3. 归属：`clip_param`、`clip_actions`、`entropy_coef`、`init_std`——哪个可能限制动作的取值范围？哪个影响学习率？哪个决定训练时动作的随机幅度？哪个与动作无关、只出现在损失函数里？
4. 语义：把 `gamma` 从 0.99 改成 0.9，价值估计更看重近期还是远期奖励？`value_loss_coef` 改成 2.0，环境每步的奖励会变吗？什么会变？
5. 陷阱："熵系数 0.01，所以每个动作被加了 0.01 的噪声"——错在哪？训练后期动作比初期明显"果断"，最可能是什么量在变小？
6. 边界：`init_at_random_ep_len=True` 时，TensorBoard 里前 1000 步的回合奖励普遍偏低，为什么？这能推出策略不好吗？

## 8. 完成标准

- 能复算一轮迭代：24 步 × 4096 环境 = 98304 条转移，每小批 24576 条，5 × 4 = 20 次梯度更新；说清迭代与回合是两套计数、一轮迭代远不满一个回合。
- 能说清 `obs_groups` 的接线与两个网络的输入输出：actor 吃 policy 组 480 维、输出 29 维动作均值；critic 吃 critic 组 495 维、输出 1 维价值估计 V(s)；critic 只在学习内部使用。
- 能讲网络与分布：512/256/128 三层与 ELU；均值来自网络输出，标准差是 29 个可学习参数（init_std=1.0、与观测无关）；训练采样、前向默认与导出取均值；`init_std` 不是目标关节角。
- 能逐项说 PPO 参数：概率比与 [0.8, 1.2] 的损失裁剪（不是动作裁剪、不保证实际比例在界内）；`value_loss_coef` 是损失权重不是奖励权重；熵系数奖励分布摊开、不是加噪声；gamma/lam 在 GAE 里的角色与超时回合的补值；adaptive 按 KL > 0.02 降、0 < KL < 0.005 升、上下限 1e-5/1e-2；`max_grad_norm` 裁的是梯度范数不是参数值。
- 能说清 `init_at_random_ep_len` 只改计步缓冲、不推进仿真，作用是让首批回合错峰超时，前 1000 步的回合记录因此多数不满 20 s。

## 9. 参数查阅

### 9.1 顶层字段（RslRlOnPolicyRunnerCfg 一侧）

| 字段 | 本例取值 | 含义 |
| --- | --- | --- |
| `seed` | 42 | 实验随机种子；训练入口传给环境并统一设置随机源，命令行 `--seed` 可覆盖 |
| `num_steps_per_env` | 24 | 每轮迭代每个环境采样的环境步数 |
| `max_iterations` | 50000 | 采样加更新的轮数上限；命令行 `--max_iterations` 可覆盖 |
| `save_interval` | 100 | 每多少轮保存检查点 `model_N.pt` |
| `experiment_name` | `"g1_velocity"` | 日志目录名：`logs/rsl_rl/g1_velocity/` |
| `logger` | `"tensorboard"` | 训练指标写入 TensorBoard |
| `clip_actions` | `None` | 环境包装器一侧的动作裁剪；正数 c 把输入动作 clamp 到 [-c, c]，None 不裁剪，也不影响动作配置的缩放与偏置 |
| `init_at_random_ep_len` | `True` | 训练开始时把各环境回合计步设为 0～999 随机值，只改计数、不推进仿真 |
| `obs_groups` | 见第 3 节 | 算法侧观测集合到环境观测组的映射 |

### 9.2 网络字段（RslRlMLPModelCfg）

| 字段 | actor | critic | 含义 |
| --- | --- | --- | --- |
| `hidden_dims` | [512, 256, 128] | [512, 256, 128] | 隐藏层宽度；输入 480/495 维，输出 29 维均值 / 1 维价值 |
| `activation` | `"elu"` | `"elu"` | 隐藏层激活函数 |
| `obs_normalization` | `False` | `False` | 模型内部按运行统计的观测归一化，关闭；不影响观测项的 `scale` |
| `distribution_cfg` | 高斯，`init_std=1.0` | 无 | actor 输出分布：均值来自网络，标准差为可学习参数；critic 直接回归 |

### 9.3 算法字段（RslRlPpoAlgorithmCfg）

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `num_learning_epochs` | 5 | 一轮数据重复训练的遍数 |
| `num_mini_batches` | 4 | 每遍数据分成的小批数；合计每轮 5 × 4 = 20 次梯度更新，每批 24576 条转移 |
| `learning_rate` | 1e-3 | 初始学习率，Adam 同时更新 actor 与 critic |
| `schedule` | `"adaptive"` | 按 KL 散度自适应调整学习率 |
| `desired_kl` | 0.01 | KL 目标；KL > 0.02 学习率除 1.5（下限 1e-5），0 < KL < 0.005 乘 1.5（上限 1e-2） |
| `gamma` | 0.99 | 奖励折扣因子，也用于 GAE 与超时回合的补值 |
| `lam` | 0.95 | GAE 系数，控制优势回看的步数 |
| `clip_param` | 0.2 | 概率比裁剪到 [0.8, 1.2]，也用于裁剪版价值损失；不裁动作 |
| `value_loss_coef` | 1.0 | 价值损失在总损失中的权重，不是环境奖励权重 |
| `use_clipped_value_loss` | `True` | 价值损失取原始与裁剪两份误差中的较大者 |
| `entropy_coef` | 0.01 | 熵奖金系数，鼓励动作分布保留探索；不是动作噪声幅度 |
| `max_grad_norm` | 1.0 | actor、critic 梯度范数各自的上限；不限制参数值 |

## 10. 官方参考资料

| 官方资料 | 适合查阅的内容 |
| --- | --- |
| [Isaac Lab v3.0.0 RSL-RL 接口配置源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py) | 核对 `RslRlOnPolicyRunnerCfg`、`RslRlMLPModelCfg`、`RslRlPpoAlgorithmCfg` 的字段与默认值、`obs_groups` 的映射约定 |
| [Isaac Lab v3.0.0 RSL-RL 环境包装器源码](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py) | 核对 `clip_actions` 的裁剪位置、`episode_length_buf` 的 setter（随机初值的写入通道）、`time_outs` 的传递 |
| [RSL-RL 官方仓库](https://github.com/leggedrobotics/rsl_rl) | `PPO.update` 的损失计算、自适应学习率、梯度裁剪与 `OnPolicyRunner.learn` 的采样循环（本机安装 5.5.1） |
| [PPO 论文（Schulman 等，2017）](https://arxiv.org/abs/1707.06347) | 裁剪替代目标的原始出处 |
| [GAE 论文（Schulman 等，2015）](https://arxiv.org/abs/1506.02438) | `gamma` 与 `lam` 在优势估计中的推导 |
