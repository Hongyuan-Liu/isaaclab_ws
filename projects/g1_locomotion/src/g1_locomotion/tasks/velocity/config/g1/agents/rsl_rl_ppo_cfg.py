"""PPO训练配置：采样与保存安排、策略和价值网络、优化算法参数。"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class G1PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """配置RSL-RL如何采样、训练和保存G1的PPO策略，由官方训练入口读取。

    官方RslRlOnPolicyRunnerCfg负责组织训练配置，本类为当前任务填入具体参数。
    - 顶层字段：每轮采样步数、训练迭代数、日志与保存方式。
    - obs_groups：将环境观测组分配给策略网络actor和价值网络critic。
    - actor、critic：分别配置输出动作的网络和估计未来累计奖励的网络。
    - algorithm：配置PPO怎样使用采样数据更新网络参数。

    一次训练迭代 = 每个环境采样24步，再用这些数据执行PPO更新；不是一个完整训练回合。
    """

    seed = 42                        # 训练随机种子，用于网络初始化、动作采样等随机过程。
    num_steps_per_env = 24           # 每轮更新前，每个环境采集24个环境步；4096个环境共采集98304条状态转移。
    max_iterations = 50000           # 默认训练50000轮采样与更新，可由官方训练命令的参数覆盖。
    save_interval = 100              # 每隔100个训练迭代保存模型检查点，用于续训或策略演示。
    experiment_name = "g1_velocity"  # 实验名称，用于组织logs/rsl_rl/g1_velocity下的训练运行目录。
    logger = "tensorboard"           # 将奖励、损失等训练指标写入TensorBoard日志。

    # 控制训练开始时是否随机设置各环境的回合计步数：True使首批回合在不同时间超时，False从0开始计时。
    # 这里修改的是计步数，不会先推进相应仿真时间；True时首批记录的回合可能不满20秒。
    init_at_random_ep_len = True
    # 控制环境包装器是否裁剪策略动作：None表示不裁剪，设置正数c则把输入动作限制在[-c, c]。
    # 这里不改变动作配置中的0.25缩放和默认关节角度偏置。
    clip_actions = None

    # 左侧actor、critic是算法使用的观测集合名；右侧policy、critic是ObservationsCfg定义的组名。
    # 本例actor读取480维策略观测，critic读取495维价值观测。
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    # actor：根据观测输出关节动作。官方RslRlMLPModelCfg用于配置多层全连接网络的结构和输出分布。
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],  # 三个隐藏层依次有512、256、128个神经元，输入和输出维度由环境确定。
        activation="elu",             # 各隐藏层使用ELU激活函数，使网络能表示非线性关系。
        # 控制是否额外按运行统计的均值、标准差归一化观测：False不做，True启用；不影响观测项已有的scale。
        obs_normalization=False,
        # 官方GaussianDistributionCfg配置高斯动作分布：网络输出29维均值，训练时从分布采样动作进行探索。
        # init_std=1.0是各动作维度的初始标准差，之后可随训练学习；这里的1.0不是目标关节角度。
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    # critic：估计当前状态的未来累计折扣奖励，供PPO计算优势和训练价值网络，不输出关节动作。
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],  # 使用同样大小的三个隐藏层，但网络参数与actor独立。
        activation="elu",
        obs_normalization=False,      # 控制额外的观测归一化：False关闭，True启用运行均值和标准差归一化。
    )

    # algorithm：配置怎样更新策略和价值网络；官方RslRlPpoAlgorithmCfg保存PPO的优化参数。
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,          # 价值预测误差在总训练损失中的权重，不是环境奖励权重。
        # 控制价值损失是否使用裁剪版本：True同时计算原始预测和裁剪预测的误差并取较大者，
        # False只计算原始预测误差；裁剪版本使用下面的clip_param限制预测变化后再计算损失，不直接截断网络输出。
        use_clipped_value_loss=True,
        # 概率比 = 新策略对已采样动作的概率 / 采样时旧策略对该动作的概率。
        # 策略损失比较“原始概率比×优势”与“裁剪到[0.8, 1.2]的概率比×优势”，采用较小的值。
        # 这是损失函数的裁剪规则，不保证更新后的实际概率比一定处于该范围。
        clip_param=0.2,
        entropy_coef=0.01,            # 动作分布熵在损失中的系数，鼓励保留探索；不是直接加到动作上的噪声幅度。
        num_learning_epochs=5,        # 每轮采集的数据重复用于训练5遍。
        num_mini_batches=4,           # 每遍把采集数据分成4批，合计每轮执行5×4=20次梯度更新。
        learning_rate=1e-3,           # 优化器的初始学习率0.001，控制每次参数更新的步幅。
        schedule="adaptive",          # 用KL散度衡量新旧动作分布的差异，并调整学习率：变化过大就降低，过小则提高。
        gamma=0.99,                   # 奖励折扣因子：每往后一个环境步，奖励再乘0.99，越接近1越重视远期奖励。
        lam=0.95,                     # 广义优势估计(GAE)系数：用多步误差估计动作比预期好多少，越大越多结合后续步的误差信息。
        desired_kl=0.01,              # KL目标值；adaptive在KL>0.02时降低学习率，0<KL<0.005时提高，否则保持。
        max_grad_norm=1.0,            # 分别限制actor、critic梯度的总范数到1.0，防止过大的梯度更新；不限制网络参数值。
    )
