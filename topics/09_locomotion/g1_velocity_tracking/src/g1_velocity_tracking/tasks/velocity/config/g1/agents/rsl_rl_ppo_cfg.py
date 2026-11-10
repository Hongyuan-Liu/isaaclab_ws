"""PPO训练设置：采样长度、策略/价值网络与优化参数。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
                            # Runner配置：每轮先采样，再用这批数据更新网络。
    num_steps_per_env = 24  # 每个副本每轮采样24个环境步，即0.48s仿真时间。
    max_iterations = 500    # 本次采样与更新轮数，不是回合数。
    save_interval = 50      # 每隔50轮保存检查点，结束时也会保存。
    experiment_name = 'g1_velocity'
    logger = 'tensorboard'  # 写本地TensorBoard事件文件，无需外部账号。
    seed = 42
    init_at_random_ep_len = False  # 从真实回合起点统计，不随机伪造初始回合长度。
    clip_actions = 1.0             # Wrapper先将raw动作裁到[-1,1]，然后进入环境动作转换。
    obs_groups = {'actor': ['policy'], 'critic': ['policy']}

  # Actor：接收85维观测，输出12维高斯动作分布；初始std=.5用于探索。
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation='elu',
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
  # Critic：同样读取policy组，但输出一个状态价值，不输出关节目标。
    critic = RslRlMLPModelCfg(hidden_dims=[128, 128], activation='elu', obs_normalization=True)

  # PPO：重复学习本轮数据；clip_param限制策略目标中的概率比，不是动作限幅。
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,          # 价值预测损失的权重。
        use_clipped_value_loss=True,  # 对价值预测更新使用裁剪损失。
        clip_param=0.2,               # PPO概率比裁剪幅度。
        entropy_coef=0.005,           # 熵奖励系数，鼓励探索。
        num_learning_epochs=5,        # 每轮数据重复学习5遍。
        num_mini_batches=4,           # 每遍拆为4个小批次。
        learning_rate=1.0e-3,         # 初始学习率；续训时恢复优化器中的学习率。
        schedule='adaptive',          # 根据新旧策略KL散度调整学习率。
        gamma=0.99,                   # 未来奖励的折扣因子。
        lam=0.95,                     # GAE优势估计参数。
        desired_kl=0.01,              # 自适应学习率参考的目标KL散度。
        max_grad_norm=1.0,            # 梯度范数裁剪上限。
    )
