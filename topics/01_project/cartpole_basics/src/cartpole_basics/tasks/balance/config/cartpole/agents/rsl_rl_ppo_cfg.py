# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole 的 RSL-RL PPO 训练配置：采样、策略/价值网络和算法参数。"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 每轮先收集 num_envs × 16 条交互数据，再用这些数据更新网络。
    num_steps_per_env = 16               # 每个副本每轮采样的环境步数，不是物理子步数。
    max_iterations = 150                 # 采样与网络更新共进行多少轮，不是回合数。
    save_interval = 50                   # 每隔多少轮保存一次训练检查点。
    experiment_name = "cartpole_direct"  # 实验日志目录名，不决定环境的工作流类型。
    # actor（策略）和 critic（价值估计）都读取环境提供的 policy 观测组。
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    # 策略网络：根据观测生成动作分布，训练采样时从该分布抽取动作。
    actor = RslRlMLPModelCfg(
        hidden_dims=[32, 32],     # 两层隐藏层，每层 32 个神经元。
        activation="elu",         # 隐藏层激活函数。
        obs_normalization=False,  # 不在网络输入端额外做观测归一化。
        # 高斯动作分布的初始标准差为 1.0，用于探索，不是动作幅度上限。
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    # 价值网络：估计当前观测下的未来折扣回报，辅助策略更新。
    critic = RslRlMLPModelCfg(
        hidden_dims=[32, 32],
        activation="elu",
        obs_normalization=False,
    )
    # PPO 如何利用采样数据更新网络。
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,          # 价值预测损失的权重。
        use_clipped_value_loss=True,  # 对价值预测的更新使用裁剪损失。
        clip_param=0.2,               # 策略目标中概率比的裁剪幅度，不是动作限幅。
        entropy_coef=0.005,           # 熵奖励系数，鼓励保留探索。
        num_learning_epochs=5,        # 每轮采样数据重复学习 5 遍。
        num_mini_batches=4,           # 每遍将数据分成 4 个小批次更新。
        learning_rate=1.0e-3,         # 初始学习率。
        schedule="adaptive",          # 根据新旧策略的 KL 散度自适应调整学习率。
        gamma=0.99,                   # 回报折扣因子，控制未来奖励的权重。
        lam=0.95,                     # GAE 优势估计参数，调节估计的偏差与方差。
        desired_kl=0.01,              # 自适应学习率参考的目标 KL 散度。
        max_grad_norm=1.0,            # 梯度范数裁剪上限，限制过大的梯度。
    )
