"""可选Gym查找入口；配置与环境仍可直接构造。"""

import gymnasium as gym


gym.register(
    id='G1StandingTraining-Stand-G1',
    entry_point='isaaclab.envs:ManagerBasedRLEnv',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.env_cfg:G1StandingEnvCfg',
        'rsl_rl_cfg_entry_point': f'{__name__}.agents.rsl_rl_ppo_cfg:PPORunnerCfg',
    },
)
