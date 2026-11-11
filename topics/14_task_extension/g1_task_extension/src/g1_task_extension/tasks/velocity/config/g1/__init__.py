"""Gym注册只提供任务查找，不启动仿真或训练。"""

import gymnasium as gym

TASK_ID = "G1TaskExtension-Velocity-G1"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1VelocityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg",
    },
)

gym.register(
    id="G1TaskExtension-Standing-G1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.standing_env_cfg:G1StandingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.standing_ppo_cfg:G1StandingPPORunnerCfg",
    },
)
