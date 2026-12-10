"""G1 粗糙地形速度任务的 Gym 注册。"""

import gymnasium as gym

TASK_ID = "RobotLearning-Velocity-Rough-G1"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)
