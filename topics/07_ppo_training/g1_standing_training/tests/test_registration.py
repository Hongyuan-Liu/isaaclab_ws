"""检查任务登记的环境和算法配置引用。"""

import gymnasium as gym
import g1_standing_training.tasks


def test_task_registrations():
    spec = gym.spec('G1StandingTraining-Stand-G1')
    assert spec.entry_point == 'isaaclab.envs:ManagerBasedRLEnv'
    assert spec.kwargs['env_cfg_entry_point'].endswith('.env_cfg:G1StandingEnvCfg')
    assert spec.kwargs['rsl_rl_cfg_entry_point'].endswith('.agents.rsl_rl_ppo_cfg:PPORunnerCfg')
