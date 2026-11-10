import unittest

import gymnasium as gym

import g1_locomotion.tasks  # noqa: F401 -- 导入触发本工程Gym任务注册。
from g1_locomotion.tasks.velocity.config.g1 import TASK_ID
from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


class RegistrationTests(unittest.TestCase):
    def test_registration_and_config(self):
        self.assertEqual(gym.spec(TASK_ID).entry_point, "isaaclab.envs:ManagerBasedRLEnv")
        cfg = G1VelocityEnvCfg()
        self.assertEqual(cfg.observations.policy.history_length, 5)
        self.assertEqual(cfg.observations.policy.history_order, "term")
        self.assertTrue(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertEqual(cfg.actions.joint_position.joint_names, [".*"])
