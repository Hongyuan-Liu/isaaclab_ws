"""粗糙地形任务的注册与配置组合；只构造配置对象，不启动仿真。"""

import unittest

import gymnasium as gym
import numpy as np

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

import robot_learning.tasks  # noqa: F401 -- 导入触发任务注册
from robot_learning.assets.g1 import FEET_NAMES
from robot_learning.tasks.velocity.config.g1_rough import TASK_ID
from robot_learning.tasks.velocity.config.g1_rough.env_cfg import G1RoughEnvCfg


def term_names(group) -> list[str]:
    """按声明顺序列出配置组中的项名（跳过 ObservationGroupCfg 自身的设置字段）。"""
    skip = {
        "concatenate_terms",
        "concatenate_dim",
        "enable_corruption",
        "history_length",
        "flatten_history_dim",
        "history_order",
    }
    return [k for k, v in vars(group).items() if not k.startswith("_") and k not in skip and v is not None]


class TaskCfgTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = G1RoughEnvCfg()

    def test_registration(self):
        self.assertEqual(TASK_ID, "RobotLearning-Velocity-Rough-G1")
        self.assertEqual(gym.spec(TASK_ID).entry_point, "isaaclab.envs:ManagerBasedRLEnv")

    def test_terrain_is_rough_generator(self):
        terrain = self.cfg.scene.terrain
        self.assertEqual(terrain.terrain_type, "generator")
        self.assertEqual(set(terrain.terrain_generator.sub_terrains), set(ROUGH_TERRAINS_CFG.sub_terrains))
        self.assertEqual(terrain.max_init_terrain_level, ROUGH_TERRAINS_CFG.num_rows - 1)
        self.assertTrue(terrain.terrain_generator.curriculum)

    def test_policy_observation_layout(self):
        policy = self.cfg.observations.policy
        self.assertEqual(
            term_names(policy),
            [
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
                "height_scan",
            ],
        )
        self.assertEqual((policy.history_length, policy.history_order), (5, "term"))
        self.assertEqual(policy.height_scan.clip, (-1.0, 5.0))
        self.assertEqual(policy.height_scan.params["sensor_cfg"].name, "height_scanner")

    def test_critic_sees_lin_vel_and_terrain(self):
        critic = self.cfg.observations.critic
        self.assertEqual(term_names(critic)[0], "base_lin_vel")
        self.assertIn("height_scan", term_names(critic))
        self.assertFalse(critic.enable_corruption)

    def test_scanner(self):
        s = self.cfg.scene.height_scanner
        self.assertEqual(s.prim_path, "{ENV_REGEX_NS}/Robot/torso_link")
        self.assertEqual(tuple(s.offset.pos), (0.0, 0.0, 20.0))
        self.assertEqual(s.ray_alignment, "yaw")
        self.assertEqual((s.pattern_cfg.resolution, tuple(s.pattern_cfg.size)), (0.1, (1.6, 1.0)))
        self.assertEqual(s.mesh_prim_paths, ["/World/ground"])

    def test_rewards(self):
        r = self.cfg.rewards
        self.assertEqual(r.height.params["sensor_cfg"].name, "height_scanner")
        self.assertEqual(r.clearance.params["sensor_cfg"].name, "height_scanner")
        # 踝触地时离地约 4.4 cm，目标 0.15 m 即摆动时抬脚约 10 cm，跨过 random_rough 的起伏（问题与修复记录第 16 条）。
        self.assertEqual(r.clearance.params["target_height"], 0.15)
        # 撑地脚放平（问题与修复记录第 18 条）：只看撑地脚，权重 −2。
        self.assertEqual(r.stance_foot_flat.weight, -2.0)
        self.assertEqual(r.stance_foot_flat.params["sensor_cfg"].body_names, FEET_NAMES)
        self.assertEqual((r.feet_air_time.weight, r.feet_air_time.params["threshold"]), (0.5, 0.5))

    def test_terminations(self):
        t = self.cfg.terminations
        self.assertEqual(set(term_names(t)), {"timeout", "tilt", "illegal_contact"})
        self.assertFalse(t.illegal_contact.time_out)
        self.assertEqual(t.illegal_contact.params["episode_length_threshold"], 5)

    def test_actions_and_timing(self):
        a = self.cfg.actions.joint_position
        self.assertEqual((a.joint_names, a.scale, a.use_default_offset), ([".*"], 0.25, True))
        self.assertEqual((self.cfg.sim.dt, self.cfg.decimation), (0.005, 4))

    def test_startup_randomization_is_friction_and_mass_only(self):
        # 执行器增益、电枢、质心三项随机化让续训变差（训练与验证报告第 9 节），已去掉。
        e = self.cfg.events
        self.assertEqual({k for k in term_names(e) if getattr(e, k).mode == "startup"}, {"material", "torso_mass"})

    def test_training_terrain_has_more_rough(self):
        # 20 列里粗糙地面从 4 列增加到 6 列，从几乎不摔的下台阶、下坡各让出 1 列（问题与修复记录第 18 条）。
        gen = self.cfg.scene.terrain.terrain_generator
        p = np.array([s.proportion for s in gen.sub_terrains.values()])
        p /= p.sum()
        cols = [int(np.min(np.where(i / gen.num_cols + 0.001 < np.cumsum(p))[0])) for i in range(gen.num_cols)]
        self.assertEqual(list(gen.sub_terrains)[3], "random_rough")
        self.assertEqual([cols.count(k) for k in range(len(p))], [4, 3, 4, 6, 2, 1])

    def test_play_mode_shows_scan_and_full_commands(self):
        cfg = G1RoughEnvCfg()
        cfg.play_mode()
        self.assertTrue(cfg.scene.height_scanner.debug_vis)
        self.assertEqual(cfg.commands.base_velocity.ranges, cfg.commands.base_velocity.limit_ranges)


if __name__ == "__main__":
    unittest.main()
