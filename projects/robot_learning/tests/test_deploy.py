"""部署配置：从任务配置生成 sim2sim 需要的参数，并与训练快照核对。"""

import unittest

import numpy as np

from isaaclab.utils.dict import class_to_dict

from robot_learning.assets.g1 import JOINT_NAMES
from robot_learning.deploy import build_deploy_config, check_against_snapshot
from robot_learning.tasks.velocity.config.g1_rough.env_cfg import G1RoughEnvCfg


class DeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deploy = build_deploy_config(G1RoughEnvCfg())

    def test_gains_follow_joint_order(self):
        d = self.deploy
        j = d["joint_names"].index
        self.assertEqual(d["joint_names"], JOINT_NAMES)
        self.assertEqual((d["kp"][j("left_knee_joint")], d["kd"][j("left_knee_joint")]), (150.0, 4.0))
        self.assertEqual(d["kp"][j("waist_yaw_joint")], 200.0)
        self.assertEqual(d["kd"][j("left_ankle_roll_joint")], 2.0)
        self.assertEqual(d["effort_limit"][j("left_wrist_yaw_joint")], 5.0)
        self.assertEqual(d["effort_limit"][j("right_knee_joint")], 139.0)
        self.assertEqual(d["armature"], [0.01] * 29)
        self.assertEqual(d["default_joint_pos"][j("left_elbow_joint")], 0.97)
        self.assertEqual(d["default_joint_pos"][j("right_shoulder_roll_joint")], -0.25)
        self.assertEqual(d["default_joint_pos"][j("waist_yaw_joint")], 0.0)

    def test_timing_and_action(self):
        d = self.deploy
        self.assertEqual((d["sim_dt"], d["decimation"], d["action_scale"]), (0.005, 4, 0.25))

    def test_observation_dims(self):
        obs = self.deploy["observations"]
        self.assertEqual([o["dim"] for o in obs], [3, 3, 3, 29, 29, 29, 187])
        self.assertEqual(sum(o["dim"] * o["history_length"] for o in obs), 1415)
        self.assertEqual(obs[0]["scale"], 0.2)
        self.assertEqual(obs[-1]["clip"], [-1.0, 5.0])
        self.assertEqual(self.deploy["history_order"], "term")

    def test_ray_order_matches_isaac_grid(self):
        scan = self.deploy["height_scan"]
        rays = scan["ray_xy"]
        self.assertEqual(len(rays), 187)
        np.testing.assert_allclose(rays[0], [-0.8, -0.5], atol=1e-6)
        np.testing.assert_allclose(rays[1], [-0.7, -0.5], atol=1e-6)  # x 变化最快
        np.testing.assert_allclose(rays[17], [-0.8, -0.4], atol=1e-6)
        self.assertEqual((scan["body"], scan["offset_z"], scan["offset"]), ("torso_link", 20.0, 0.5))

    def test_command_ranges(self):
        self.assertEqual(self.deploy["command_ranges"]["lin_vel_x"], [-0.5, 1.0])

    def test_snapshot_match_passes(self):
        check_against_snapshot(self.deploy, class_to_dict(G1RoughEnvCfg()))

    def test_snapshot_scan_size_mismatch_raises(self):
        snapshot = class_to_dict(G1RoughEnvCfg())
        snapshot["scene"]["height_scanner"]["pattern_cfg"]["size"] = [2.0, 1.0]
        with self.assertRaisesRegex(ValueError, "scan size"):
            check_against_snapshot(self.deploy, snapshot)

    def test_snapshot_mismatch_raises(self):
        snapshot = class_to_dict(G1RoughEnvCfg())
        snapshot["observations"]["policy"]["history_length"] = 3
        with self.assertRaisesRegex(ValueError, "history_length"):
            check_against_snapshot(self.deploy, snapshot)


if __name__ == "__main__":
    unittest.main()
