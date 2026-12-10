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

    def test_command_ranges_are_what_training_reaches(self):
        # 线速度课程把 vx、vy 放宽到 limit_ranges；偏航课程不动，始终是初始范围 ±0.1。
        ranges = self.deploy["command_ranges"]
        self.assertEqual((ranges["lin_vel_x"], ranges["lin_vel_y"]), ([-0.5, 1.0], [-0.3, 0.3]))
        self.assertEqual(ranges["ang_vel_z"], [-0.1, 0.1])

    def snapshot(self):
        return class_to_dict(G1RoughEnvCfg())

    def assert_mismatch(self, snapshot, path):
        with self.assertRaisesRegex(ValueError, path):
            check_against_snapshot(G1RoughEnvCfg(), snapshot)

    def test_snapshot_match_passes(self):
        check_against_snapshot(G1RoughEnvCfg(), self.snapshot())

    def test_snapshot_with_expanded_env_namespace_passes(self):
        # 训练时 Isaac 已把 {ENV_REGEX_NS} 展开写进 params/env.yaml。
        snapshot = self.snapshot()
        snapshot["scene"]["height_scanner"]["prim_path"] = "/World/envs/env_[^/]+/Robot/torso_link"
        check_against_snapshot(G1RoughEnvCfg(), snapshot)

    def test_snapshot_noise_change_is_ignored(self):
        snapshot = self.snapshot()
        snapshot["observations"]["policy"]["height_scan"]["noise"]["n_max"] = 0.2  # 噪声只影响训练
        check_against_snapshot(G1RoughEnvCfg(), snapshot)

    def test_snapshot_mismatches_raise(self):
        cases = {
            "observations.policy.history_length": lambda s: s["observations"]["policy"].update(history_length=3),
            "observations.policy.joint_vel_rel.scale": lambda s: s["observations"]["policy"]["joint_vel_rel"].update(
                scale=0.1
            ),
            "actions.joint_position.scale": lambda s: s["actions"]["joint_position"].update(scale=0.5),
            "scene.robot.actuators.hip_roll_knee.stiffness": lambda s: s["scene"]["robot"]["actuators"][
                "hip_roll_knee"
            ]["stiffness"].update({".*_knee_joint": 120.0}),
            "scene.robot.init_state.joint_pos": lambda s: s["scene"]["robot"]["init_state"]["joint_pos"].update(
                {".*_knee_joint": 0.4}
            ),
            "sim.dt": lambda s: s["sim"].update(dt=0.002),
            "decimation": lambda s: s.update(decimation=10),
            "scene.height_scanner.pattern_cfg.size": lambda s: s["scene"]["height_scanner"]["pattern_cfg"].update(
                size=[2.0, 1.0]
            ),
            "scene.height_scanner.ray_alignment": lambda s: s["scene"]["height_scanner"].update(ray_alignment="base"),
        }
        for path, mutate in cases.items():
            with self.subTest(path=path):
                snapshot = self.snapshot()
                mutate(snapshot)
                self.assert_mismatch(snapshot, path.replace(".", r"\."))


if __name__ == "__main__":
    unittest.main()
