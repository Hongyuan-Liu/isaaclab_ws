"""读取 robot_learning 导出的 deploy.yaml。"""

import unittest

import numpy as np

from mujoco_sim2sim.deploy import load_deploy

from helpers import DATA, DEPLOY


class DeployTests(unittest.TestCase):
    def test_load_sample(self):
        d = load_deploy(DATA / "deploy_sample.yaml")
        self.assertEqual(len(d.joint_names), 29)
        self.assertEqual(d.obs_dim, 1415)
        self.assertEqual(d.scan.ray_xy.shape, (187, 2))
        self.assertEqual((d.decimation, d.sim_dt, d.action_scale), (4, 0.005, 0.25))

    def test_arrays_follow_joint_order(self):
        knee = DEPLOY.joint_names.index("left_knee_joint")
        self.assertEqual((DEPLOY.kp[knee], DEPLOY.kd[knee]), (150.0, 4.0))
        self.assertIsInstance(DEPLOY.kp, np.ndarray)
        self.assertEqual(DEPLOY.observations[-1].name, "height_scan")
        self.assertEqual(DEPLOY.scan.clip, (-1.0, 5.0))


if __name__ == "__main__":
    unittest.main()
