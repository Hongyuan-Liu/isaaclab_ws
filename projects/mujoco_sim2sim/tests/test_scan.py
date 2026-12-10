"""高度扫描：与 Isaac Lab 的偏航对齐网格、偏移量和未命中处理一致。"""

import unittest

import mujoco
import numpy as np

from mujoco_sim2sim.scan import HeightScanner, quat_xyzw_to_wxyz, yaw_from_wxyz
from mujoco_sim2sim.scene import Flat, Step, build_model

from helpers import DEPLOY, pose_robot

RAYS = DEPLOY.scan.ray_xy
LEFT = RAYS[:, 1] > 0.05
RIGHT = RAYS[:, 1] < -0.05


def scan_at(terrain, **pose):
    model = build_model(DEPLOY, terrain)
    data = mujoco.MjData(model)
    pose_robot(model, data, **pose)
    scanner = HeightScanner(model, DEPLOY.scan)
    torso_z = data.xpos[model.body(DEPLOY.scan.body).id][2]
    return scanner(data), torso_z


class ScanTests(unittest.TestCase):
    def test_flat_ground_reads_torso_height_minus_offset(self):
        scan, torso_z = scan_at(Flat())
        np.testing.assert_allclose(scan, torso_z - 0.5, atol=1e-6)

    def test_step_on_left_shows_in_left_rays(self):
        # Isaac Lab 与 MuJoCo 都是 +y 为机器人左侧；台阶覆盖 x∈[-1,1]、y∈[0,1]。
        scan, torso_z = scan_at(Step(0.1, "left"))
        np.testing.assert_allclose(scan[LEFT], torso_z - 0.1 - 0.5, atol=1e-6)
        np.testing.assert_allclose(scan[RIGHT], torso_z - 0.5, atol=1e-6)

    def test_yaw_pi_moves_step_to_right_rays(self):
        scan, torso_z = scan_at(Step(0.1, "left"), yaw=np.pi)
        np.testing.assert_allclose(scan[LEFT], torso_z - 0.5, atol=1e-6)
        np.testing.assert_allclose(scan[RIGHT], torso_z - 0.1 - 0.5, atol=1e-6)

    def test_pitch_does_not_tilt_footprint(self):
        # 机身俯仰只改变躯干高度，不改变射线落点；扣除躯干高度后两次读数应一致。
        # 俯仰会让躯干原点水平移动几厘米，扫描网格随之平移；只比较离台阶边缘较远的射线。
        level, z0 = scan_at(Step(0.1, "left"), yaw=0.3)
        tilted, z1 = scan_at(Step(0.1, "left"), yaw=0.3, pitch=0.3)
        c, s = np.cos(0.3), np.sin(0.3)
        y_world = RAYS[:, 0] * s + RAYS[:, 1] * c
        x_world = RAYS[:, 0] * c - RAYS[:, 1] * s
        clear = (np.abs(y_world) > 0.15) & (np.abs(x_world) < 0.85)
        self.assertGreater(clear.sum(), 100)
        np.testing.assert_allclose((tilted - z1)[clear], (level - z0)[clear], atol=1e-6)
        self.assertGreater(np.ptp(tilted[clear]), 0.09)  # 台阶确实出现在读数里

    def test_miss_reads_lower_clip(self):
        scan, _ = scan_at(Flat(half_size=0.1), x=50.0)
        np.testing.assert_array_equal(scan, -1.0)

    def test_quaternion_helpers(self):
        np.testing.assert_allclose(quat_xyzw_to_wxyz(np.array([0.0, 0.0, 0.0, 1.0])), [1.0, 0.0, 0.0, 0.0])
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, [0.2, -0.1, 1.2], "XYZ")
        self.assertAlmostEqual(yaw_from_wxyz(q), 1.2, places=6)
