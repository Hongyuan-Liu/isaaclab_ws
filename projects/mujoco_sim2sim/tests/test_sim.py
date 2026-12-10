"""控制循环：PD 力矩、控制周期与摔倒判断。"""

import unittest

import numpy as np

from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scene import Flat, Step, build_model
from mujoco_sim2sim.sim import Sim2Sim

from helpers import DATA, DEPLOY


def make_sim():
    return Sim2Sim(DEPLOY, build_model(DEPLOY, Flat()), OnnxPolicy(DATA / "tiny_policy.onnx", DEPLOY.obs_dim))


class SimTests(unittest.TestCase):
    def test_reset_places_robot(self):
        sim = make_sim()
        sim.reset(np.array([1.0, 2.0, 0.0]), yaw=np.pi / 2)
        np.testing.assert_allclose(sim.data.qpos[:3], [1.0, 2.0, 0.8])
        np.testing.assert_allclose(sim.data.qpos[7:], DEPLOY.default_joint_pos)
        self.assertFalse(sim.fallen)

    def test_pd_torque_clipped(self):
        sim = make_sim()
        sim.reset(np.zeros(3))
        sim.step(np.zeros(3))
        self.assertTrue(np.all(np.abs(sim.data.ctrl) <= DEPLOY.effort_limit + 1e-9))
        self.assertGreater(np.abs(sim.data.ctrl).max(), 0.0)

    def test_step_advances_one_control_period(self):
        sim = make_sim()
        sim.reset(np.zeros(3))
        t0 = sim.time
        sim.step(np.zeros(3))
        self.assertAlmostEqual(sim.time - t0, DEPLOY.sim_dt * DEPLOY.decimation)

    def test_ground_height_reads_terrain_not_robot(self):
        sim = Sim2Sim(DEPLOY, build_model(DEPLOY, Step(0.1, "left")), OnnxPolicy(DATA / "tiny_policy.onnx", 1415))
        sim.reset(np.zeros(3))
        self.assertAlmostEqual(sim.ground_height(0.0, 0.5), 0.1, places=6)
        self.assertAlmostEqual(sim.ground_height(0.0, 0.0 - 0.3), 0.0, places=6)  # 机器人正下方也读到地面

    def test_ground_height_before_first_reset(self):
        # 出生点高度在 reset 之前查询，此时还没做过前向运动学。
        sim = Sim2Sim(DEPLOY, build_model(DEPLOY, Step(0.1, "left")), OnnxPolicy(DATA / "tiny_policy.onnx", 1415))
        self.assertAlmostEqual(sim.ground_height(0.0, 0.5), 0.1, places=6)

    def test_lying_robot_is_fallen(self):
        sim = make_sim()
        sim.reset(np.zeros(3))
        sim.data.qpos[2] = 0.2
        self.assertTrue(sim.fallen)


if __name__ == "__main__":
    unittest.main()
