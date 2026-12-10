"""观测拼装：读取项、缩放、历史排布与 ONNX 维度检查。"""

import dataclasses
import unittest

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import ObsTerm
from mujoco_sim2sim.observations import ObservationBuilder, State
from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scene import Flat, build_model

from helpers import DATA, DEPLOY, pose_robot

MODEL = build_model(DEPLOY, Flat())


def state(joint_vel=None, ang_vel=None, command=(0.0, 0.0, 0.0)):
    data = mujoco.MjData(MODEL)
    pose_robot(MODEL, data)
    if joint_vel is not None:
        data.qvel[6:] = joint_vel
    if ang_vel is not None:
        data.qvel[3:6] = ang_vel
    return State(
        data=data,
        command=np.asarray(command, dtype=float),
        last_action=np.zeros(29),
        scan=np.zeros(len(DEPLOY.scan.ray_xy)),
        deploy=DEPLOY,
    )


class ObservationTests(unittest.TestCase):
    def test_frame_layout_and_scale(self):
        f = ObservationBuilder(DEPLOY).frame(state(joint_vel=np.ones(29)))
        self.assertEqual(f.shape, (DEPLOY.frame_dim,))
        np.testing.assert_allclose(f[3 + 3 + 3 + 29 : 3 + 3 + 3 + 58], 0.05)  # joint_vel × 0.05
        np.testing.assert_allclose(f[3:6], [0.0, 0.0, -1.0], atol=1e-9)  # 直立时投影重力
        np.testing.assert_allclose(f[9:38], 0.0, atol=1e-9)  # 默认关节角时 joint_pos_rel 为 0

    def test_history_is_term_major_old_to_new(self):
        b = ObservationBuilder(DEPLOY)
        s0, s1 = state(ang_vel=[1.0, 2.0, 3.0]), state(ang_vel=[4.0, 5.0, 6.0])
        b.reset(s0)
        out = b(s1)
        self.assertEqual(out.shape, (DEPLOY.obs_dim,))
        ang = out[:15].reshape(5, 3)
        np.testing.assert_allclose(ang[:-1], np.repeat([[0.2, 0.4, 0.6]], 4, axis=0))
        np.testing.assert_allclose(ang[-1], [0.8, 1.0, 1.2])
        gravity = out[15:30].reshape(5, 3)  # 第二项紧跟第一项的 5 帧
        np.testing.assert_allclose(gravity[-1], [0.0, 0.0, -1.0], atol=1e-9)

    def test_unknown_term_raises(self):
        deploy = dataclasses.replace(DEPLOY, observations=[*DEPLOY.observations, ObsTerm("foo", 1, 1.0, None, 5)])
        with self.assertRaisesRegex(KeyError, "foo"):
            ObservationBuilder(deploy)

    def test_policy_dim_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "1415.*1000"):
            OnnxPolicy(DATA / "tiny_policy.onnx", obs_dim=1000)

    def test_policy_outputs_actions(self):
        policy = OnnxPolicy(DATA / "tiny_policy.onnx", obs_dim=1415)
        self.assertEqual(policy(np.zeros(1415)).shape, (29,))


if __name__ == "__main__":
    unittest.main()
