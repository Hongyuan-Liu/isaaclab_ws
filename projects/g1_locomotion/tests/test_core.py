"""核心数值与接口检查，不启动仿真。"""

import unittest

import torch

from g1_locomotion.assets.g1 import FEET_NAMES, JOINT_NAMES
from g1_locomotion.tasks.velocity.mdp.rewards import clearance_score, phase_contact_score


class CoreTests(unittest.TestCase):
    def test_joint_contract(self):
        self.assertEqual(len(JOINT_NAMES), 29)
        self.assertEqual(len(set(JOINT_NAMES)), 29)
        self.assertEqual(JOINT_NAMES[:2], ["left_hip_pitch_joint", "left_hip_roll_joint"])
        self.assertEqual(len(FEET_NAMES), 2)

    def test_contact_phase(self):
        contacts = torch.tensor([[True, True], [True, False], [False, True]])
        # 相位0两脚都在阈值0.55以内；.25应左支撑，.75应右支撑。
        score = phase_contact_score(contacts, torch.tensor([0.0, 0.2, 0.6]), 0.8, (0.0, 0.5), 0.55)
        self.assertTrue(torch.equal(score, torch.tensor([2.0, 2.0, 2.0])))

    def test_clearance_retains_upstream_velocity_weighting(self):
        score = clearance_score(torch.full((2, 2), 0.1), torch.ones(2, 2), 0.1, 0.05, 2.0)
        self.assertTrue(torch.equal(score, torch.ones(2)))
        wrong = clearance_score(torch.zeros(2, 2), torch.ones(2, 2), 0.1, 0.05, 2.0)
        self.assertTrue((wrong < score).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
