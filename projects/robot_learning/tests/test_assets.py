"""G1 资产配置：关节顺序与模型文件。"""

import unittest

from robot_learning.assets.g1 import G1_CFG, JOINT_NAMES, MODEL_PATH


class AssetTests(unittest.TestCase):
    def test_joint_order_is_sdk_order(self):
        self.assertEqual(len(JOINT_NAMES), 29)
        self.assertEqual(
            JOINT_NAMES[:6],
            [
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
            ],
        )
        self.assertEqual(JOINT_NAMES[12:15], ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"])
        self.assertEqual(JOINT_NAMES[-1], "right_wrist_yaw_joint")
        self.assertEqual(list(G1_CFG.joint_ordering), JOINT_NAMES)

    def test_model_file_exists(self):
        self.assertTrue(MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
