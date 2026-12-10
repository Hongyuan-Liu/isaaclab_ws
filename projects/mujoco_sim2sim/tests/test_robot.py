"""G1 MJCF：关节顺序与部署配置一致。"""

import unittest

import mujoco

from mujoco_sim2sim.robots import robot_xml

from helpers import DEPLOY


class RobotTests(unittest.TestCase):
    def test_mjcf_matches_deploy_joints(self):
        model = mujoco.MjModel.from_xml_path(str(robot_xml("g1_29dof")))
        names = [model.joint(i).name for i in range(1, model.njnt)]  # 第 0 个是浮动基座
        self.assertEqual(names, DEPLOY.joint_names)
        self.assertEqual(model.nu, 29)

    def test_unknown_robot_raises(self):
        with self.assertRaises(KeyError):
            robot_xml("h1")


if __name__ == "__main__":
    unittest.main()
