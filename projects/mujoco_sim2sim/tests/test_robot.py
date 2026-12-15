"""G1 MJCF：关节顺序与部署配置一致，碰撞形状与 Isaac 训练用的 USD 一致。"""

import unittest

import mujoco
import numpy as np

from mujoco_sim2sim.robots import robot_spec

from helpers import DEPLOY

BOX, SPHERE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE


def collision_geoms(model, body):
    """body 上参与碰撞的 geom：(类型, 尺寸, 位置)。"""
    ids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(body).id and model.geom_contype[g]]
    return [(model.geom_type[g], model.geom_size[g].round(4), model.geom_pos[g].round(4)) for g in ids]


class RobotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = robot_spec("g1_29dof").compile()

    def test_mjcf_matches_deploy_joints(self):
        names = [self.model.joint(i).name for i in range(1, self.model.njnt)]  # 第 0 个是浮动基座
        self.assertEqual(names, DEPLOY.joint_names)
        self.assertEqual(self.model.nu, 29)

    def test_floor_removed(self):
        self.assertNotIn("floor", [self.model.geom(i).name for i in range(self.model.ngeom)])

    def test_foot_collision_matches_usd(self):
        # USD：鞋底盒 15×6×1.5 cm，加 5 个 5 mm 小球（四角与脚尖）。
        for side in ("left", "right"):
            geoms = collision_geoms(self.model, f"{side}_ankle_roll_link")
            boxes = [(s, p) for t, s, p in geoms if t == BOX]
            spheres = sorted(tuple(p) for t, s, p in geoms if t == SPHERE)
            self.assertEqual(len(boxes), 1)
            np.testing.assert_allclose(boxes[0][0], [0.075, 0.03, 0.0075])
            np.testing.assert_allclose(boxes[0][1], [0.035, 0.0, -0.016])
            self.assertEqual(len(spheres), 5)
            self.assertIn((0.14, 0.0, -0.028), spheres)

    def test_links_without_usd_collision_do_not_collide(self):
        # USD 里这些机体没有碰撞形状；MJCF 用网格凸包给了它们碰撞，踝关节俯仰件离地很近，会多出 Isaac 里没有的接触。
        for side in ("left", "right"):
            for link in ("hip_roll_link", "ankle_pitch_link", "shoulder_roll_link", "elbow_link", "wrist_pitch_link"):
                self.assertEqual(collision_geoms(self.model, f"{side}_{link}"), [], link)

    def test_shank_keeps_collision(self):
        for side in ("left", "right"):
            self.assertTrue(collision_geoms(self.model, f"{side}_knee_link"))

    def test_unknown_robot_raises(self):
        with self.assertRaises(KeyError):
            robot_spec("h1")


if __name__ == "__main__":
    unittest.main()
