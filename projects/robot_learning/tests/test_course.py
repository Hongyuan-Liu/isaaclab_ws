"""sim2sim 试验场：地形配置与高度场栅格化，不启动仿真。"""

import unittest

import numpy as np
import trimesh

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

from robot_learning.course import course_env_cfg, course_terrain_cfg, ground_height, rasterize


class CourseTests(unittest.TestCase):
    def test_each_subterrain_once(self):
        c = course_terrain_cfg(ROUGH_TERRAINS_CFG, difficulty=0.5)
        self.assertEqual((c.num_rows, c.num_cols), (1, len(ROUGH_TERRAINS_CFG.sub_terrains)))
        self.assertTrue(all(s.proportion == 1.0 for s in c.sub_terrains.values()))
        self.assertEqual(c.difficulty_range, (0.5, 0.5))
        self.assertTrue(c.curriculum)
        self.assertEqual(c.seed, 0)

    def test_base_cfg_untouched(self):
        course_terrain_cfg(ROUGH_TERRAINS_CFG, difficulty=0.5)
        self.assertEqual(ROUGH_TERRAINS_CFG.num_rows, 10)
        self.assertEqual(ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs"].proportion, 0.2)

    def test_course_uses_nominal_dynamics(self):
        # 试验场是固定条件下的评估：训练用的动力学随机化全部关掉，结果才能在检查点之间、与 MuJoCo 之间比较。
        e = course_env_cfg(0.5, "cpu").events
        self.assertEqual((e.torso_mass, e.push), (None,) * 2)
        friction = e.material.params
        self.assertEqual((friction["static_friction_range"], friction["dynamic_friction_range"]), ((1.0, 1.0),) * 2)

    def test_ground_height_interpolates(self):
        # 斜面 z = 0.1 x，栅格 0.1 m：格点之间按双线性插值。
        xs = np.arange(0.0, 1.01, 0.1)
        course = {"heights": np.tile(0.1 * xs, (5, 1)), "origin_xy": np.array([0.0, -0.2]), "resolution": 0.1}
        np.testing.assert_allclose(ground_height(course, np.array([[0.55, 0.0], [0.3, 0.13]])), [0.055, 0.03])

    def test_rasterize_box(self):
        box = trimesh.creation.box(extents=(1.0, 2.0, 0.2))
        box.apply_translation((0.5, 1.0, 0.1))
        r = rasterize(box, resolution=0.1)
        self.assertEqual(r["heights"].shape, (21, 11))  # 行对应 y（21 个采样），列对应 x（11 个）
        self.assertAlmostEqual(float(r["heights"][10, 5]), 0.2, places=5)
        np.testing.assert_allclose(r["origin_xy"], [0.0, 0.0], atol=1e-6)
        self.assertEqual(r["heights"].dtype, np.float32)

    def test_rasterize_rows_are_y(self):
        # 只在 y>1 的一半抬高：上半部分的行应当更高。
        step = trimesh.util.concatenate(
            [
                trimesh.creation.box(extents=(1.0, 2.0, 0.1)).apply_translation((0.5, 1.0, 0.05)),
                trimesh.creation.box(extents=(1.0, 0.8, 0.2)).apply_translation((0.5, 1.6, 0.1)),
            ]
        )
        h = rasterize(step, resolution=0.1)["heights"]
        self.assertAlmostEqual(float(h[16, 5]), 0.2, places=5)
        self.assertAlmostEqual(float(h[4, 5]), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
