"""sim2sim 试验场：地形配置与高度场栅格化，不启动仿真。"""

import unittest

import numpy as np
import trimesh

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

from robot_learning.course import course_terrain_cfg, rasterize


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
