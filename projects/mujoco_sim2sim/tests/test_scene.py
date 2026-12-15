"""场景组装：时序与电枢惯量来自部署配置，试验场高度场位置与 robot_learning 导出一致。"""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from mujoco_sim2sim.scene import Course, Flat, build_model, tile_spawns

from helpers import DEPLOY


def write_course(path: Path) -> None:
    heights = np.zeros((21, 31), dtype=np.float32)  # 行 = y（0..2 m），列 = x（0..3 m），间距 0.1 m
    heights[15, 20] = 0.3  # 凸起点：x = 2.0、y = 1.5
    np.savez(
        path,
        heights=heights,
        origin_xy=np.array([0.0, 0.0]),
        resolution=0.1,
        tile_origins=np.array([[1.5, 1.0, 0.0]]),
        tile_names=np.array(["flat"]),
        difficulty=0.5,
    )


def ray_height(model, x, y):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(
        model,
        data,
        np.array([x, y, 10.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8),
        1,
        -1,
        geomid,
    )
    return 10.0 - dist


class SceneTests(unittest.TestCase):
    def test_model_uses_deploy_timing_and_armature(self):
        model = build_model(DEPLOY, Flat())
        self.assertAlmostEqual(model.opt.timestep, DEPLOY.sim_dt / 2)  # 硬接触要更小的步长，见 CONTACT_SOLREF
        np.testing.assert_allclose(model.dof_armature[6:], DEPLOY.armature)
        np.testing.assert_allclose(model.dof_damping[6:], 0.0)
        np.testing.assert_allclose(model.dof_frictionloss[6:], 0.0)
        self.assertNotIn("floor", [model.geom(i).name for i in range(model.ngeom)])

    def test_contacts_are_stiff_like_physx(self):
        model = build_model(DEPLOY, Flat())
        np.testing.assert_allclose(model.geom_solref, np.tile([0.005, 2.0], (model.ngeom, 1)))
        self.assertGreaterEqual(model.geom_solref[0, 0], 2 * model.opt.timestep)  # MuJoCo 稳定性要求

    def test_course_hfield_matches_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "course.npz"
            write_course(path)
            model = build_model(DEPLOY, Course(path))
            self.assertAlmostEqual(ray_height(model, 2.0, 1.5), 0.3, places=4)
            self.assertAlmostEqual(ray_height(model, 0.5, 0.5), 0.0, places=4)
            self.assertAlmostEqual(ray_height(model, 2.0, 0.5), 0.0, places=4)  # 行列没有对调
            self.assertEqual(tile_spawns(path)[0][0], "flat")
            np.testing.assert_allclose(tile_spawns(path)[0][1], [1.5, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()


class CourseTileTests(unittest.TestCase):
    def test_tile_crop_keeps_heights_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "course.npz"
            heights = np.zeros((161, 31), dtype=np.float32)  # y 0..16 m，两块地形原点 y=4、y=12
            heights[120, 20] = 0.3  # x = 2.0、y = 12.0
            np.savez(
                path,
                heights=heights,
                origin_xy=np.array([0.0, 0.0]),
                resolution=0.1,
                tile_origins=np.array([[1.5, 4.0, 0.0], [1.5, 12.0, 0.0]]),
                tile_names=np.array(["a", "b"]),
                difficulty=0.5,
            )
            model = build_model(DEPLOY, Course(path, tile=1))
            self.assertAlmostEqual(ray_height(model, 2.0, 12.0), 0.3, places=4)
            hfield_rows = model.hfield_nrow[0]
            self.assertLess(hfield_rows, 161)  # 只保留第 1 块附近
            self.assertEqual(ray_height(model, 2.0, 2.0), 10.0 - (-1.0))  # 第 0 块已裁掉：未命中
