"""对照检查：同一状态下 MuJoCo 复算的躯干位置、扫描和单帧观测与 Isaac 录制值一致。"""

import dataclasses
import shutil
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from mujoco_sim2sim.check import compare
from mujoco_sim2sim.observations import ObservationBuilder, State
from mujoco_sim2sim.scan import HeightScanner
from mujoco_sim2sim.scene import Course, build_model

from helpers import DATA, DEPLOY

RES = 0.02


def write_course(path: Path) -> None:
    """4 m × 4 m 平地，y > 2.3 的一侧抬高 0.1 m：机器人站在 (2, 2) 时台阶只在左侧射线里。"""
    ys = np.arange(201) * RES
    heights = np.where(ys[:, None] > 2.3, 0.1, 0.0) * np.ones((201, 201))
    np.savez(
        path,
        heights=heights.astype(np.float32),
        origin_xy=np.zeros(2),
        resolution=RES,
        tile_origins=np.array([[2.0, 2.0, 0.0]]),
        tile_names=np.array(["step"]),
        difficulty=0.5,
    )


def write_reference(path: Path, course: Path, ray_xy: np.ndarray) -> None:
    deploy = dataclasses.replace(DEPLOY, scan=dataclasses.replace(DEPLOY.scan, ray_xy=ray_xy))
    model = build_model(DEPLOY, Course(course))
    data = mujoco.MjData(model)
    scanner, builder = HeightScanner(model, deploy.scan), ObservationBuilder(DEPLOY)
    torso = model.body("torso_link").id
    rng = np.random.default_rng(0)
    rec = {
        k: []
        for k in (
            "root_pos_w",
            "root_quat_wxyz",
            "root_lin_vel_w",
            "root_ang_vel_b",
            "joint_pos",
            "joint_vel",
            "last_action",
            "command",
            "torso_pos_w",
            "policy_frame",
        )
    }
    for yaw in (0.2, -0.3):
        quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        values = {
            "root_pos_w": np.array([2.0, 2.0, 0.78]),
            "root_quat_wxyz": quat,
            "root_lin_vel_w": rng.normal(size=3),
            "root_ang_vel_b": rng.normal(size=3),
            "joint_pos": DEPLOY.default_joint_pos + 0.05 * rng.normal(size=29),
            "joint_vel": rng.normal(size=29),
            "last_action": rng.normal(size=29),
            "command": np.array([0.5, 0.0, 0.1]),
        }
        data.qpos[:] = np.concatenate([values["root_pos_w"], quat, values["joint_pos"]])
        data.qvel[:] = np.concatenate([values["root_lin_vel_w"], values["root_ang_vel_b"], values["joint_vel"]])
        mujoco.mj_forward(model, data)
        values["torso_pos_w"] = data.xpos[torso].copy()
        state = State(data, values["command"], values["last_action"], scanner(data), DEPLOY)
        values["policy_frame"] = builder.frame(state)
        for k, v in values.items():
            rec[k].append(np.asarray(v)[None])  # 每步 1 个环境
    np.savez(path, **{k: np.stack(v) for k, v in rec.items()})


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        shutil.copy(DATA / "deploy_sample.yaml", self.dir / "deploy.yaml")
        write_course(self.dir / "course.npz")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_consistent_reference_passes(self):
        write_reference(self.dir / "reference.npz", self.dir / "course.npz", DEPLOY.scan.ray_xy)
        report = compare(self.dir)
        self.assertTrue(report.passed, report)
        self.assertLess(report.max_error["torso_pos_w"], 1e-9)

    def test_mirrored_scan_fails(self):
        write_reference(self.dir / "reference.npz", self.dir / "course.npz", DEPLOY.scan.ray_xy * [1.0, -1.0])
        report = compare(self.dir)
        self.assertFalse(report.passed)
        self.assertGreater(report.scan_p99, 0.05)
        self.assertLess(report.max_error["joint_pos_rel"], 1e-9)


if __name__ == "__main__":
    unittest.main()
