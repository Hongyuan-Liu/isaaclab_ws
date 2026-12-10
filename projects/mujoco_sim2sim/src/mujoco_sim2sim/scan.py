"""高度扫描：复现 Isaac Lab RayCaster 的 yaw 对齐网格。

射线起点 = 躯干位置 + Rz(躯干偏航)·(x_i, y_i, 0) + (0, 0, offset_z)，方向竖直向下，只与地形几何体求交。
读数 = 躯干高度 − 命中点高度 − offset；未命中时命中高度视为 +inf，读数经防护后为裁剪下限 −1。
射线坐标 (x_i, y_i) 由训练端写入 deploy.yaml，顺序与训练一致。
"""

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import ScanSpec
from mujoco_sim2sim.scene import TERRAIN_GROUP

DOWN = np.array([0.0, 0.0, -1.0])


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[..., [3, 0, 1, 2]]


def yaw_from_wxyz(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class HeightScanner:
    def __init__(self, model: mujoco.MjModel, scan: ScanSpec):
        self.model = model
        self.scan = scan
        self.body = model.body(scan.body).id
        self.groups = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self.groups[TERRAIN_GROUP] = 1
        self.geomid = np.zeros(1, dtype=np.int32)

    def ray_xy_world(self, data: mujoco.MjData) -> np.ndarray:
        """射线落点的世界系水平坐标 (R, 2)：射线网格绕 z 轴转躯干偏航后平移到躯干位置。"""
        yaw = yaw_from_wxyz(data.xquat[self.body])
        c, s = np.cos(yaw), np.sin(yaw)
        return data.xpos[self.body][:2] + self.scan.ray_xy @ np.array([[c, s], [-s, c]])

    def hit_heights(self, data: mujoco.MjData) -> np.ndarray:
        start_z = data.xpos[self.body][2] + self.scan.offset_z
        hits = np.empty(len(self.scan.ray_xy))
        for i, (x, y) in enumerate(self.ray_xy_world(data)):
            dist = mujoco.mj_ray(self.model, data, np.array([x, y, start_z]), DOWN, self.groups, 1, -1, self.geomid)
            hits[i] = start_z - dist if dist >= 0 else np.inf
        return hits

    def __call__(self, data: mujoco.MjData) -> np.ndarray:
        raw = data.xpos[self.body][2] - self.hit_heights(data) - self.scan.offset
        return np.clip(np.nan_to_num(raw, nan=0.0, posinf=5.0, neginf=-1.0), *self.scan.clip)
