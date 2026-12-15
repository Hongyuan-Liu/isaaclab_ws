"""场景组装：G1 模型 + 地形（平地、Isaac 导出的试验场高度场、单侧台阶），参数取自部署配置。

地形几何体放在 geom group 2：G1 模型自身用 0、1、3 组，扫描射线只与 2 组求交，不会打到机器人。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import DeployConfig
from mujoco_sim2sim.robots import robot_spec

TERRAIN_GROUP = 2
GROUND_RGBA = [0.45, 0.45, 0.45, 1.0]
# PhysX 的接触近乎刚性，MuJoCo 默认 solref=(0.02, 1) 偏软：脚会陷进地面几毫米，脚尖容易卡在台阶边和方块棱上。
# 改成时间常数 5 ms、阻尼比 2 的硬接触；MuJoCo 要求时间常数不小于 2 个物理步，所以物理步取部署步长的一半。
# 依据见 docs/问题与修复记录.md：同一批 180 次试验，摔倒从 102 次降到 22 次。
CONTACT_SOLREF = (0.005, 2.0)
SUBSTEPS = 2


@dataclass(frozen=True)
class Flat:
    half_size: float = 50.0


@dataclass(frozen=True)
class Course:
    """robot_learning 导出的试验场。tile 为 None 时加载整条（对照检查用）；给出序号时只保留该地形块附近。"""

    npz_path: Path
    tile: int | None = None


@dataclass(frozen=True)
class Step:
    """一块 2 m × 1 m 的台阶放在机器人左侧（+y）或右侧，用来检查扫描的左右方向。"""

    height: float
    side: Literal["left", "right"]


Terrain = Flat | Course | Step


def build_model(deploy: DeployConfig, terrain: Terrain) -> mujoco.MjModel:
    spec = robot_spec(deploy.robot)
    spec.option.timestep = deploy.sim_dt / SUBSTEPS
    for name, armature in zip(deploy.joint_names, deploy.armature, strict=True):
        joint = spec.joint(name)
        joint.armature = armature
        joint.damping = [0.0, 0.0, 0.0]
        joint.frictionloss = 0.0
    add_terrain(spec, terrain)
    model = spec.compile()
    model.geom_solref[:] = CONTACT_SOLREF
    return model


def add_terrain(spec: mujoco.MjSpec, terrain: Terrain) -> None:
    world = spec.worldbody
    if isinstance(terrain, Course):
        add_hfield(spec, *crop(np.load(terrain.npz_path), terrain.tile))
        return
    size = terrain.half_size if isinstance(terrain, Flat) else 50.0
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[size, size, 0.05], group=TERRAIN_GROUP, rgba=GROUND_RGBA)
    if isinstance(terrain, Step):
        y = 0.5 if terrain.side == "left" else -0.5
        world.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[1.0, 0.5, terrain.height / 2],
            pos=[0.0, y, terrain.height / 2],
            group=TERRAIN_GROUP,
            rgba=[0.6, 0.5, 0.4, 1.0],
        )


def crop(course, tile: int | None) -> tuple[np.ndarray, np.ndarray, float]:
    """返回 (heights, origin_xy, resolution)。地形块沿 y 排成一行，按块原点 ±(半个间距 + 1 m) 裁剪行。

    高度场的渲染耗时与采样点数成正比，整条试验场每帧约 0.1 s；只加载一块约快 5 倍。
    """
    heights = np.asarray(course["heights"], dtype=np.float64)
    res, origin = float(course["resolution"]), np.asarray(course["origin_xy"], dtype=np.float64)
    origins = np.asarray(course["tile_origins"])
    if tile is None or len(origins) < 2:
        return heights, origin, res
    half = (origins[1, 1] - origins[0, 1]) / 2 + 1.0
    lo = max(0, int(np.floor((origins[tile, 1] - half - origin[1]) / res)))
    hi = min(len(heights), int(np.ceil((origins[tile, 1] + half - origin[1]) / res)) + 1)
    return heights[lo:hi], origin + [0.0, lo * res], res


def add_hfield(spec: mujoco.MjSpec, heights: np.ndarray, origin_xy: np.ndarray, res: float) -> None:
    """heights[行=y, 列=x] 映射到 MuJoCo 高度场：行沿 y 增大，列沿 x 增大，数据归一化到 0–1。"""
    rows, cols = heights.shape
    x0, y0 = origin_xy
    z_min, z_max = heights.min(), heights.max()
    span = max(z_max - z_min, 1e-6)
    half_x, half_y = (cols - 1) * res / 2, (rows - 1) * res / 2
    spec.add_hfield(
        name="course",
        size=[half_x, half_y, span, 0.1],
        nrow=rows,
        ncol=cols,
        userdata=((heights - z_min) / span).ravel().tolist(),
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="course",
        pos=[x0 + half_x, y0 + half_y, z_min],
        group=TERRAIN_GROUP,
        rgba=GROUND_RGBA,
    )


def tile_spawns(npz_path: Path) -> list[tuple[str, np.ndarray]]:
    course = np.load(npz_path)
    return [
        (str(n), np.asarray(o, dtype=np.float64))
        for n, o in zip(course["tile_names"], course["tile_origins"], strict=True)
    ]
