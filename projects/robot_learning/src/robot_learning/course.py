"""sim2sim 试验场：从训练地形配置派生一条"每种子地形各一块"的地形带，并栅格化成高度场。

MuJoCo 把网格几何体按凸包处理碰撞，台阶这类非凸地形不能直接导入网格，因此导出为高度场（hfield）。
地形只有高度、没有悬空结构，自上而下采样高度不丢失几何，只在台阶竖直边缘受采样间距影响。
"""

import copy

import numpy as np
import torch
import trimesh

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from robot_learning.tasks.velocity.config.g1_rough.env_cfg import G1RoughEnvCfg


def course_terrain_cfg(base: TerrainGeneratorCfg, difficulty: float, seed: int = 0) -> TerrainGeneratorCfg:
    """1 行 × N 列：N 为子地形种数，比例相同，课程模式下每列恰好一种，顺序同 sub_terrains。"""
    cfg = copy.deepcopy(base)
    cfg.num_rows = 1
    cfg.num_cols = len(cfg.sub_terrains)
    for sub in cfg.sub_terrains.values():
        sub.proportion = 1.0
    cfg.difficulty_range = (difficulty, difficulty)
    cfg.curriculum = True
    cfg.border_width = 2.0
    cfg.seed = seed
    cfg.use_cache = False
    return cfg


def course_env_cfg(difficulty: float, device: str) -> G1RoughEnvCfg:
    """试验场环境：每块地形一个机器人，标称动力学（摩擦 1.0，不做质量随机化），
    关闭观测噪声、推扰和课程，不站立命令。"""
    cfg = G1RoughEnvCfg()
    cfg.sim.device = device
    cfg.scene.terrain.terrain_generator = course_terrain_cfg(cfg.scene.terrain.terrain_generator, difficulty)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.num_envs = cfg.scene.terrain.terrain_generator.num_cols
    cfg.observations.policy.enable_corruption = False
    cfg.events.material.params["static_friction_range"] = (1.0, 1.0)
    cfg.events.material.params["dynamic_friction_range"] = (1.0, 1.0)
    cfg.events.torso_mass = None
    cfg.events.push = None
    cfg.curriculum.terrain = None
    cfg.curriculum.velocity = None
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    return cfg


def scanned_terrain_mesh(scanner) -> trimesh.Trimesh:
    """高度扫描器求交用的地形网格（世界坐标），即 Isaac 侧扫描实际看到的几何。

    不能用同一配置重新生成：random_rough 等高度场地形取自全局 numpy 随机数，生成器的 seed 管不到。
    """
    wp_mesh = type(scanner).meshes[(scanner.cfg.mesh_prim_paths[0], scanner.device)]
    return trimesh.Trimesh(wp_mesh.points.numpy(), wp_mesh.indices.numpy().reshape(-1, 3), process=False)


def rasterize(mesh: trimesh.Trimesh, resolution: float = 0.02, device: str = "cpu") -> dict:
    """在网格水平包围盒内按 resolution 自上而下投射射线，得到高度表 heights[行=y, 列=x]。"""
    (x_min, y_min, z_min), (x_max, y_max, z_max) = mesh.bounds
    xs = x_min + resolution * np.arange(round((x_max - x_min) / resolution) + 1)
    ys = y_min + resolution * np.arange(round((y_max - y_min) / resolution) + 1)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    starts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z_max + 1.0)], axis=-1)
    starts_t = torch.tensor(starts, dtype=torch.float32, device=device)
    directions = torch.zeros_like(starts_t)
    directions[:, 2] = -1.0
    wp_mesh = convert_to_warp_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), device=device)
    hits = raycast_mesh(starts_t[None], directions[None], wp_mesh)[0][0, :, 2]
    heights = torch.nan_to_num(hits, nan=z_min, posinf=z_min, neginf=z_min).clamp(min=z_min)
    return {
        "heights": heights.cpu().numpy().astype(np.float32).reshape(len(ys), len(xs)),
        "origin_xy": np.array([x_min, y_min], dtype=np.float64),
        "resolution": float(resolution),
    }


def ground_height(course: dict, xy: np.ndarray) -> np.ndarray:
    """高度表上 (N, 2) 个水平位置的地面高度，格点之间双线性插值。"""
    heights = course["heights"]
    u = (np.asarray(xy) - course["origin_xy"]) / course["resolution"]
    i0 = np.clip(np.floor(u).astype(int), 0, [heights.shape[1] - 2, heights.shape[0] - 2])
    fx, fy = (u - i0).T
    x0, y0 = i0.T
    h00, h01 = heights[y0, x0], heights[y0, x0 + 1]
    h10, h11 = heights[y0 + 1, x0], heights[y0 + 1, x0 + 1]
    return (1 - fy) * ((1 - fx) * h00 + fx * h01) + fy * ((1 - fx) * h10 + fx * h11)
