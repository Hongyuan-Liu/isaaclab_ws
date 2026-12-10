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
