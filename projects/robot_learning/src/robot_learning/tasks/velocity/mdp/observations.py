"""观测函数：带数值防护的地形高度扫描。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def safe_height_scan(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.5) -> torch.Tensor:
    """官方 height_scan（躯干高度 − 命中点高度 − offset），再把 NaN/±inf 换成有限值。

    射线未命中时命中高度为 +inf，结果为 −inf，换成 −1（即裁剪下限）；NaN 换成 0。
    观测项的 clip 只能截断 inf，不能消除 NaN，所以在这里先处理。
    """
    scan = mdp.height_scan(env, sensor_cfg, offset)
    return torch.nan_to_num(scan, nan=0.0, posinf=5.0, neginf=-1.0)
