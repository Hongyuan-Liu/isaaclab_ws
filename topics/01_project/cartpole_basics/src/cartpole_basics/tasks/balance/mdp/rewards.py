# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""本工程自定义奖励项：计算关节角度与目标角度的平方误差。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """返回每个环境副本的误差平方和，形状为 (num_envs,)。

    本例 asset_cfg 选择 robot 的杆关节，target=0.0 rad 表示杆竖直。
    返回值非负；奖励管理器乘配置中的负权重后，成为偏离目标的惩罚。
    """
    # 按场景名称获取机器人；joint_ids 由管理器根据配置的关节名称解析。
    asset: Articulation = env.scene[asset_cfg.name]

    # 行对应环境副本，列对应选中关节；将角度归一到主值区间，单位 rad。
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    
    # 对关节维度求和，保留每个副本各自的误差值。
    return torch.sum(torch.square(joint_pos - target), dim=1)
