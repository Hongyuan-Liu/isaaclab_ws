"""站立目标的自定义奖励原值，不包含权重与环境dt。"""

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def default_posture_l2(env: 'ManagerBasedRLEnv', asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """全部选中关节相对资产默认姿态的平方误差之和，返回(N,) [rad²]。"""
    robot = env.scene[asset_cfg.name]
    error = robot.data.joint_pos.torch[:, asset_cfg.joint_ids] - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(error), dim=1)
