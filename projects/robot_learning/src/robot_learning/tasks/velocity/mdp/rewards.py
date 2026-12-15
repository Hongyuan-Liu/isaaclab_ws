"""奖励函数：宇树步态、功率奖励，相对地面高度的摆腿离地奖励，以及撑地脚放平的惩罚。

函数返回每个环境的原始分数 (N,)，权重和环境步长由奖励管理器统一乘上。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ground_height_below(hits_w: torch.Tensor, query_xy: torch.Tensor) -> torch.Tensor:
    """取水平距离最近的有效扫描命中点高度，作为查询点下方的地面高度。

    hits_w: (N, R, 3) 世界系命中点，未命中为非有限值；query_xy: (N, K, 2)。返回 (N, K)。
    某环境所有命中点都无效时，地面高度按 0 处理。
    """
    valid = torch.isfinite(hits_w).all(dim=-1)  # (N, R)
    xy = torch.where(valid[..., None], hits_w[..., :2], torch.zeros_like(hits_w[..., :2]))
    dist = torch.cdist(query_xy, xy)  # (N, K, R)
    dist = dist.masked_fill(~valid[:, None, :], float("inf"))
    nearest = dist.argmin(dim=-1)  # (N, K)
    z = torch.where(valid, hits_w[..., 2], torch.zeros_like(hits_w[..., 2]))
    ground = torch.gather(z, 1, nearest)
    return torch.where(valid.any(dim=1, keepdim=True), ground, torch.zeros_like(ground))


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """各关节机械功率绝对值之和 |τ·q̇|，单位 W。"""
    robot = env.scene[asset_cfg.name]
    torque = robot.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    velocity = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return (torque * velocity).abs().sum(dim=1)


def gait_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    offsets: tuple,
    stance_ratio: float,
) -> torch.Tensor:
    """双脚实际接触与期望步态相位一致的脚数（0–2）；命令接近零时不给分。"""
    contacts = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    elapsed = env.episode_length_buf * env.step_dt
    phases = ((elapsed % period / period)[:, None] + elapsed.new_tensor(offsets)) % 1.0
    score = ((phases < stance_ratio) == contacts).float().sum(dim=1)
    moving = env.command_manager.get_command(command_name).norm(dim=1) > 0.1
    return score * moving


def swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """抬脚分数 exp(−Σ(h − target)²·tanh(k·v_xy)/std)，范围 0–1。

    给出 sensor_cfg 时，h 是脚高减去脚下地面高度（取自高度扫描命中点）；否则是世界系高度。
    """
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w.torch[:, asset_cfg.body_ids]
    heights = feet[..., 2]
    if sensor_cfg is not None:
        hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w.torch
        heights = heights - ground_height_below(hits, feet[..., :2])
    speeds = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    error = (heights - target_height).square() * torch.tanh(tanh_mult * speeds)
    return torch.exp(-error.sum(dim=1) / std)


def stance_foot_tilt(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """撑地脚脚掌不平的程度 Σ sin²(倾角)：重力在脚掌坐标系里的水平分量平方和，只计接触力超过阈值的脚。

    G1 的 ankle_roll_link 在默认姿态下与地面平行，所以倾角 0 即脚掌放平。踩在格子边缘、脚掌歪斜时这一项变大。
    """
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    stance = forces.norm(dim=-1).amax(dim=1) > threshold  # (N, 脚)
    quat = env.scene[asset_cfg.name].data.body_quat_w.torch[:, asset_cfg.body_ids]  # (N, 脚, 4)，xyzw
    down = torch.tensor([0.0, 0.0, -1.0], device=quat.device).expand(quat.shape[:-1] + (3,))
    gravity = quat_apply_inverse(quat, down)
    return (gravity[..., :2].square().sum(dim=-1) * stance).sum(dim=1)
