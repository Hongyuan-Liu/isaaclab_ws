"""任务特有奖励。张量均按(N,...)排列，运行类型只用于类型检查。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def phase_contact_score(contacts, elapsed, period, offsets, stance_ratio):
    """每只脚的实际接触与期望支撑相位比较，返回0/1/2分；elapsed单位s。"""
    phases = ((elapsed % period / period)[:, None] + elapsed.new_tensor(offsets)) % 1.0
    return ((phases < stance_ratio) == contacts).float().sum(dim=1)


def clearance_score(heights, speeds, target_height, std, tanh_mult):
    """宇树原公式：双脚高度平方误差乘速度门控，求和后取指数；静止时为1。"""
    weighted_error = (heights - target_height).square() * torch.tanh(tanh_mult * speeds)
    return torch.exp(-weighted_error.sum(dim=1) / std)


def moving_command(env, command_name):
    """保持宇树的三分量命令范数门控；不另行改变阈值或单位缩放。"""
    command = env.command_manager.get_command(command_name)
    return command.norm(dim=1) > 0.1


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """关节机械功率绝对值之和，W；使用3.0执行器公开的实际力矩。"""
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
):
    contacts = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    if contacts.shape[1] != 2:
        raise ValueError("G1步态奖励必须按左、右顺序选中两只脚")
    score = phase_contact_score(contacts, env.episode_length_buf * env.step_dt, period, offsets, stance_ratio)
    return score * moving_command(env, command_name)


def swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
):
    """按宇树foot_clearance_reward计算，不增加接触筛选或命令门控。"""
    robot = env.scene[asset_cfg.name]
    heights = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    speeds = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    if heights.shape[1] != 2:
        raise ValueError("摆脚奖励需要左右两只脚")
    return clearance_score(heights, speeds, target_height, std, tanh_mult)
