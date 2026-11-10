"""本任务自己的事件和奖励函数；由管理器传入env与选中的env_ids。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_robot(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice, xy_range: float = 0.02) -> None:
    """恢复选中副本的根、关节及命令；根位置从局部转换到世界。"""
    robot = env.scene['robot']
    root_pose = robot.data.default_root_pose.torch[env_ids].clone()
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    root_pose[:, :2] += (2.0 * torch.rand_like(root_pose[:, :2]) - 1.0) * xy_range
    root_velocity = robot.data.default_root_vel.torch[env_ids].clone()
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    # 此接口写根刚体COM世界速度，先线速度xyz、后角速度xyz。
    robot.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
    position = robot.data.default_joint_pos.torch[env_ids].clone()
    velocity = robot.data.default_joint_vel.torch[env_ids].clone()
    robot.write_joint_state_to_sim_index(position=position, velocity=velocity, env_ids=env_ids)
    command = robot.actuators.target_command
    command.set_position_index(value=position, env_ids=env_ids)
    command.set_velocity_index(value=velocity, env_ids=env_ids)
    command.set_effort_index(value=torch.zeros_like(position), env_ids=env_ids)



def track_height_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """根链接世界z与目标高度的指数奖励；平地z=0，返回(N,)无量纲分数。"""
    target = env.command_manager.get_command(command_name)[:, 0]
    height = env.scene['robot'].data.root_link_pos_w.torch[:, 2]
    return torch.exp(-(height - target).square() / std**2)


def horizontal_speed_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """根刚体COM的机体坐标水平速度平方和，返回(N,)，单位m²/s²。"""
    return env.scene['robot'].data.root_com_lin_vel_b.torch[:, :2].square().sum(dim=1)
