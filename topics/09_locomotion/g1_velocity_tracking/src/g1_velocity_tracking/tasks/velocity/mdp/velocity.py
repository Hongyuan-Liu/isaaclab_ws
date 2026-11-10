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



def foot_contacts(env, sensor_cfg):
    """返回选中脚的接触标志(N,2)，合接触法向力范数超过1N视为接触。"""
    forces = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch[:, sensor_cfg.body_ids]
    return (forces.norm(dim=-1) > 1.0).float()
