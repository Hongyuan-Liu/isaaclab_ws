"""检查G1关节、驱动及固定或浮动基座的默认姿态PD响应。"""

import argparse
import json

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg

from g1_asset_basics.assets.g1 import JOINT_NAMES
from g1_asset_basics.scene_cfg import RobotSceneCfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=240, help="物理步数；dt=0.005秒。")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)

    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num_envs与--steps必须大于0")

    return args


def report_robot(robot):
    if robot.num_joints != 29 or set(robot.joint_names) != set(JOINT_NAMES):
        raise RuntimeError("模型关节集合与29DOF资产配置不一致")
    print("fixed_base:", robot.is_fixed_base)
    print("joint_names (runtime order):", json.dumps(robot.joint_names))
    print("body_names:", json.dumps(robot.body_names))
    for name in ("default_joint_pos", "joint_pos", "joint_vel", "joint_stiffness", "joint_damping", "joint_armature",
                 "joint_effort_limits", "joint_vel_limits", "joint_pos_limits", "soft_joint_pos_limits",
                 "body_mass", "body_inertia"):
        value = getattr(robot.data, name).torch
        if not torch.isfinite(value).all():
            raise RuntimeError(f"{name}包含非有限值")
        print(name, "shape=", tuple(value.shape), "env0=", value[0].detach().cpu().tolist())


def main():
    args = parse_args()
    sim_cfg = SimulationCfg(dt=0.005, render_interval=4, device=args.device, physics=PhysxCfg())
    scene_cfg = RobotSceneCfg(num_envs=args.num_envs, env_spacing=3.0)
    scene_cfg.robot.spawn.fix_root_link = args.fixed_base
    with launch_simulation(sim_cfg, args):
        # 仿真运行时启动后才构造SimulationContext和场景运行对象。
        sim = SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(3.0, 3.0, 2.5), target=(0.0, 0.0, 0.7))
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        # 默认根姿态相对副本原点；写入物理后端需要世界位置。
        root_pose = robot.data.default_root_pose.torch.clone()
        root_pose[:, :3] += scene.env_origins
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()
        if robot.is_fixed_base != args.fixed_base:
            raise RuntimeError("运行时基座类型与加载选项不一致")
        report_robot(robot)
        print("env_origins_m:", scene.env_origins.detach().cpu().tolist())
        print("initial_root_pose_w xyzw:", robot.data.root_pose_w.torch.detach().cpu().tolist())

        initial_pose = robot.data.root_pose_w.torch.clone()
        # 目标先进入本地缓冲，write_data_to_sim送往物理后端，step推进，update刷新状态。
        for step in range(args.steps):
            if not sim.is_running():
                raise RuntimeError(f"仿真提前关闭：{step}/{args.steps}步")
            robot.actuators.target_command.set_position_index(value=robot.data.default_joint_pos.torch)
            scene.write_data_to_sim()
            sim.step(render=(step + 1) % sim_cfg.render_interval == 0)
            scene.update(sim_cfg.dt)

        final_pose = robot.data.root_pose_w.torch
        if not torch.isfinite(final_pose).all():
            raise RuntimeError("最终根位姿包含非有限值")
        print("root_pose_w xyzw:", final_pose.detach().cpu().tolist())
        print("root_displacement_m:", (final_pose[:, :3]-initial_pose[:, :3]).detach().cpu().tolist())
        print("max_abs_joint_error_rad:", (robot.data.joint_pos.torch-robot.data.default_joint_pos.torch).abs().max().item())
        print(f"completed_steps={args.steps}, simulated_seconds={args.steps*sim_cfg.dt:.3f}")


if __name__ == "__main__":
    main()
