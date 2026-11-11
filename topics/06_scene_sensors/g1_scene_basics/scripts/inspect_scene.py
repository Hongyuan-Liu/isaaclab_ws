"""检查并行原点、单副本状态写入、接触历史和地形射线。"""

import argparse
import json

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg

from g1_scene_basics.assets.g1 import FEET_NAMES, JOINT_NAMES
from g1_scene_basics.scene_cfg import RobotSceneCfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=240, help="物理步数；dt=0.005秒。")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--offset-env", type=int, default=0)
    parser.add_argument("--offset-x", type=float, default=0.25, help="初始化时仅平移选定副本的世界X位置，单位米。")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num_envs与--steps必须大于0")
    if not 0 <= args.offset_env < args.num_envs:
        parser.error("--offset-env超出副本范围")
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
        contact_sensor = scene["contact_forces"]
        print("contact_body_names:", json.dumps(contact_sensor.body_names))
        feet_ids = [contact_sensor.body_names.index(name) for name in FEET_NAMES]
        print("physics_dt_s=0.005, contact_period_s=0.005, ray_period_s=0.02, render_period_s=0.02")
        # 在物理推进前验证索引写入；物理推进后各浮动副本都可能运动。
        before = robot.data.root_pose_w.torch.clone()
        selected = before[args.offset_env:args.offset_env+1].clone()
        selected[:, 0] += args.offset_x
        robot.write_root_pose_to_sim_index(root_pose=selected, env_ids=[args.offset_env])
        delta = robot.data.root_pose_w.torch - before
        expected = torch.zeros_like(delta)
        expected[args.offset_env, 0] = args.offset_x
        torch.testing.assert_close(delta, expected, rtol=0.0, atol=1.0e-6)
        print("selected_env_write_delta:", delta.detach().cpu().tolist())
        initial_pose = robot.data.root_pose_w.torch.clone()
        # 目标先进入本地缓冲，write_data_to_sim送往物理后端，step推进，update刷新状态。
        for step in range(args.steps):
            if not sim.is_running():
                raise RuntimeError(f"仿真提前关闭：{step}/{args.steps}步")
            robot.actuators.target_command.set_position_index(value=robot.data.default_joint_pos.torch)
            scene.write_data_to_sim()
            sim.step(render=(step + 1) % sim_cfg.render_interval == 0)
            scene.update(sim_cfg.dt)
            if step == 0 or (step+1) % 40 == 0 or step+1 == args.steps:
                forces = contact_sensor.data.net_normal_forces_w.torch
                history = contact_sensor.data.net_normal_forces_w_history.torch
                hits = scene["height_scanner"].data.ray_hits_w.torch
                if not torch.isfinite(forces).all() or not torch.isfinite(history).all():
                    raise RuntimeError("接触力或历史含非有限值")
                valid = torch.isfinite(hits).all(dim=-1)
                if not valid.all():
                    raise RuntimeError("向下射线没有全部命中无限平面")
                print("step=", step+1, "normal_forces_w=", tuple(forces.shape),
                      "history=", tuple(history.shape), "ray_hits_w=", tuple(hits.shape),
                      "finite_ray_fraction=", valid.float().mean().item(),
                      "max_normal_force_N=", forces.norm(dim=-1).max().item())
                print("feet_normal_force_N env0:", forces[0, feet_ids].detach().cpu().tolist(),
                      "feet_air_time_s env0:", contact_sensor.data.current_air_time.torch[0, feet_ids].detach().cpu().tolist(),
                      "feet_contact_time_s env0:", contact_sensor.data.current_contact_time.torch[0, feet_ids].detach().cpu().tolist())
                if valid.any():
                    print("ray_hit_z_range_m:", hits[..., 2][valid].min().item(), hits[..., 2][valid].max().item())
        final_pose = robot.data.root_pose_w.torch
        if not torch.isfinite(final_pose).all():
            raise RuntimeError("最终根位姿包含非有限值")
        print("root_pose_w xyzw:", final_pose.detach().cpu().tolist())
        print("root_displacement_m:", (final_pose[:, :3]-initial_pose[:, :3]).detach().cpu().tolist())
        print("max_abs_joint_error_rad:", (robot.data.joint_pos.torch-robot.data.default_joint_pos.torch).abs().max().item())
        print(f"completed_steps={args.steps}, simulated_seconds={args.steps*sim_cfg.dt:.3f}")


if __name__ == "__main__":
    main()
