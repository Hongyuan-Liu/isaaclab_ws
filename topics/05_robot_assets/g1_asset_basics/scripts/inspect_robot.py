"""加载G1，改变一个关节的目标角度，读取PD控制下的实际运动。"""

import argparse
import math

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg

from g1_asset_basics.assets.g1 import JOINT_NAMES
from g1_asset_basics.scene_cfg import RobotSceneCfg


HOLD_STEPS = 40  # 先保持初始目标40个物理步，即0.2秒。


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1, help="并行环境数量，默认1。")
    parser.add_argument("--steps", type=int, default=240, help="总物理步数，需大于40；每步0.005秒。")
    parser.add_argument("--joint-name", default="left_knee_joint", help="要改变目标的完整关节名，默认左膝。")
    parser.add_argument("--target-offset", type=float, default=0.2, help="相对默认角度增加多少rad，默认0.2。")
    # 保留基座加载选项；本章关节控制实验使用默认的固定基座。
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps <= HOLD_STEPS:
        parser.error("--num_envs必须大于0，--steps必须大于40，才能观察目标改变后的运动")
    if not math.isfinite(args.target_offset):
        parser.error("--target-offset必须是有限数值")
    return args


def report_robot(robot, joint_id):
    # 只打印所选关节，第0个环境的参数；避免输出所有连杆和关节的大数组。
    print(f"[MODEL] environments={robot.num_instances} joints={robot.num_joints} fixed_base={robot.is_fixed_base}")
    data = robot.data
    print(
        f"[JOINT] name={robot.joint_names[joint_id]} index={joint_id} "
        f"initial_rad={data.default_joint_pos.torch[0, joint_id].item():.4f} "
        f"kp={data.joint_stiffness.torch[0, joint_id].item():.2f} "
        f"kd={data.joint_damping.torch[0, joint_id].item():.2f} "
        f"effort_limit_nm={data.joint_effort_limits.torch[0, joint_id].item():.2f} "
        f"velocity_limit_rad_s={data.joint_vel_limits.torch[0, joint_id].item():.2f}"
    )


def main():
    # 1. 准备配置；此时尚未创建机器人。
    args = parse_args()
    sim_cfg = SimulationCfg(dt=0.005, render_interval=4, device=args.device, physics=PhysxCfg())
    scene_cfg = RobotSceneCfg(num_envs=args.num_envs, env_spacing=3.0)
    scene_cfg.robot.spawn.fix_root_link = args.fixed_base

    # 2. 启动仿真，再创建地面、机器人和灯光；离开with时关闭运行时。
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(3.0, 3.0, 2.5), target=(0.0, 0.0, 0.7))
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        if robot.num_joints != 29 or set(robot.joint_names) != set(JOINT_NAMES):
            raise RuntimeError("模型关节名称与G1 29DOF配置不一致")
        if robot.is_fixed_base != args.fixed_base:
            raise RuntimeError("实际基座类型与加载选项不一致")
        if args.joint_name not in robot.joint_names:
            raise ValueError(f"模型中没有关节：{args.joint_name}")

        # 按名称查数据列，不能把JOINT_NAMES清单中的下标直接拿来控制关节。
        joint_id = robot.joint_names.index(args.joint_name)

        # 3. 写入初态。默认根位置相对环境原点，写入时要换算成世界坐标。
        # 先复制默认位姿，避免下面的修改影响默认值。
        root_pose = robot.data.default_root_pose.torch.clone()

        # 只给前三列位置加环境原点：例如(0, 0, 0.8)+(3, 0, 0)=(3, 0, 0.8)。
        root_pose[:, :3] += scene.env_origins

        # 上面只改了数据，这一步才将位置和朝向写给仿真中的机器人。
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()

        # 4. 复制一份控制目标，开始时与初态相同；只计算所选关节的新目标。
        # 每行一个环境，每列一个关节，单位rad。
        target_pos = robot.data.default_joint_pos.torch.clone()
        new_target = target_pos[:, joint_id] + args.target_offset
        limits = robot.data.soft_joint_pos_limits.torch[:, joint_id]
        if not torch.isfinite(new_target).all() or torch.any(new_target < limits[:, 0]) or torch.any(
            new_target > limits[:, 1]
        ):
            raise ValueError("新目标超出所选关节的软限位，请减小--target-offset")
        
        report_robot(robot, joint_id)
        print(
            f"[STATE] time_s=0.000 target_rad={target_pos[0, joint_id].item():.4f} "
            f"actual_rad={robot.data.joint_pos.torch[0, joint_id].item():.4f}"
        )

        # 5. 先保持初始目标，再改变所选关节的目标。只在初始化时直接写过实际角度。
        for step in range(args.steps):
            if not sim.is_running():
                raise RuntimeError(f"仿真提前关闭：{step}/{args.steps}步")
            
            if step == HOLD_STEPS:
                # 记录修改前的实际角度，然后只改目标数组中的这一列。
                before = robot.data.joint_pos.torch[0, joint_id].item()
                old_target = target_pos[0, joint_id].item()
                target_pos[:, joint_id] = new_target
                print(
                    f"[TARGET] time_s={step * sim_cfg.dt:.3f} old_rad={old_target:.4f} "
                    f"new_rad={new_target[0].item():.4f} actual_before_rad={before:.4f}"
                )

            # 设置目标 → 交给物理引擎 → 推进一步 → 更新状态。其他关节的目标保持不变。
            robot.actuators.target_command.set_position_index(value=target_pos)
            scene.write_data_to_sim()
            sim.step(render=(step + 1) % sim_cfg.render_interval == 0)
            scene.update(sim_cfg.dt)

            # 每0.2秒、改变目标后的第一步及最后一步，读取一次实际角度。
            if (step + 1) % 40 == 0 or step == HOLD_STEPS or step + 1 == args.steps:
                actual = robot.data.joint_pos.torch[:, joint_id]
                if not torch.isfinite(actual).all():
                    raise RuntimeError("关节角度包含NaN或无穷值")
                print(
                    f"[STATE] time_s={(step + 1) * sim_cfg.dt:.3f} "
                    f"target_rad={target_pos[0, joint_id].item():.4f} actual_rad={actual[0].item():.4f}"
                )

        # 6. 比较最终实际角度与新目标，只统计所选关节，不把其他关节的误差混进来。
        actual = robot.data.joint_pos.torch[:, joint_id]
        error = (actual - target_pos[:, joint_id]).abs()
        if not torch.isfinite(error).all():
            raise RuntimeError("最终关节误差包含NaN或无穷值")
        print(
            f"[RESULT] completed_steps={args.steps} simulated_seconds={args.steps * sim_cfg.dt:.3f} "
            f"target_rad={target_pos[0, joint_id].item():.4f} actual_rad={actual[0].item():.4f} "
            f"max_error_rad={error.max().item():.4f}"
        )


if __name__ == "__main__":
    main()
