"""资产检查：加载G1，改变一个关节的目标角度，读取PD控制下的实际运动。

此脚本手动推进基础仿真实验，不运行强化学习任务；正式训练和策略演示仍由官方CLI管理运行流程。
"""

import argparse
import math

import torch

import isaaclab.sim as sim_utils

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass, instantiate, replace
from isaaclab_physx.physics import PhysxCfg

from g1_locomotion.assets.g1 import G1_CFG, JOINT_NAMES


HOLD_STEPS = 40  # 先保持初始目标40个物理步，即0.2秒。


# InteractiveSceneCfg提供num_envs、env_spacing等通用场景设置。
@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """场景对象配置；环境数量和间距由inspect_robot.py创建配置时传入。"""

    # 配置所有并行环境共用的平面地面，场景路径为/World/ground。
    # AssetBaseCfg配置场景资源，GroundPlaneCfg指定生成平面地面。
    ground = AssetBaseCfg(
        prim_path="/World/ground",           # 地面在USD场景中的路径。
        spawn=sim_utils.GroundPlaneCfg(),    # 创建平面地面，默认可见尺寸为100×100 m。
    )

    # 复制G1配置，在每个并行环境下创建名为Robot的节点。
    # robot是场景字段名，运行时用scene["robot"]取得机器人。
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # 配置所有并行环境共用的穹顶灯。
    light = AssetBaseCfg(
        prim_path="/World/Light",                        # 灯光在USD场景中的路径。
        spawn=sim_utils.DomeLightCfg(intensity=750.0),   # 灯光强度为750，值越大越亮。
    )


# 读取命令行：运行规模、要控制的关节，以及目标角度增加多少。
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1, help="并行环境数量，默认1。")
    parser.add_argument("--steps", type=int, default=240, help="总物理步数，需大于40；每步0.005秒。")
    parser.add_argument("--joint-name", default="left_knee_joint", help="要改变目标的完整关节名，默认左膝。")
    parser.add_argument("--target-offset", type=float, default=0.2, help="相对默认角度增加多少rad，默认0.2。")
    # 同时提供--fixed-base和--no-fixed-base；本实验默认固定根部，只观察关节运动。
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    add_launcher_args(parser)  # 加入官方--device、--viz等启动选项。
    args = parser.parse_args()
    # 总步数必须超过40，否则程序还没改变目标就结束了。
    if args.num_envs < 1 or args.steps <= HOLD_STEPS:
        parser.error("--num_envs必须大于0，--steps必须大于40，才能观察目标改变后的运动")
    if not math.isfinite(args.target_offset):  # 拒绝NaN、正无穷和负无穷等无效角度。
        parser.error("--target-offset必须是有限数值")
    return args


def report_robot(robot, joint_id):
    # 先确认加载了多少个环境、多少个关节，根部是否固定。
    print(f"[MODEL] environments={robot.num_instances} joints={robot.num_joints} fixed_base={robot.is_fixed_base}")
    # robot.data保存状态和参数；[0, joint_id]表示第0个环境里所选关节的数据。
    # .torch按PyTorch张量访问数据，.item()取出单个数值用于打印。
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
    # 1. 准备配置：每步0.005秒，每4步更新一次显示，使用Isaac Sim PhysX。
    args = parse_args()
    sim_cfg = SimulationCfg(dt=0.005, render_interval=4, device=args.device, physics=PhysxCfg())
    scene_cfg = RobotSceneCfg(num_envs=args.num_envs, env_spacing=3.0)  # 环境原点间隔3米。
    scene_cfg.robot.spawn.fix_root_link = args.fixed_base  # 在模型加载前决定是否固定根部。

    # 2. 启动仿真，再创建地面、机器人和灯光；离开with时关闭运行时。
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)  # 创建负责初始化和推进仿真的对象。
        # 设置相机位置和注视点，单位m；只影响观察视角，不改变机器人位置。
        sim.set_camera_view(eye=(3.0, 3.0, 2.5), target=(0.0, 0.0, 0.7))
        scene = instantiate(scene_cfg)   # 根据配置创建场景，实际加载机器人、地面和灯光。
        sim.reset()                      # 完成物理初始化，随后才能正常读写机器人状态。
        robot = scene["robot"]           # 用场景配置字段名取得机器人对象。

        # 核对29个关节的名称是否齐全、基座类型是否正确，再检查用户选择的关节。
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
        # 每行对应一个环境：[x, y, z, qx, qy, qz, qw]，位置单位m，朝向使用xyzw四元数。
        root_pose = robot.data.default_root_pose.torch.clone()

        # 只给前三列位置加环境原点：例如(0, 0, 0.8)+(3, 0, 0)=(3, 0, 0.8)。
        root_pose[:, :3] += scene.env_origins

        # 上面只改了数据，这一步才将位置和朝向写给仿真中的机器人。
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        # 根速度、关节角和关节速度也写入默认值。这是在设置起点，不是控制关节运动。
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())

        # 清理场景对象的内部数据，准备本次运行。
        scene.reset()

        # 4. 准备关节目标。复制默认角度，避免改变配置中的默认值。
        # target_pos为(N, 29)：每行一个环境，每列一个关节，单位rad。
        target_pos = robot.data.default_joint_pos.torch.clone()
        # 先算出各环境中这个关节的新目标。默认左膝：0.3+0.2=0.5 rad，暂不发送。
        new_target = target_pos[:, joint_id] + args.target_offset
        # limits每行有两个数，分别是该关节的软限位下界和上界，单位rad。
        limits = robot.data.soft_joint_pos_limits.torch[:, joint_id]
        # 只要任一环境的新目标无效或越界，就报错，不自动改动用户指定的目标。
        if not torch.isfinite(new_target).all() or torch.any(new_target < limits[:, 0]) or torch.any(
            new_target > limits[:, 1]
        ):
            raise ValueError("新目标超出所选关节的软限位，请减小--target-offset")

        report_robot(robot, joint_id)
        # 初始时刻同时打印“想让关节到哪”和“关节实际在哪”，便于对照后续读数。
        print(
            f"[STATE] time_s=0.000 target_rad={target_pos[0, joint_id].item():.4f} "
            f"actual_rad={robot.data.joint_pos.torch[0, joint_id].item():.4f}"
        )

        # 5. 开始控制。前40步保持初始目标；此后只改变所选关节，其他28个目标不变。
        for step in range(args.steps):
            # 如果仿真提前关闭，报告实际完成了多少步，不把中途退出当作实验完成。
            if not sim.is_running():
                raise RuntimeError(f"仿真提前关闭：{step}/{args.steps}步")

            if step == HOLD_STEPS:
                # step从0计数，此时已经跑完40步，即0.2秒，接下来执行第41步。
                # 先记录此刻的实际角度和旧目标，用于确认关节没有被直接写到新位置。
                before = robot.data.joint_pos.torch[0, joint_id].item()
                old_target = target_pos[0, joint_id].item()
                # :选择全部环境，joint_id只选一个关节；这里只改目标，不改实际关节角。
                target_pos[:, joint_id] = new_target
                print(
                    f"[TARGET] time_s={step * sim_cfg.dt:.3f} old_rad={old_target:.4f} "
                    f"new_rad={new_target[0].item():.4f} actual_before_rad={before:.4f}"
                )

            # 先把目标角度放到机器人的目标数据中，再交给物理引擎，由PD计算驱动力矩。
            robot.actuators.target_command.set_position_index(value=target_pos)
            scene.write_data_to_sim()
            # 推进一个物理步；每4步请求一次画面更新，关闭查看器时仍计算物理。
            sim.step(render=(step + 1) % sim_cfg.render_interval == 0)
            scene.update(sim_cfg.dt)  # 更新状态数据，随后才能读取这一步的运动结果。

            # 每0.2秒、改变目标后的第一步及最后一步，读取一次实际角度。
            if (step + 1) % 40 == 0 or step == HOLD_STEPS or step + 1 == args.steps:
                # 读取所有环境中所选关节的实际角度；打印时只取第0个环境。
                actual = robot.data.joint_pos.torch[:, joint_id]
                if not torch.isfinite(actual).all():
                    raise RuntimeError("关节角度包含NaN或无穷值")
                print(
                    f"[STATE] time_s={(step + 1) * sim_cfg.dt:.3f} "
                    f"target_rad={target_pos[0, joint_id].item():.4f} actual_rad={actual[0].item():.4f}"
                )

        # 6. 比较最终实际角度与新目标，只统计所选关节，不把其他关节的误差混进来。
        actual = robot.data.joint_pos.torch[:, joint_id]
        # 每个环境分别计算|实际角度-目标角度|，单位rad。
        error = (actual - target_pos[:, joint_id]).abs()
        if not torch.isfinite(error).all():
            raise RuntimeError("最终关节误差包含NaN或无穷值")
        # 前两个角度显示第0个环境，max_error_rad则取所有环境中的最大误差。
        # 仿真时间是步数×0.005秒，不等于程序实际运行耗时。
        print(
            f"[RESULT] completed_steps={args.steps} simulated_seconds={args.steps * sim_cfg.dt:.3f} "
            f"target_rad={target_pos[0, joint_id].item():.4f} actual_rad={actual[0].item():.4f} "
            f"max_error_rad={error.max().item():.4f}"
        )


if __name__ == "__main__":
    main()
