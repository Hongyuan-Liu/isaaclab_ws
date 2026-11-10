"""加载固定基座 G1，核对关节、刚体与状态；同一流程可选官方 Viser。"""

import argparse
import json

import torch

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import Articulation, AssetBaseCfg
from isaaclab.cloner import ReplicateSession
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import clone
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_asset_inspection.assets.g1 import G1_CFG, G1_USD_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=None, help='物理步上限；省略则持续运行，Ctrl+C 停止')
    parser.add_argument('--viser-port', type=int, default=8080, help='Viser 网页端口；只有 --viz viser 时启用')
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps 必须为正整数；持续运行请省略此选项')
    if not 1 <= args.viser_port <= 65535:
        parser.error('--viser-port 必须在 1 到 65535 之间')
    return args


def print_robot_info(robot: Articulation) -> None:
    """按运行时顺序列出关节；数据读取只在初始化之后进行。"""
    masses = robot.data.body_mass.torch
    inertias = robot.data.body_inertia.torch
    limits = robot.data.joint_pos_limits.torch
    stiffness = robot.data.joint_stiffness.torch
    damping = robot.data.joint_damping.torch
    finite = all(torch.isfinite(value).all().item() for value in (masses, inertias, limits, stiffness, damping))
    print('[ASSET] ' + json.dumps({
        'usd_path': str(G1_USD_PATH), 'fixed_base': robot.is_fixed_base,
        'num_instances': robot.num_instances, 'num_joints': robot.num_joints, 'num_bodies': robot.num_bodies,
        'joint_names': robot.joint_names, 'body_names': robot.body_names,
        'joint_position_shape': list(robot.data.joint_pos.torch.shape),
        'mass_kg': masses[0].sum().item(), 'physical_values_finite': finite,
        'root_position_w_m': robot.data.root_pos_w.torch.tolist(),
    }), flush=True)
    print('[JOINTS] index name q_rad lower_rad upper_rad kp_Nm_per_rad kd_Nm_s_per_rad effort_limit_Nm', flush=True)
    for index, name in enumerate(robot.joint_names):
        print(f'{index:02d} {name} {robot.data.joint_pos.torch[0, index].item():.5f} '
              f'{limits[0, index, 0].item():.5f} {limits[0, index, 1].item():.5f} '
              f'{stiffness[0, index].item():.5f} {damping[0, index].item():.5f} '
              f'{robot.data.joint_effort_limits.torch[0, index].item():.2f}', flush=True)


def main() -> None:
    args = parse_args()
    sim_cfg = SimulationCfg(
        dt=0.005, device=args.device, physics=PhysxCfg(),
        # 提供官方显示配置；是否启用仍由 --viz 决定。
        visualizer_cfgs=[ViserVisualizerCfg(port=args.viser_port)],
    )
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        try:
            # 1. 声明同一组资产，让物理与可选显示使用同一份模型来源。
            robot_cfg = clone(G1_CFG)
            ground_cfg = AssetBaseCfg(prim_path='/World/Ground', spawn=sim_utils.GroundPlaneCfg(size=(10.0, 10.0)))
            light_cfg = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=1000.0))
            with ReplicateSession((robot_cfg, ground_cfg, light_cfg), num_clones=1, env_spacing=0.0):
                robot = Articulation(robot_cfg)
                ground_cfg.spawn.func(ground_cfg.prim_path, ground_cfg.spawn)
                light_cfg.spawn.func(light_cfg.prim_path, light_cfg.spawn)

            # 2. reset 初始化物理句柄和显示器，此后才能读取机器人数据。
            sim.reset()
            sim_dt = sim.get_physics_dt()
            joint_pos = robot.data.default_joint_pos.torch.clone()
            joint_vel = robot.data.default_joint_vel.torch.clone()
            robot.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel)
            robot.reset()
            # 关节状态和驱动目标是两件事；本节只保持初始目标，不生成动作轨迹。
            robot.actuators.target_command.set_position_index(value=joint_pos)
            initial_root = robot.data.root_pos_w.torch.clone()
            print_robot_info(robot)
            print('[READY] G1 已初始化；骨盆固定，关节由模型自带 PD 驱动保持初始目标。', flush=True)

            completed_steps = 0
            try:
                while sim.is_running() and (args.steps is None or completed_steps < args.steps):
                    # 3. 先提交目标，再计算物理，最后使状态缓存更新到新时刻。
                    robot.write_data_to_sim()
                    sim.step()
                    robot.update(sim_dt)
                    completed_steps += 1
            except KeyboardInterrupt:
                print('[INFO] 收到 Ctrl+C，结束检查并清理资源。', flush=True)

            state_finite = all(torch.isfinite(value).all().item() for value in (
                robot.data.root_pos_w.torch, robot.data.joint_pos.torch, robot.data.joint_vel.torch,
            ))
            steps = sim.get_physics_step_count()
            print('[RESULT] ' + json.dumps({
                'steps': steps, 'simulated_seconds': steps * sim_dt, 'fixed_base': robot.is_fixed_base,
                'state_finite': state_finite,
                'root_drift_m': (robot.data.root_pos_w.torch - initial_root).abs().max().item(),
                'max_joint_offset_rad': (robot.data.joint_pos.torch - joint_pos).abs().max().item(),
            }), flush=True)
        finally:
            SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
