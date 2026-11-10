"""固定基座 G1：两个肘关节跟踪分段位置目标，其余关节保持零位目标。"""

import argparse
import csv
import json
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import Articulation, AssetBaseCfg
from isaaclab.cloner import ReplicateSession
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import clone
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_joint_control.assets.g1 import G1_CFG


CONTROLLED_JOINTS = ['left_elbow_joint', 'right_elbow_joint']
PHASE_TARGETS = ((0.0, 0.0), (0.6, 0.3), (-0.3, -0.15), (0.0, 0.0))
PHASE_STEPS = 200
ELBOW_STIFFNESS = 40.0
ELBOW_DAMPING = 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=None, help='物理步上限；省略则持续循环，Ctrl+C 停止')
    parser.add_argument('--viser-port', type=int, default=8080, help='官方 Viser 网页端口，仅 --viz viser 时启用')
    parser.add_argument('--csv', type=Path, help='可选：将逐步目标、实际状态和估计力矩写入此 CSV 文件')
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps 必须为正整数；持续运行请省略')
    if not 1 <= args.viser_port <= 65535:
        parser.error('--viser-port 必须在 1 到 65535 之间')
    return args


def reset_robot(robot: Articulation) -> None:
    """复位物理关节状态、内部状态及三类命令；固定根部不移动。"""
    position = robot.data.default_joint_pos.torch.clone()
    velocity = robot.data.default_joint_vel.torch.clone()
    robot.write_joint_state_to_sim_index(position=position, velocity=velocity)
    robot.reset()
    # 清旧目标是独立步骤；robot.reset() 不替代物理状态/命令写入。
    command = robot.actuators.target_command
    command.set_position_index(value=position)
    command.set_velocity_index(value=torch.zeros_like(velocity))
    command.set_effort_index(value=torch.zeros_like(position))


def main() -> None:
    args = parse_args()
    sim_cfg = SimulationCfg(
        dt=0.005, device=args.device, physics=PhysxCfg(),
        visualizer_cfgs=[ViserVisualizerCfg(port=args.viser_port)],
    )
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        trace_file = None
        try:
            # 1. 只有这一份场景；资产登记同时服务物理与可选显示。
            robot_cfg = clone(G1_CFG)
            ground_cfg = AssetBaseCfg(prim_path='/World/Ground', spawn=sim_utils.GroundPlaneCfg(size=(10.0, 10.0)))
            light_cfg = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=1000.0))
            with ReplicateSession((robot_cfg, ground_cfg, light_cfg), num_clones=1, env_spacing=0.0):
                robot = Articulation(robot_cfg)
                ground_cfg.spawn.func(ground_cfg.prim_path, ground_cfg.spawn)
                light_cfg.spawn.func(light_cfg.prim_path, light_cfg.spawn)
            sim.reset()
            sim_dt = sim.get_physics_dt()

            # 2. 按名称解析关节顺序，局部张量的两列固定为左肘、右肘。
            joint_ids, joint_names = robot.find_joints(CONTROLLED_JOINTS, preserve_order=True)
            if joint_names != CONTROLLED_JOINTS:
                raise RuntimeError(f'模型关节不符合预期：{joint_names}')
            targets = torch.tensor(PHASE_TARGETS, dtype=torch.float32, device=sim.device)
            limits = robot.data.joint_pos_limits.torch[0, joint_ids]
            if not ((targets >= limits[:, 0]) & (targets <= limits[:, 1])).all().item():
                raise ValueError('阶段目标超出当前模型的关节限位')

            # 只覆盖这两个关节的 PD；其余关节沿用 USD 增益，力矩上限也不改。
            kp_before = robot.data.joint_stiffness.torch[0, joint_ids].tolist()
            robot.write_joint_stiffness_to_sim_index(
                stiffness=torch.full((1, 2), ELBOW_STIFFNESS, device=sim.device), joint_ids=joint_ids,
            )
            robot.write_joint_damping_to_sim_index(
                damping=torch.full((1, 2), ELBOW_DAMPING, device=sim.device), joint_ids=joint_ids,
            )
            initial_root = robot.data.root_link_pos_w.torch.clone()
            print('[CONTROL] ' + json.dumps({
                'joint_names': joint_names, 'joint_ids': joint_ids, 'fixed_base': robot.is_fixed_base,
                'kp_from_usd': kp_before,
                'kp': robot.data.joint_stiffness.torch[0, joint_ids].tolist(),
                'kd': robot.data.joint_damping.torch[0, joint_ids].tolist(),
                'effort_limit_Nm': robot.data.joint_effort_limits.torch[0, joint_ids].tolist(),
                'root_position_w_m': initial_root.tolist(),
                'root_quaternion_xyzw': robot.data.root_link_quat_w.torch.tolist(),
                'root_linear_velocity_w_m_s': robot.data.root_link_lin_vel_w.torch.tolist(),
                'root_angular_velocity_w_rad_s': robot.data.root_link_ang_vel_w.torch.tolist(),
                'root_linear_velocity_b_m_s': robot.data.root_link_lin_vel_b.torch.tolist(),
            }), flush=True)

            writer = None
            if args.csv is not None:
                args.csv.parent.mkdir(parents=True, exist_ok=True)
                trace_file = args.csv.open('w', newline='')
                writer = csv.writer(trace_file)
                writer.writerow(('step', 'cycle', 'phase', 'time_s',
                                 'left_target_rad', 'left_q_rad', 'left_qd_rad_s', 'left_effort_est_start_Nm',
                                 'right_target_rad', 'right_q_rad', 'right_qd_rad_s', 'right_effort_est_start_Nm'))

            command = robot.actuators.target_command
            cycle_steps = PHASE_STEPS * len(PHASE_TARGETS)
            completed_steps = 0
            reset_count = 0
            print('[READY] 左右肘每秒切换目标；每4秒复位，骨盆固定，其余27关节保持零位目标。', flush=True)
            try:
                while sim.is_running() and (args.steps is None or completed_steps < args.steps):
                    cycle, step_in_cycle = divmod(completed_steps, cycle_steps)
                    phase = step_in_cycle // PHASE_STEPS
                    if step_in_cycle == 0:
                        # 3. 复位不推进物理，也不重启整个世界。
                        reset_robot(robot)
                        reset_count += 1
                        print('[RESET] ' + json.dumps({
                            'step': completed_steps, 'cycle': cycle,
                            'q_max_rad': robot.data.joint_pos.torch.abs().max().item(),
                            'qd_max_rad_s': robot.data.joint_vel.torch.abs().max().item(),
                            'position_target_max': command.position.torch.abs().max().item(),
                            'velocity_target_max': command.velocity.torch.abs().max().item(),
                            'effort_target_max': command.effort.torch.abs().max().item(),
                        }), flush=True)

                    # 4. 只给两个肘关节写局部(1,2)目标，其余目标保持复位时的值。
                    target = targets[phase].unsqueeze(0)
                    q_before = robot.data.joint_pos.torch[0, joint_ids].clone()
                    command.set_position_index(value=target, joint_ids=joint_ids)
                    if step_in_cycle % PHASE_STEPS == 0:
                        print('[COMMAND] ' + json.dumps({
                            'cycle': cycle, 'phase': phase, 'target_rad': target[0].tolist(),
                            'q_before_rad': q_before.tolist(),
                            'q_change_without_step_rad': (robot.data.joint_pos.torch[0, joint_ids] - q_before).abs().max().item(),
                        }), flush=True)

                    # 5. 设置缓冲不等于运动：提交→物理步→更新缓存，才能读取响应。
                    robot.write_data_to_sim()
                    # 隐式PD只提供步前状态计算的估计，不冒充求解器实际测量力矩。
                    effort_est = robot.actuators.applied_effort.torch[0, joint_ids].clone()
                    sim.step()
                    robot.update(sim_dt)
                    completed_steps += 1
                    q = robot.data.joint_pos.torch[0, joint_ids]
                    qd = robot.data.joint_vel.torch[0, joint_ids]
                    if writer is not None:
                        writer.writerow((completed_steps, cycle, phase, completed_steps * sim_dt,
                                         target[0, 0].item(), q[0].item(), qd[0].item(), effort_est[0].item(),
                                         target[0, 1].item(), q[1].item(), qd[1].item(), effort_est[1].item()))
                    if completed_steps % PHASE_STEPS == 0:
                        print('[PHASE_END] ' + json.dumps({
                            'cycle': cycle, 'phase': phase, 'target_rad': target[0].tolist(),
                            'q_rad': q.tolist(), 'qd_rad_s': qd.tolist(),
                            'effort_est_start_Nm': effort_est.tolist(),
                            'max_error_rad': (q - target[0]).abs().max().item(),
                            'state_finite': bool(torch.isfinite(robot.data.joint_pos.torch).all().item()
                                                 and torch.isfinite(robot.data.joint_vel.torch).all().item()),
                        }), flush=True)
            except KeyboardInterrupt:
                print('[INFO] 收到 Ctrl+C，停止控制并清理资源。', flush=True)

            steps = sim.get_physics_step_count()
            print('[RESULT] ' + json.dumps({
                'steps': steps, 'simulated_seconds': steps * sim_dt, 'reset_count': reset_count,
                'state_finite': bool(torch.isfinite(robot.data.joint_pos.torch).all().item()
                                     and torch.isfinite(robot.data.joint_vel.torch).all().item()),
                'root_drift_m': torch.linalg.vector_norm(robot.data.root_link_pos_w.torch - initial_root, dim=-1).max().item(),
            }), flush=True)
        finally:
            if trace_file is not None:
                trace_file.close()
            SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
