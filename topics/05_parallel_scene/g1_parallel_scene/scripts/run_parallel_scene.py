"""InteractiveScene 管理多台 G1：批量目标、局部复位与物理参数读写。"""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_parallel_scene.scenes.g1_scene_cfg import G1SceneCfg

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-envs', type=int, default=4, help='机器人副本数，至少2个以演示局部复位')
    parser.add_argument('--steps', type=int, default=None, help='物理步上限；省略则持续运行，Ctrl+C停止')
    parser.add_argument('--viser-port', type=int, default=8080, help='Viser端口，仅 --viz viser 时启用')
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.num_envs < 2:
        parser.error('--num-envs 至少为2，本例需要保留未重置副本作对照')
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps 必须为正整数')
    if not 1 <= args.viser_port <= 65535:
        parser.error('--viser-port 必须在1到65535之间')
    return args


def reset_robots(scene: InteractiveScene, env_ids: list[int]) -> None:
    """只复位选中行的关节状态、内部缓冲与命令；固定根部不移动。"""
    robot = scene['robot']
    position = robot.data.default_joint_pos.torch[env_ids].clone()
    velocity = robot.data.default_joint_vel.torch[env_ids].clone()
    robot.write_joint_state_to_sim_index(position=position, velocity=velocity, env_ids=env_ids)
    scene.reset(env_ids=env_ids)
    command = robot.actuators.target_command
    command.set_position_index(value=position, env_ids=env_ids)
    command.set_velocity_index(value=torch.zeros_like(velocity), env_ids=env_ids)
    command.set_effort_index(value=torch.zeros_like(position), env_ids=env_ids)


def demonstrate_physics(scene: InteractiveScene, sim: SimulationContext) -> int:
    """读生成后的地面材质；只改变最后一台骨盆的质量与惯性并读回。"""
    robot = scene['robot']
    body_ids, _ = robot.find_bodies('pelvis')
    mass_before = robot.data.body_mass.torch[:, body_ids].clone()
    inertia_before = robot.data.body_inertia.torch[:, body_ids].clone()
    selected = [scene.num_envs - 1]
    robot.set_masses_index(masses=mass_before[selected] * 1.2, body_ids=body_ids, env_ids=selected)
    robot.set_inertias_index(inertias=inertia_before[selected] * 1.2, body_ids=body_ids, env_ids=selected)
    # 这是OpenUSD接口读取已生成的材质属性，不冒充接触对摩擦测量。
    material = sim.stage.GetPrimAtPath('/World/Ground/physicsMaterial')
    print('[PHYSICS] ' + json.dumps({
        'scaled_env': selected[0], 'body_name': 'pelvis',
        'mass_before_kg': mass_before[:, 0].tolist(),
        'mass_after_kg': robot.data.body_mass.torch[:, body_ids[0]].tolist(),
        'inertia_diag_before': inertia_before[:, 0][:, [0, 4, 8]].tolist(),
        'inertia_diag_after': robot.data.body_inertia.torch[:, body_ids[0]][:, [0, 4, 8]].tolist(),
        'ground_material_authored': {
            'static_friction': material.GetAttribute('physics:staticFriction').Get(),
            'dynamic_friction': material.GetAttribute('physics:dynamicFriction').Get(),
            'restitution': material.GetAttribute('physics:restitution').Get(),
        },
    }), flush=True)
    return body_ids[0]


def main() -> None:
    args = parse_args()
    scene_cfg = G1SceneCfg(num_envs=args.num_envs, env_spacing=2.0)
    sim_cfg = SimulationCfg(
        dt=0.005, device=args.device, physics=PhysxCfg(),
        visualizer_cfgs=[ViserVisualizerCfg(port=args.viser_port)],
    )
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        try:
            # 1. 由场景配置创建全部实体；本脚本不再逐项构造Articulation/地面。
            # 官方配置的class_type指向InteractiveScene，启动后再由框架加载实现。
            scene = instantiate(scene_cfg)
            sim.reset()
            robot = scene['robot']
            sim_dt = sim.get_physics_dt()
            joint_ids, joint_names = robot.find_joints(['left_elbow_joint', 'right_elbow_joint'], preserve_order=True)
            robot.write_joint_stiffness_to_sim_index(
                stiffness=torch.full((args.num_envs, 2), 40.0, device=sim.device), joint_ids=joint_ids,
            )
            robot.write_joint_damping_to_sim_index(
                damping=torch.full((args.num_envs, 2), 2.0, device=sim.device), joint_ids=joint_ids,
            )
            left_targets = torch.linspace(0.15, 0.6, args.num_envs, device=sim.device)
            original_targets = torch.stack((left_targets, -0.5 * left_targets), dim=-1)
            targets = original_targets.clone()
            initial_roots = robot.data.root_link_pos_w.torch.clone()
            pelvis_id = demonstrate_physics(scene, sim)
            print('[SCENE] ' + json.dumps({
                'num_envs': scene.num_envs, 'joint_names': joint_names, 'joint_ids': joint_ids,
                'joint_shape': list(robot.data.joint_pos.torch.shape), 'target_shape': list(targets.shape),
                'env_origins_m': scene.env_origins.tolist(), 'root_world_m': initial_roots.tolist(),
                'root_local_m': (initial_roots - scene.env_origins).tolist(),
                'env_prim_paths': scene.env_prim_paths,
            }), flush=True)
            all_ids = list(range(args.num_envs))
            selected = [1]
            untouched = [i for i in all_ids if i not in selected]
            command = robot.actuators.target_command
            completed_steps = 0
            local_reset_count = 0
            print('[READY] 场景统一管理多台G1；第200步仅复位env1，每600步重启本例控制周期。', flush=True)
            try:
                while sim.is_running() and (args.steps is None or completed_steps < args.steps):
                    cycle, step_in_cycle = divmod(completed_steps, 600)
                    if step_in_cycle == 0:
                        reset_robots(scene, all_ids)
                        targets.copy_(original_targets)
                    if step_in_cycle == 200:
                        # 2. 不跨物理步比较：证明局部复位立即不改其他行。
                        q_before = robot.data.joint_pos.torch.clone()
                        qd_before = robot.data.joint_vel.torch.clone()
                        command_before = command.position.torch.clone()
                        reset_robots(scene, selected)
                        # 本例自己的循环目标也要同步，否则下一步会写回旧目标。
                        targets[selected] = 0.0
                        local_reset_count += 1
                        print('[LOCAL_RESET] ' + json.dumps({
                            'cycle': cycle, 'env_ids': selected,
                            'untouched_q_delta': (robot.data.joint_pos.torch[untouched] - q_before[untouched]).abs().max().item(),
                            'untouched_qd_delta': (robot.data.joint_vel.torch[untouched] - qd_before[untouched]).abs().max().item(),
                            'untouched_command_delta': (command.position.torch[untouched] - command_before[untouched]).abs().max().item(),
                            'selected_q_max': robot.data.joint_pos.torch[selected].abs().max().item(),
                            'selected_qd_max': robot.data.joint_vel.torch[selected].abs().max().item(),
                            'selected_command_max': max(command.position.torch[selected].abs().max().item(),
                                                        command.velocity.torch[selected].abs().max().item(),
                                                        command.effort.torch[selected].abs().max().item()),
                        }), flush=True)

                    # 3. N行对应N台，2列对应左右肘；统一提交和更新由场景接管。
                    command.set_position_index(value=targets, joint_ids=joint_ids)
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(sim_dt)
                    completed_steps += 1
                    if step_in_cycle + 1 in (200, 400):
                        q = robot.data.joint_pos.torch[:, joint_ids]
                        print('[BATCH] ' + json.dumps({
                            'cycle': cycle, 'step_in_cycle': step_in_cycle + 1,
                            'targets_rad': targets.tolist(), 'q_rad': q.tolist(),
                            'max_error_rad': (q - targets).abs().max().item(),
                            'state_finite': bool(torch.isfinite(robot.data.joint_pos.torch).all().item()
                                                 and torch.isfinite(robot.data.joint_vel.torch).all().item()),
                        }), flush=True)
            except KeyboardInterrupt:
                print('[INFO] 收到Ctrl+C，停止场景实验并清理资源。', flush=True)
            print('[RESULT] ' + json.dumps({
                'steps': sim.get_physics_step_count(), 'local_reset_count': local_reset_count,
                'simulated_seconds': sim.get_physics_step_count() * sim_dt,
                'state_finite': bool(torch.isfinite(robot.data.joint_pos.torch).all().item()
                                     and torch.isfinite(robot.data.joint_vel.torch).all().item()),
                'root_drift_m': torch.linalg.vector_norm(robot.data.root_link_pos_w.torch - initial_roots, dim=-1).max().item(),
                'mass_after_resets_kg': robot.data.body_mass.torch[:, pelvis_id].tolist(),
                'inertia_after_resets': robot.data.body_inertia.torch[:, pelvis_id][:, [0, 4, 8]].tolist(),
            }), flush=True)
        finally:
            SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
