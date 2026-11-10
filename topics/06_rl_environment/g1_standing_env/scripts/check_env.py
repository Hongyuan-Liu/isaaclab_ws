"""显式构造Manager-based G1站立环境，用零动作或有界随机动作检查交互。"""

import argparse
import json

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_standing_env.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg, LEG_JOINT_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-envs', type=int, default=4, help='并行副本数')
    parser.add_argument('--steps', type=int, default=None, help='环境交互步上限；省略则持续运行')
    parser.add_argument('--mode', choices=('zero', 'random'), default='zero', help='零动作或[-0.5,0.5]随机动作')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--viser-port', type=int, default=8080)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.num_envs < 1 or (args.steps is not None and args.steps < 1):
        parser.error('--num-envs和--steps必须为正整数')
    if not 1 <= args.viser_port <= 65535:
        parser.error('--viser-port必须在1到65535之间')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed必须在0到2**32-1之间')
    return args


def main() -> None:
    args = parse_args()
    cfg = G1StandingEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.sim.visualizer_cfgs = [ViserVisualizerCfg(port=args.viser_port)]
    env = None
    with launch_simulation(cfg, args):
        try:
            # 环境内部创建SimulationContext和InteractiveScene，再创建各管理器。
            env = instantiate(cfg)
            observations, _ = env.reset(seed=args.seed)
            print('[CONTRACT] ' + json.dumps({
                'environment_class': type(env).__name__, 'fixed_base': env.scene['robot'].is_fixed_base,
                'num_envs': env.num_envs, 'observation_shape': list(observations['policy'].shape),
                'action_dim': env.action_manager.total_action_dim, 'action_joint_names': LEG_JOINT_NAMES,
                'physics_dt': env.physics_dt, 'environment_dt': env.step_dt, 'decimation': cfg.decimation,
                'reward_terms': env.reward_manager.active_terms, 'termination_terms': env.termination_manager.active_terms,
                'event_terms': env.event_manager.active_terms,
            }), flush=True)
            terminated_counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            truncated_counts = torch.zeros_like(terminated_counts)
            completed_steps = 0
            print('[READY] Manager-based环境已就绪；零动作仍由PD保持默认姿态，不是关闭电机。', flush=True)
            try:
                while env.sim.is_running() and (args.steps is None or completed_steps < args.steps):
                    actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
                    if args.mode == 'random':
                        actions.uniform_(-0.5, 0.5)
                    # 物理子步、奖励、结束检测和自动复位都在env.step内部。
                    with torch.inference_mode():
                        observations, reward, terminated, truncated, info = env.step(actions)
                    completed_steps += 1
                    terminated_counts += terminated
                    truncated_counts += truncated
                    if not (torch.isfinite(observations['policy']).all() and torch.isfinite(reward).all()):
                        raise RuntimeError('环境返回NaN/Inf')
                    if completed_steps % 50 == 0 or (terminated | truncated).any():
                        print('[SAMPLE] ' + json.dumps({
                            'step': completed_steps, 'mean_reward': reward.mean().item(),
                            'mean_returned_height_m': observations['policy'][:, 0].mean().item(),
                            'terminated_ids': terminated.nonzero().flatten().tolist(),
                            'truncated_ids': truncated.nonzero().flatten().tolist(),
                        }), flush=True)
            except KeyboardInterrupt:
                print('[INFO] 收到Ctrl+C，结束环境交互并清理资源。', flush=True)
            print('[RESULT] ' + json.dumps({
                'mode': args.mode, 'environment_steps': completed_steps,
                'physics_steps': env.sim.get_physics_step_count(), 'simulated_seconds': completed_steps * env.step_dt,
                'terminated_per_env': terminated_counts.tolist(), 'truncated_per_env': truncated_counts.tolist(),
                'observation_finite': bool(torch.isfinite(observations['policy']).all().item()),
            }), flush=True)
        finally:
            if env is not None:
                env.close()
            else:
                SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
