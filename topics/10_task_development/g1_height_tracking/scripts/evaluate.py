"""比较策略与PD或回放指定控制器；所有控制器共用同一场景与物理流程。"""

import argparse
import math
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import subprocess
import sys
import signal

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_height_tracking.experiment import PROJECT_DIR, build_contract, validate_resume, saved_initial_seed
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg, LEG_JOINT_NAMES
from g1_height_tracking.tasks.height.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg


STOP_REQUESTED = False


def request_stop(_signal, _frame):
    """只记录请求，避免KeyboardInterrupt落入第三方张量析构而被忽略。"""
    global STOP_REQUESTED
    STOP_REQUESTED = True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='指定检查点，保留官方params/run.json或已有contract/config.json')
    parser.add_argument('--mode', choices=['compare', 'trained', 'initial', 'pd'], default='compare')
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--episodes', type=int, default=2, help='每个副本的完整回合配额')
    parser.add_argument('--height', type=float, default=0.76, help='固定目标根高度m，范围0.72到0.80')
    parser.add_argument('--seed', type=int, default=2026, help='测试随机种子，与训练初始化seed分开')
    parser.add_argument('--play', action='store_true', help='回放，不要求采集完整回合配额')
    parser.add_argument('--steps', type=int, default=None, help='回放步数；回放时省略则持续运行')
    parser.add_argument('--viser-port', type=int, default=8080)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.num_envs < 1 or args.episodes < 1 or (args.steps is not None and args.steps < 1):
        parser.error('副本数、回合数和步数必须为正整数')
    if not 0 <= args.seed < 2**32 or not 1 <= args.viser_port <= 65535:
        parser.error('seed或端口超出范围')
    if (args.play and args.mode == 'compare') or (args.steps is not None and not args.play):
        parser.error('回放需指定单个--mode；--steps仅用于--play')
    if not 0.72 <= args.height <= 0.80:
        parser.error('--height必须在[0.72,0.80]m内')
    return args


def run_controller(env, wrapped, policy, mode, args):
    # 每组从同一测试seed、全部副本的真实初态开始；保留原任务扰动和结束条件。
    env.reset(seed=args.seed)
    obs = wrapped.get_observations()
    counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    returns = torch.zeros(env.num_envs, device=env.device)
    lengths = torch.zeros_like(counts)
    episodes = []
    errors = torch.zeros_like(returns)
    settled_errors = torch.zeros_like(returns)
    settled_counts = torch.zeros_like(counts)
    heights = torch.zeros_like(returns)
    horizontal_speeds = torch.zeros_like(returns)
    step = 0
    limit = args.steps if args.play else env.max_episode_length * args.episodes
    while env.sim.is_running() and (limit is None or step < limit):
        if STOP_REQUESTED:
            raise KeyboardInterrupt
        active = counts < args.episodes
        with torch.inference_mode():
            actions = torch.zeros((env.num_envs, 12), device=env.device) if mode == 'pd' else policy(obs)
            command = env.command_manager.get_command('base_height').clone()
            obs, reward, done, info = wrapped.step(actions)
        if STOP_REQUESTED:
            raise KeyboardInterrupt
        if not (torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()):
            raise RuntimeError('发现非有限观测或奖励')
        step += 1
        if args.play:
            continue  # 回放只推进显示，不将手动Reset事件计入正式回合统计。
        if (done.bool() & ~env.reset_buf).any():
            raise RuntimeError('正式评估检测到手动重置，结果作废，请在不操作Reset的条件下重跑')
        # 结束后的新回合观测不参与旧回合统计，旧回合的reward/done仍在本步返回。
        measurement = obs['policy'].clone()
        if done.any():
            measurement[done.bool()] = info['final_obs']['policy'][done.bool()]
        squared_error = (measurement[:, 0] - command[:, 0]).square()
        errors[active] += squared_error[active]
        # 全程指标保留过渡与失败；另报1s后的响应水平，不替代全程指标。
        settled = active & (lengths >= round(1.0 / env.step_dt))
        settled_errors[settled] += squared_error[settled]
        settled_counts[settled] += 1
        heights[active] += measurement[active, 0]
        horizontal_speeds[active] += measurement[active, 1:3].norm(dim=1)
        returns[active] += reward[active]
        lengths[active] += 1
        selected = (done.bool() & active).nonzero().flatten()
        for index in selected.tolist():
            episodes.append({'env': index, 'episode': counts[index].item(),
                             'return': returns[index].item(), 'seconds': lengths[index].item() * env.step_dt,
                             'height_rmse': math.sqrt(errors[index].item() / lengths[index].item()),
                             'settled_height_rmse': math.sqrt(settled_errors[index].item() / settled_counts[index].item())
                                 if settled_counts[index] else None,
                             'mean_height': heights[index].item() / lengths[index].item(),
                             'mean_horizontal_speed': horizontal_speeds[index].item() / lengths[index].item(),
                             'failure': bool(env.reset_terminated[index]), 'timeout': bool(info['time_outs'][index])})
        counts[selected] += 1
        errors[selected] = 0
        settled_errors[selected] = 0
        settled_counts[selected] = 0
        heights[selected] = 0
        horizontal_speeds[selected] = 0
        returns[selected] = 0
        lengths[selected] = 0
        if not args.play and (counts == args.episodes).all():
            break
    if not args.play and not (counts == args.episodes).all():
        raise RuntimeError('评估中断，未完成每副本回合配额，不能输出完整评估结论')
    metrics = {}
    for name in ('height_rmse', 'settled_height_rmse', 'mean_height', 'mean_horizontal_speed'):
        values = [row[name] for row in episodes if row[name] is not None]
        metrics[name] = sum(values) / len(values) if values else None
    metrics['settled_episodes'] = sum(row['settled_height_rmse'] is not None for row in episodes)
    return {**metrics, 'mode': mode, 'steps': step, 'counts': counts.tolist(), 'episodes': episodes,
            'mean_return': sum(row['return'] for row in episodes) / len(episodes) if episodes else None,
            'mean_seconds': sum(row['seconds'] for row in episodes) / len(episodes) if episodes else None,
            'failures': sum(row['failure'] for row in episodes), 'timeouts': sum(row['timeout'] for row in episodes)}


def main():
    args = parse_args()
    cfg = G1HeightEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.sim.visualizer_cfgs = [ViserVisualizerCfg(port=args.viser_port)]
    agent = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
    agent.device = args.device
    validate_resume(args.checkpoint, build_contract(cfg, agent))
    training_seed = saved_initial_seed(args.checkpoint)
    initial_reference = 'recorded_initial_seed' if (args.checkpoint.parent / 'contract.json').exists() else 'reconstructed_untrained'
    # 先核对训练契约，再显式覆盖评估命令；不修改权重或训练配置文件。
    cfg.commands.base_height.height_range = (args.height, args.height)
    cfg.seed = training_seed
    if args.mode == 'compare':
        # 每个控制器用全新进程启动相同环境，避免物理求解器缓存影响组间比较。
        results = []
        for mode in ('initial', 'pd', 'trained'):
            child = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                                    '--mode', mode], capture_output=True, text=True)
            if child.returncode != 0:
                raise RuntimeError(child.stdout + child.stderr)
            report_line = [line for line in child.stdout.splitlines() if line.startswith('[REPORT] ')][-1]
            report_path = Path(report_line.removeprefix('[REPORT] '))
            report_path.with_suffix('.log').write_text(child.stdout + child.stderr)
            results.extend(json.loads(report_path.read_text())['results'])
            print('[EVAL] ' + json.dumps({key: value for key, value in results[-1].items() if key != 'episodes'}), flush=True)
        output = PROJECT_DIR / 'reports' / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f_compare.json')
        output.write_text(json.dumps({'seed': args.seed, 'training_seed': training_seed, 'initial_policy_reference': initial_reference,
                                     'checkpoint': str(args.checkpoint.resolve()), 'num_envs': args.num_envs,
                                     'episodes_per_env': args.episodes, 'height': args.height, 'play': False, 'results': results}, indent=2))
        print(f'[REPORT] {output}', flush=True)
        return
    # 单控制器在物理循环边界处理Ctrl+C；compare父进程保留Python默认中断行为。
    signal.signal(signal.SIGINT, request_stop)
    env = None
    with launch_simulation(cfg, args):
        try:
            env = instantiate(cfg)
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            print('[READY] ' + json.dumps({'observation': list(wrapped.get_observations()['policy'].shape),
                                          'action_joints': LEG_JOINT_NAMES, 'all_joint_names': env.scene['robot'].joint_names}), flush=True)
            results = []
            for mode in (['initial', 'pd', 'trained'] if args.mode == 'compare' else [args.mode]):
                # 固定训练初始化seed，重建未学习网络；只为trained加载actor，包含归一化统计。
                torch.manual_seed(training_seed)
                runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
                if mode == 'trained':
                    runner.load(str(args.checkpoint), load_cfg={'actor': True}, strict=True, map_location=agent.device)
                policy = runner.get_inference_policy()
                results.append(run_controller(env, wrapped, policy, mode, args))
                print('[EVAL] ' + json.dumps({key: value for key, value in results[-1].items() if key != 'episodes'}), flush=True)
            report = {'seed': args.seed, 'training_seed': training_seed, 'initial_policy_reference': initial_reference, 'checkpoint': str(args.checkpoint.resolve()),
                      'play': args.play, 'height': args.height, 'num_envs': args.num_envs, 'episodes_per_env': args.episodes, 'results': results}
            output = PROJECT_DIR / 'reports' / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f.json')
            output.parent.mkdir(exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(f'[REPORT] {output}', flush=True)
        except KeyboardInterrupt:
            print('[STOPPED] 已中断并清理；未输出完整评估报告。', flush=True)
        finally:
            if env is not None:
                env.close()
            else:
                SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
