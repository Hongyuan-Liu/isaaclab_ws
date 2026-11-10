"""本章验收用的小规模完整回合检查；正式评估入口在专题08实现。"""

import argparse
import json
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from g1_standing_training.experiment import build_contract, validate_resume
from g1_standing_training.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from g1_standing_training.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg


parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['initial', 'trained', 'pd'], required=True)
parser.add_argument('--checkpoint', type=Path, required=True)
args = parser.parse_args()
cfg = G1StandingEnvCfg()
cfg.scene.num_envs = 16
cfg.sim.device = 'cuda:0'
agent_cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
agent_cfg.device = cfg.sim.device
validate_resume(args.checkpoint, build_contract(cfg, agent_cfg))
env = None
with launch_simulation(cfg, {'device': 'cuda:0', 'visualizer': []}):
    try:
        env = instantiate(cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        torch.manual_seed(42)  # 与生产入口相同，重建训练前的随机网络。
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        if args.mode == 'trained':
            runner.load(str(args.checkpoint), map_location=agent_cfg.device)
        policy = runner.get_inference_policy()
        # 各控制器在独立进程中用相同测试seed、相同16副本与每副本2回合，保持扰动开启。
        env.reset(seed=2026)
        obs = wrapped.get_observations()
        counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        returns = torch.zeros(env.num_envs, device=env.device)
        lengths = torch.zeros_like(counts)
        episodes = []
        quota = 2
        for step in range(env.max_episode_length * quota + 1):
            active = counts < quota
            with torch.inference_mode():
                action = torch.zeros((env.num_envs, 12), device=env.device) if args.mode == 'pd' else policy(obs)
                obs, reward, done, info = wrapped.step(action)
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
            returns[active] += reward[active]
            lengths[active] += 1
            finished = (done.bool() & active).nonzero().flatten()
            for index in finished.tolist():
                episodes.append({'env': index, 'return': returns[index].item(), 'steps': lengths[index].item(),
                                 'timeout': bool(info['time_outs'][index]),
                                 'failure': bool(env.reset_terminated[index])})
            counts[finished] += 1
            returns[finished] = 0
            lengths[finished] = 0
            if (counts == quota).all():
                break
        assert counts.tolist() == [quota] * env.num_envs
        result = {'mode': args.mode, 'seed': 2026, 'num_envs': env.num_envs, 'episodes_per_env': quota,
                  'episodes': episodes,
                  'mean_return': sum(item['return'] for item in episodes) / len(episodes),
                  'mean_seconds': sum(item['steps'] for item in episodes) * env.step_dt / len(episodes),
                  'timeouts': sum(item['timeout'] for item in episodes),
                  'failures': sum(item['failure'] for item in episodes)}
        print('[EVAL] ' + json.dumps(result), flush=True)
    finally:
        if env is not None:
            env.close()
        else:
            SimulationContext.clear_instance()
