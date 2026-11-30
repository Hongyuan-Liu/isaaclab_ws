"""固定条件策略评估：按每环境等额完整回合统计检查点的速度误差、姿态与失败比例。"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import yaml

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate, to_dict

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

import g1_locomotion.tasks  # noqa: F401

TASK_IDS = {'velocity': 'G1Locomotion-Velocity-Flat-G1'}


class EpisodeQuota:
    """每个环境独立完成指定回合数；完成后继续仿真但不再计分。"""

    def __init__(self, num_envs, quota, step_dt):
        if num_envs < 1 or quota < 1 or step_dt <= 0:
            raise ValueError('num_envs, quota and step_dt must be positive')
        self.quota = quota
        self.step_dt = step_dt
        self.episodes = [[] for _ in range(num_envs)]
        # 每行依次累计线速度误差、偏航误差、关节姿态RMS、机体倾角和步数。
        self.running = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(num_envs)]

    @property
    def complete(self):
        return all(len(batch) == self.quota for batch in self.episodes)

    def update(self, linear_error, yaw_error, posture_rms, tilt, done, failed):
        for i, episodes in enumerate(self.episodes):
            if len(episodes) == self.quota:
                continue
            running = self.running[i]
            for column, value in enumerate((linear_error[i], yaw_error[i], posture_rms[i], tilt[i])):
                running[column] += float(value)
            running[4] += 1
            if bool(done[i]):
                means = tuple(running[column] / running[4] for column in range(4))
                episodes.append((*means, running[4] * self.step_dt, bool(failed[i])))
                self.running[i] = [0.0, 0.0, 0.0, 0.0, 0]

    def summary(self):
        """误差指标先在各回合内按步取平均，再对全部完整回合等权取平均；不按回合长短加权。"""
        if not self.complete:
            raise ValueError('Incomplete episode quotas; partial episodes cannot be compared')
        episodes = [episode for batch in self.episodes for episode in batch]
        return {
            'episodes_per_env': [len(batch) for batch in self.episodes],
            'mean_episode_linear_error_m_s': sum(e[0] for e in episodes) / len(episodes),
            'mean_episode_yaw_error_rad_s': sum(e[1] for e in episodes) / len(episodes),
            'mean_episode_posture_rms_rad': sum(e[2] for e in episodes) / len(episodes),
            'mean_episode_tilt_rad': sum(e[3] for e in episodes) / len(episodes),
            'mean_episode_duration_s': sum(e[4] for e in episodes) / len(episodes),
            'failure_fraction': sum(e[5] for e in episodes) / len(episodes),
        }


def assert_same_interface(expected, actual):
    """核对expected中的字段，并额外检查动作项和组内观测项的声明顺序。

    不检查expected未列出的顶层额外字段；调用方负责提供需要比较的配置。
    """
    differences = [key for key in expected if actual.get(key) != expected[key]]
    # dict相等不比较插入顺序，动作拼接与观测拼接却按声明顺序执行。
    # 仅显式比较功能项顺序；params等普通参数字典仍按键值比较。
    if not differences:
        for group_name, group in expected.get('observations', {}).items():
            if not isinstance(group, dict):
                continue
            names = [name for name, value in group.items() if isinstance(value, dict) and 'func' in value]
            other = actual['observations'][group_name]
            other_names = [name for name, value in other.items() if isinstance(value, dict) and 'func' in value]
            if names != other_names:
                differences.append(f'observations.{group_name}.term_order')
        action_names = [name for name, value in expected.get('actions', {}).items() if isinstance(value, dict)]
        other_action_names = [name for name, value in actual.get('actions', {}).items() if isinstance(value, dict)]
        if action_names != other_action_names:
            differences.append('actions.term_order')
    if differences:
        raise ValueError('Incompatible checkpoint interface: ' + ', '.join(differences))


class CourseConfigLoader(yaml.SafeLoader):
    """只接受官方配置中的tuple/slice标签，不执行任意Python对象。"""


def load_tuple(loader, node):
    return tuple(loader.construct_sequence(node))


def load_slice(loader, node):
    return slice(*loader.construct_sequence(node))


CourseConfigLoader.add_constructor('tag:yaml.org,2002:python/tuple', load_tuple)
CourseConfigLoader.add_constructor('tag:yaml.org,2002:python/object/apply:builtins.slice', load_slice)


def normalize(value):
    """递归整理待比较配置：移除解析生成的索引字段，并统一本工程包名前缀。"""
    if isinstance(value, dict):
        ignored = {'joint_ids', 'body_ids', 'fixed_tendon_ids', 'object_collection_ids'}
        return {key: normalize(item) for key, item in value.items() if key not in ignored}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, str):
        return re.sub(r'g1_locomotion', 'g1_course', value)
    return value


def interface(env_cfg, agent_cfg):
    """比较配置与当前磁盘模型；不把当前文件哈希当作训练时的不可变快照。"""
    robot = dict(env_cfg['scene']['robot'])
    model_path = Path(robot['spawn']['usd_path'])
    manifest = json.loads((model_path.parent / 'manifest.json').read_text())
    hashes = {}
    for relative, expected in manifest['files'].items():
        digest = hashlib.sha256((model_path.parent / relative).read_bytes()).hexdigest()
        if digest != expected['sha256']:
            raise ValueError(f'Model hash mismatch: {relative}')
        hashes[relative] = digest
    robot.pop('prim_path', None)  # 运行时将ENV_REGEX_NS展开，不属于策略契约。
    robot['spawn'] = dict(robot['spawn'], usd_path=model_path.name)
    robot['spawn'].pop('spawn_path', None)
    return normalize({
        'robot': robot, 'model_hashes': hashes,
        'actions': env_cfg['actions'], 'observations': env_cfg['observations'],
        'step_dt': env_cfg['sim']['dt'] * env_cfg['decimation'],
        'actor': agent_cfg['actor'], 'critic': agent_cfg['critic'],
        'obs_groups': agent_cfg['obs_groups'], 'clip_actions': agent_cfg['clip_actions'],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=list(TASK_IDS), default='velocity')
    parser.add_argument('--checkpoint', type=Path, required=True, help='待评估检查点的路径（建议绝对路径）')
    parser.add_argument('--num_envs', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--command', type=float, nargs=3, default=[0.5, 0.0, 0.0], metavar=('VX', 'VY', 'WZ'))
    parser.add_argument('--episode_length_s', type=float, default=20.0)
    parser.add_argument('--output', type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]  # 专项参数已消费，Hydra不再解析这些选项。
    if args.num_envs < 1 or args.episodes < 1 or args.episode_length_s <= 0:
        parser.error('num_envs, episodes and episode_length_s must be positive')
    cfg, agent = resolve_task_config(TASK_IDS[args.task], 'rsl_rl_cfg_entry_point')
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    current_interface = interface(to_dict(cfg), to_dict(agent))
    saved_env = yaml.load((args.checkpoint.parent / 'params/env.yaml').read_text(), Loader=CourseConfigLoader)
    saved_agent = yaml.load((args.checkpoint.parent / 'params/agent.yaml').read_text(), Loader=CourseConfigLoader)
    assert_same_interface(interface(saved_env, saved_agent), current_interface)
    # 只修改本次评估使用的配置对象：关闭课程、材质/质量随机化、推扰和观测噪声，固定命令与初态。
    cfg.seed = agent.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = args.episode_length_s
    cfg.curriculum.terrain = cfg.curriculum.velocity = None
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.scene.terrain.terrain_generator.seed = args.seed
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.scene.terrain.terrain_generator.num_cols = 1
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.events.material = cfg.events.torso_mass = cfg.events.push = None
    cfg.events.root_state.params['pose_range'] = {}
    cfg.events.joint_state.params['velocity_range'] = (0., 0.)
    cfg.observations.policy.enable_corruption = False
    command = cfg.commands.base_velocity
    command.rel_standing_envs = 0.0
    command.debug_vis = False
    command.ranges.lin_vel_x = (args.command[0], args.command[0])
    command.ranges.lin_vel_y = (args.command[1], args.command[1])
    command.ranges.ang_vel_z = (args.command[2], args.command[2])
    command.resampling_time_range = (args.episode_length_s, args.episode_length_s)
    with launch_simulation(cfg, args):
        env = instantiate(cfg)  # class_type在此时解析ManagerBasedRLEnv，运行时已启动。
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            agent.device = env.device
            torch.manual_seed(args.seed)
            runner = create_rsl_rl_runner(wrapped, agent)
            runner.load(str(args.checkpoint), map_location=env.device)
            policy = runner.get_inference_policy(device=env.device)
            # 构造包装器和算法后，用相同种子重新初始化环境，统一评估起点。
            env.reset(seed=args.seed)
            obs = wrapped.get_observations()
            quota = EpisodeQuota(env.num_envs, args.episodes, env.step_dt)
            max_steps = args.episodes * env.max_episode_length + args.episodes
            with torch.inference_mode():
                for _ in range(max_steps):
                    robot = env.scene['robot']
                    target = env.command_manager.get_command('base_velocity')
                    vel_diff = robot.data.root_lin_vel_b.torch[:, :2] - target[:, :2]
                    linear_error = torch.linalg.vector_norm(vel_diff, dim=1)
                    yaw_error = (robot.data.root_ang_vel_b.torch[:, 2] - target[:, 2]).abs()
                    # 姿态RMS：全关节相对默认姿态的均方根误差[rad]。
                    posture_error = robot.data.joint_pos.torch - robot.data.default_joint_pos.torch
                    posture_rms = torch.sqrt(torch.mean(torch.square(posture_error), dim=1))
                    # 机体倾角：机体Z轴与世界竖直向上的夹角(rad)，直立为0。
                    tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b.torch[:, 2], -1.0, 1.0))
                    actions = policy(obs)
                    obs, _, dones, _ = wrapped.step(actions)
                    # 指标取自本步推进前；done/失败标志取自本步结果，避免读取自动重置后的状态。
                    quota.update(linear_error.cpu().tolist(), yaw_error.cpu().tolist(),
                                 posture_rms.cpu().tolist(), tilt.cpu().tolist(),
                                 dones.cpu().tolist(), env.reset_terminated.cpu().tolist())
                    policy.reset(dones)
                    if quota.complete:
                        break
            report = dict(quota.summary(), task=args.task, seed=args.seed, command=args.command,
                          num_envs=args.num_envs, episode_length_s=args.episode_length_s,
                          checkpoint=str(args.checkpoint), interface=current_interface,
                          model_identity_scope='current files against manifests; no training-time hash snapshot',
                          metric_sampling='pre-step; episode means, then equal average over complete episodes',
                          conditions='fixed default state, no noise/startup randomization/push/curriculum')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
            print(json.dumps({key: value for key, value in report.items() if key != 'interface'}, ensure_ascii=False))
        finally:
            env.close()


if __name__ == '__main__':
    main()
