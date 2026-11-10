"""本工程独立的模型/任务/网络契约核对；不导入其他专题代码。"""

import ast
import hashlib
from importlib.metadata import version
import json

import yaml
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parents[1]


def build_contract(env_cfg, agent_cfg) -> dict:
    """记录模型、任务与网络契约；允许副本数、设备和本次训练轮数不同。"""
    environment = env_cfg.to_dict()
    robot = environment['scene']['robot']
    # 路径位置可变；资产身份由四层USD的实际字节决定，而不是绝对路径决定。
    expected_model = PACKAGE_DIR / 'assets/data/g1_29dof/g1_29dof_rev_1_0.usd'
    if Path(robot['spawn']['usd_path']).resolve() != expected_model.resolve():
        raise ValueError('本例仅支持包内已审计G1模型，实际usd_path与模型契约不符')
    robot['spawn']['usd_path'] = '<model_sha256>'
    model_dir = PACKAGE_DIR / 'assets/data/g1_29dof'
    model_hashes = {str(path.relative_to(model_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(model_dir.rglob('*.usd'))}
    functions = PACKAGE_DIR / 'tasks/standing/mdp/standing.py'
    function_ast = ast.dump(ast.parse(functions.read_text()))
    contract = {
        'schema': 1,
        'isaaclab_release': '3.0.0',
        'rsl_rl': version('rsl-rl-lib'),
        'torch': version('torch'),
        'model_sha256': model_hashes,
        'robot': robot,
        'scene': {key: value for key, value in environment['scene'].items()
                  if key not in ('num_envs', 'robot')},
        'task': {key: environment[key] for key in (
            'actions', 'observations', 'events', 'rewards', 'terminations', 'commands', 'curriculum',
            'decimation', 'episode_length_s', 'is_finite_horizon', 'compute_final_obs',
        )},
        'physics': {'dt': env_cfg.sim.dt, 'cfg': env_cfg.sim.physics.to_dict()},
        'task_function_ast_sha256': hashlib.sha256(function_ast.encode()).hexdigest(),
        'agent': {key: agent_cfg.to_dict()[key] for key in (
            'actor', 'critic', 'algorithm', 'obs_groups', 'clip_actions', 'num_steps_per_env',
            'init_at_random_ep_len',
        )},
        'observation_dim': 80,
        'action_dim': 12,
    }

    # JSON落盘将tuple转为list；先统一表示，避免相同配置在续训时被误判为不同。
    return json.loads(json.dumps(contract))


def normalize_modules(value):
    """只统一07与08的包名前缀，保留具体函数名和全部参数以核对同一个任务。"""
    if isinstance(value, dict):
        return {key: normalize_modules(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_modules(item) for item in value]
    if isinstance(value, str):
        for name in ('g1_standing_training.', 'g1_policy_evaluation.'):
            if value.startswith(name):
                return '<project>.' + value[len(name):]
    return value


def validate_checkpoint(checkpoint, env_cfg, agent_cfg):
    """加载前核对模型、任务和网络；返回训练初始化seed，用于重建初始策略基线。"""
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise ValueError('检查点不存在')
    if not (checkpoint.parent / 'contract.json').exists():
        return validate_native_checkpoint(checkpoint, build_contract(env_cfg, agent_cfg))
    saved = json.loads((checkpoint.parent / 'contract.json').read_text())
    current = build_contract(env_cfg, agent_cfg)
    if normalize_modules(saved) != normalize_modules(current):
        raise ValueError('检查点契约不匹配：请核对模型、观测/动作、任务及网络配置')
    snapshot = json.loads((checkpoint.parent / 'config.json').read_text())
    return int(snapshot['agent']['seed'])


class SnapshotLoader(yaml.SafeLoader):
    """只增加官方快照使用的tuple/slice标签，不执行任意Python对象构造。"""


SnapshotLoader.add_constructor('tag:yaml.org,2002:python/tuple',
                               lambda loader, node: tuple(loader.construct_sequence(node)))
SnapshotLoader.add_constructor('tag:yaml.org,2002:python/object/apply:builtins.slice',
                               lambda loader, node: slice(*loader.construct_sequence(node)))


def canonical_snapshot(value):
    """消除运行时展开的场景路径/名称选择索引，保留配置声明的实际含义。"""
    if isinstance(value, dict):
        result = {key: canonical_snapshot(item) for key, item in value.items() if key != 'spawn_path'}
        for prefix in ('joint', 'body', 'fixed_tendon'):
            if value.get(prefix + '_names') is not None:
                result[prefix + '_ids'] = '<resolved by names>'
        return result
    if isinstance(value, (list, tuple)):
        return [canonical_snapshot(item) for item in value]
    if isinstance(value, slice):
        return {'slice': [value.start, value.stop, value.step]}
    if isinstance(value, str):
        value = value.replace('/World/envs/env_[^/]+', '{ENV_REGEX_NS}')
        # 08只允许与07的同一站立任务对照，不统一其他专题的任务函数。
        for prefix in ('g1_standing_training.', 'g1_policy_evaluation.'):
            if value.startswith(prefix):
                return '<standing_project>.' + value[len(prefix):]
    return value


def validate_native_checkpoint(checkpoint, current):
    """核对官方保存的任务/网络配置与已审计资产，返回训练配置的seed。"""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError('检查点不存在')
    directory = checkpoint.parent
    manifest = json.loads((directory / 'run.json').read_text())
    if manifest.get('library') != 'rsl_rl':
        raise ValueError('检查点缺少官方RSL-RL运行记录')
    with (directory / 'params/env.yaml').open() as stream:
        environment = yaml.load(stream, Loader=SnapshotLoader)
    with (directory / 'params/agent.yaml').open() as stream:
        agent = yaml.load(stream, Loader=SnapshotLoader)
    robot = environment['scene']['robot']
    # 官方YAML不嵌入模型文件；同时检查当前与训练配置指向的USD都符合已审计资源。
    audit = json.loads((PACKAGE_DIR / 'assets/data/g1_29dof/manifest.json').read_text())['files']
    if current['model_sha256'] != {name: entry['sha256'] for name, entry in audit.items()}:
        raise ValueError('当前模型与已审计USD哈希不一致')
    entry_path = Path(robot['spawn']['usd_path'])
    expected_entry = current['model_sha256']['g1_29dof_rev_1_0.usd']
    if not entry_path.is_file() or hashlib.sha256(entry_path.read_bytes()).hexdigest() != expected_entry:
        raise ValueError('训练配置的实际入口USD与已审计G1入口不一致')
    model_dir = entry_path.parent
    for name, digest in current['model_sha256'].items():
        if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError('训练配置指向的机器人模型与当前模型不一致')
    robot['spawn']['usd_path'] = '<model_sha256>'
    saved = {
        'robot': robot,
        'scene': {key: value for key, value in environment['scene'].items() if key not in ('num_envs', 'robot')},
        'task': {key: environment[key] for key in current['task']},
        'physics': {'dt': environment['sim']['dt'], 'cfg': environment['sim']['physics']},
        'agent': {key: agent[key] for key in current['agent']},
    }
    expected = {key: current[key] for key in saved}
    if canonical_snapshot(saved) != canonical_snapshot(expected):
        differences = [key for key in saved if canonical_snapshot(saved[key]) != canonical_snapshot(expected[key])]
        raise ValueError(f'官方检查点配置不匹配：{differences}；核对模型、任务和网络配置')
    return int(agent['seed'])
