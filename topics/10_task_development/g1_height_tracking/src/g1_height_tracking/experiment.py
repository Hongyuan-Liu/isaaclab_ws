"""本工程的检查点配置核对；兼容官方训练记录与既有实验，不组织训练循环。"""

import ast
import hashlib
from importlib.metadata import version
import json

import yaml
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parents[1]


def serialize_config(value):
    """实体选择配置含slice索引，明确记录其起止与步幅，不把未知对象静默转字符串。"""
    if isinstance(value, slice):
        return {'slice': [value.start, value.stop, value.step]}
    raise TypeError(f'配置不可序列化: {type(value).__name__}')


def build_contract(env_cfg, agent_cfg) -> dict:
    """记录模型、任务与网络契约；允许副本数、设备和本次训练轮数不同。"""
    environment = env_cfg.to_dict()
    robot = environment['scene']['robot']
    # 路径位置可变；资产身份由四层USD的实际字节决定，而不是绝对路径决定。
    expected = PACKAGE_DIR / 'assets/data/g1_29dof/g1_29dof_rev_1_0.usd'
    if Path(robot['spawn']['usd_path']).resolve() != expected.resolve():
        raise ValueError('实际USD路径与包内已审计模型不一致')
    robot['spawn']['usd_path'] = '<model_sha256>'
    model_dir = PACKAGE_DIR / 'assets/data/g1_29dof'
    model_hashes = {str(path.relative_to(model_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(model_dir.rglob('*.usd'))}
    functions = PACKAGE_DIR / 'tasks/height/mdp/height.py'
    function_ast = ast.dump(ast.parse(functions.read_text())) + ast.dump(ast.parse((PACKAGE_DIR / 'tasks/height/height_command.py').read_text()))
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
        'observation_dim': 81,
        'action_dim': 12,
    }

    # JSON落盘将tuple转为list；先统一表示，避免相同配置在续训时被误判为不同。
    return json.loads(json.dumps(contract, default=serialize_config))


def validate_resume(checkpoint: Path, contract: dict) -> None:
    """评估加载前核对新旧记录；保留检查点与原运行目录，拒绝不匹配的任务或网络。"""
    if not (checkpoint.parent / 'contract.json').exists():
        validate_native_checkpoint(checkpoint, contract)
        return
    metadata_path = checkpoint.parent / 'contract.json'
    if not checkpoint.is_file() or not metadata_path.is_file():
        raise ValueError('续训需要检查点及同目录的contract.json，请保留完整运行目录。')
    saved = json.loads(metadata_path.read_text())
    if saved != contract:
        differences = sorted(key for key in saved.keys() | contract.keys() if saved.get(key) != contract.get(key))
        raise ValueError(f'续训契约不匹配：{differences}；请核对模型、任务、算法和网络配置。')


def saved_initial_seed(checkpoint):
    """已有审计记录读取原始初始化seed；官方快照只提供训练seed，供参考网络使用。"""
    directory = Path(checkpoint).parent
    run_path = directory / 'run.json'
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    if 'initial_policy_seed' in run:
        return int(run['initial_policy_seed'])
    if (directory / 'config.json').exists():
        return int(json.loads((directory / 'config.json').read_text())['agent']['seed'])
    with (directory / 'params/agent.yaml').open() as stream:
        return int(yaml.load(stream, Loader=SnapshotLoader)['seed'])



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
