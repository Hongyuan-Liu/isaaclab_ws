"""只读CPU核对：注册、配置组合、模型字节与Standing的play命令。"""

import contextlib
import hashlib
import importlib
import io
import json
from pathlib import Path

import gymnasium as gym

from isaaclab_tasks.utils import resolve_task_config


def main():
    results = {}
    for package, task in [
        ('g1_ppo_training', 'G1PpoTraining-Velocity-G1'),
        ('g1_policy_playback', 'G1PolicyPlayback-Velocity-G1'),
        ('g1_task_extension', 'G1TaskExtension-Velocity-G1'),
    ]:
        importlib.import_module(package + '.tasks')
        with contextlib.redirect_stdout(io.StringIO()):
            cfg, agent = resolve_task_config(task, 'rsl_rl_cfg_entry_point', overrides=[])
        assert cfg.scene.num_envs == 4096 and agent.num_steps_per_env == 24
        assert cfg.sim.dt * cfg.decimation == 0.02
        assert agent.actor.hidden_dims == [512, 256, 128] and agent.clip_actions is None
        model = Path(cfg.scene.robot.spawn.usd_path)
        manifest = json.loads((model.parent / 'manifest.json').read_text())
        for relative, expected in manifest['files'].items():
            path = model.parent / relative
            assert path.stat().st_size == expected['bytes']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256']
        results[task] = {
            'entry_point': gym.spec(task).entry_point,
            'num_envs': cfg.scene.num_envs,
            'step_dt_s': cfg.sim.dt * cfg.decimation,
            'models_verified': len(manifest['files']),
            'actor_hidden_dims': agent.actor.hidden_dims,
        }
    with contextlib.redirect_stdout(io.StringIO()):
        standing, agent = resolve_task_config('G1TaskExtension-Standing-G1', 'rsl_rl_cfg_entry_point', overrides=[])
    assert standing.commands.base_velocity.rel_standing_envs == 1.0
    assert standing.rewards.gait is None and standing.rewards.clearance is None
    assert standing.rewards.standing_posture.weight == -0.2
    assert standing.curriculum.velocity is None and standing.curriculum.terrain is None
    assert agent.experiment_name == 'g1_task_extension_standing'
    standing.play_mode()
    for field in ['lin_vel_x', 'lin_vel_y', 'ang_vel_z']:
        assert getattr(standing.commands.base_velocity.ranges, field) == (0., 0.)
    results['G1TaskExtension-Standing-G1'] = {
        'experiment_name': agent.experiment_name,
        'play_command_all_zero': True,
        'gait_and_clearance_disabled': True,
        'posture_weight': standing.rewards.standing_posture.weight,
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
