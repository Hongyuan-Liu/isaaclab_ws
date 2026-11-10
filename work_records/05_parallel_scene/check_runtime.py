"""真实并行场景验收，证据留在本目录；可选2副本验证索引泛化。"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parents[2]
script = root / 'topics/05_parallel_scene/g1_parallel_scene/scripts/run_parallel_scene.py'
assert script.is_file(), '尚未实现 run_parallel_scene.py'
num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
steps = 1200 if num_envs == 4 else 600
env = dict(os.environ, CUDA_VISIBLE_DEVICES='7', OMNI_KIT_ACCEPT_EULA='yes',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
result = subprocess.run([sys.executable, str(script), '--device', 'cuda:0', '--num-envs', str(num_envs),
                         '--steps', str(steps), '--viz', 'none'], cwd=root, env=env,
                        capture_output=True, text=True, timeout=150)
(root / f'work_records/05_parallel_scene/none_{num_envs}.log').write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.returncode

def records(label):
    prefix = f'[{label}] '
    return [json.loads(line[len(prefix):]) for line in result.stdout.splitlines() if line.startswith(prefix)]

scene = records('SCENE')[0]
assert scene['num_envs'] == num_envs and scene['joint_shape'] == [num_envs, 29]
assert scene['target_shape'] == [num_envs, 2]
for world, origin, local in zip(scene['root_world_m'], scene['env_origins_m'], scene['root_local_m']):
    assert max(abs(world[i] - origin[i] - local[i]) for i in range(3)) < 1e-5
    assert max(abs(local[i] - (0, 0, 1)[i]) for i in range(3)) < 1e-5
assert len(set(tuple(row) for row in scene['env_origins_m'])) == num_envs
physics = records('PHYSICS')[0]
assert physics['scaled_env'] == num_envs - 1
for i, (old, new) in enumerate(zip(physics['mass_before_kg'], physics['mass_after_kg'])):
    assert math.isclose(new, old * (1.2 if i == num_envs - 1 else 1), rel_tol=1e-5)
for i, (old, new) in enumerate(zip(physics['inertia_diag_before'], physics['inertia_diag_after'])):
    assert all(math.isclose(b, a * (1.2 if i == num_envs - 1 else 1), rel_tol=1e-5) for a, b in zip(old, new))
material = physics['ground_material_authored']
assert math.isclose(material['static_friction'], 0.8, abs_tol=1e-6)
assert math.isclose(material['dynamic_friction'], 0.6, abs_tol=1e-6)
resets = records('LOCAL_RESET')
assert len(resets) == steps // 600
for item in resets:
    assert item['env_ids'] == [1]
    for key in ('untouched_q_delta', 'untouched_qd_delta', 'untouched_command_delta',
                'selected_q_max', 'selected_qd_max', 'selected_command_max'):
        assert item[key] < 1e-6, (key, item)
for item in records('BATCH'):
    assert item['state_finite'] and item['max_error_rad'] < 0.12, item
    if item['step_in_cycle'] == 400:
        assert item['targets_rad'][1] == [0.0, 0.0]
        if num_envs > 2:
            assert item['q_rad'][0][0] > 0.05 and item['q_rad'][-1][0] > 0.5
final = records('RESULT')[0]
assert final['steps'] == steps and final['local_reset_count'] == steps // 600
assert final['state_finite'] and final['root_drift_m'] < 1e-5
assert final['mass_after_resets_kg'] == physics['mass_after_kg']
for before, after in zip(physics['inertia_diag_after'], final['inertia_after_resets']):
    assert all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(before, after))
assert 'listening *:' not in result.stdout + result.stderr
print(json.dumps({'scene': scene, 'physics': physics, 'local_resets': resets,
                  'batches': records('BATCH'), 'result': final}, indent=2, ensure_ascii=False))
