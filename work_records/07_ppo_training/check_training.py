"""真正运行训练入口，再检查权重、TensorBoard与续训迭代；所有产物留在记录目录。"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


root = Path(__file__).resolve().parents[2]
script = root / 'topics/07_ppo_training/g1_standing_training/scripts/train.py'
assert script.is_file(), '尚未实现专题07训练入口'
environment = dict(os.environ, CUDA_VISIBLE_DEVICES='7', OMNI_KIT_ACCEPT_EULA='yes',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')


def run(name, iterations, resume=None):
    args = [sys.executable, str(script), '--device', 'cuda:0', '--num-envs', '16',
            '--iterations', str(iterations), '--run-name', name, '--viz', 'none']
    if resume is not None:
        args += ['--resume', str(resume)]
    result = subprocess.run(args, cwd=root, env=environment, capture_output=True, text=True, timeout=180)
    (root / f'work_records/07_ppo_training/{name}.log').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (name, result.returncode, result.stdout[-2500:], result.stderr[-2500:])
    records = [json.loads(line.removeprefix('[RESULT] ')) for line in result.stdout.splitlines()
               if line.startswith('[RESULT] ')]
    assert len(records) == 1
    return records[0]


fresh = run('smoke', 3)
assert fresh['start_iteration'] == 0 and fresh['last_iteration'] == 2 and fresh['completed_iterations'] == 3
fresh_dir = Path(fresh['log_dir'])
checkpoint = fresh_dir / 'model_2.pt'
assert checkpoint.exists() and fresh['actor_changed']
saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
assert saved['iter'] == 2 and saved['optimizer_state_dict']['state']
assert all(torch.isfinite(value).all() for value in saved['actor_state_dict'].values())
events = EventAccumulator(str(fresh_dir)).Reload()
for tag in ('Loss/value', 'Loss/surrogate', 'Loss/learning_rate', 'Policy/mean_std'):
    values = events.Scalars(tag)
    assert len(values) == 3 and all(math.isfinite(item.value) for item in values), (tag, values)
assert 'listening *:' not in (root / 'work_records/07_ppo_training/smoke.log').read_text()
resume = run('resume', 2, checkpoint)
assert resume['start_iteration'] == 3 and resume['last_iteration'] == 4 and resume['completed_iterations'] == 2
assert resume['optimizer_restored'] and resume['actor_changed'] and Path(resume['log_dir']) != fresh_dir
assert checkpoint.stat().st_size > 0
assert (Path(resume['log_dir']) / 'model_4.pt').exists()
(root / 'work_records/07_ppo_training/smoke_results.json').write_text(json.dumps({'fresh': fresh, 'resume': resume}, indent=2))
print(json.dumps({'fresh': fresh, 'resume': resume}, indent=2))
