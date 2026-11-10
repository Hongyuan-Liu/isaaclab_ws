"""两轮真实控制验收：目标/状态分离、关节响应、复位和有限数据。"""

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parents[2]
script = root / 'topics/04_robot_control/g1_joint_control/scripts/control_joints.py'
assert script.is_file(), '尚未实现 control_joints.py'
record_dir = root / 'work_records/04_robot_control'
trace = record_dir / 'joint_response.csv'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='7', OMNI_KIT_ACCEPT_EULA='yes',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
result = subprocess.run([sys.executable, str(script), '--device', 'cuda:0', '--steps', '1600',
                         '--viz', 'none', '--csv', str(trace)],
                        cwd=root, env=env, capture_output=True, text=True, timeout=150)
(record_dir / 'none.log').write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.returncode

def records(label):
    prefix = f'[{label}] '
    return [json.loads(line[len(prefix):]) for line in result.stdout.splitlines() if line.startswith(prefix)]

info = records('CONTROL')[0]
assert info['joint_names'] == ['left_elbow_joint', 'right_elbow_joint']
assert len(set(info['joint_ids'])) == 2 and info['fixed_base'] is True
assert info['kp'] == [40.0, 40.0] and info['kd'] == [2.0, 2.0]
assert info['effort_limit_Nm'] == [25.0, 25.0]
resets = records('RESET')
assert [item['step'] for item in resets] == [0, 800]
for item in resets:
    for name in ('q_max_rad', 'qd_max_rad_s', 'position_target_max', 'velocity_target_max', 'effort_target_max'):
        assert item[name] < 1e-6, (name, item)
commands = records('COMMAND')
assert len(commands) == 8
assert all(item['q_change_without_step_rad'] < 1e-7 for item in commands)
assert abs(commands[1]['target_rad'][0] - commands[1]['q_before_rad'][0]) > 0.5
phases = records('PHASE_END')
assert len(phases) == 8
for item in phases:
    assert item['state_finite'] and item['max_error_rad'] < 0.1, item
    if item['phase'] == 1:
        assert item['q_rad'][0] > 0.5 and item['q_rad'][1] > 0.2
    if item['phase'] == 2:
        assert item['q_rad'][0] < -0.2 and item['q_rad'][1] < -0.05
final = records('RESULT')[0]
assert final['steps'] == 1600 and abs(final['simulated_seconds'] - 8.0) < 1e-8
assert final['reset_count'] == 2 and final['state_finite'] and final['root_drift_m'] < 1e-5
assert 'listening *:' not in result.stdout + result.stderr

with trace.open() as stream:
    rows = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(stream)]
assert len(rows) == 1600 and all(math.isfinite(value) for row in rows for value in row.values())
# 第201步首次切换非零目标，实际状态尚未瞬间到达目标。
assert abs(rows[200]['left_q_rad'] - rows[200]['left_target_rad']) > 0.1
for row in rows:
    assert abs(row['left_effort_est_start_Nm']) <= 25.0001
    assert abs(row['right_effort_est_start_Nm']) <= 25.0001
repeat_error = max(abs(rows[index]['left_q_rad'] - rows[index + 800]['left_q_rad']) for index in range(800))
assert repeat_error < 0.01, repeat_error
print(json.dumps({'control': info, 'phase_ends': phases, 'result': final,
                  'max_left_repeat_difference_rad': repeat_error,
                  'csv_rows': len(rows)}, indent=2, ensure_ascii=False))
