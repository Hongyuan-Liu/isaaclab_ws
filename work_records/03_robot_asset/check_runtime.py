"""实际运行单副本资产检查，断言运行结果；详细证据留在工作记录。"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parents[2]
script = root / 'topics/03_robot_asset/g1_asset_inspection/scripts/inspect_robot.py'
assert script.is_file(), '尚未实现 inspect_robot.py'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='7', OMNI_KIT_ACCEPT_EULA='yes',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
result = subprocess.run(
    [sys.executable, str(script), '--device', 'cuda:0', '--steps', '120', '--viz', 'none'],
    cwd=root, env=env, capture_output=True, text=True, timeout=120,
)
(root / 'work_records/03_robot_asset/none.log').write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.returncode
info = json.loads(next(line.removeprefix('[ASSET] ') for line in result.stdout.splitlines() if line.startswith('[ASSET] ')))
final = json.loads(next(line.removeprefix('[RESULT] ') for line in result.stdout.splitlines() if line.startswith('[RESULT] ')))
assert info['fixed_base'] is True
assert info['num_instances'] == 1 and info['num_joints'] == 29 and info['num_bodies'] == 30
assert len(set(info['joint_names'])) == 29
assert info['joint_position_shape'] == [1, 29]
assert info['mass_kg'] > 30 and info['physical_values_finite']
assert final['steps'] == 120 and abs(final['simulated_seconds'] - 0.6) < 1e-8
assert final['state_finite'] and final['root_drift_m'] < 1e-5
assert final['fixed_base'] is True
audit = json.loads((root / 'work_records/03_robot_asset/asset_audit.json').read_text())
assert abs(info['mass_kg'] - audit['mass_kg']) < 1e-4
by_name = {joint['name']: joint for joint in audit['joints']}
joint_rows = [line.split() for line in result.stdout.splitlines() if line[:2].isdigit() and line[2:3] == ' ']
assert len(joint_rows) == 29
for row in joint_rows:
    source = by_name[row[1]]
    assert abs(float(row[3]) - math.radians(source['limits_deg'][0])) < 1e-4
    assert abs(float(row[4]) - math.radians(source['limits_deg'][1])) < 1e-4
    # 此模型 USD 角度驱动以度计，PhysX 张量采用弧度；保持 None 增益后的运行值应一致。
    assert math.isclose(float(row[5]), source['usd_stiffness'] * 180 / math.pi, rel_tol=1e-4)
    assert math.isclose(float(row[6]), source['usd_damping'] * 180 / math.pi, abs_tol=1e-4)
    assert math.isclose(float(row[7]), source['max_force'], abs_tol=1e-4)
assert 'listening *:' not in result.stdout + result.stderr, '无显示模式意外启动 Viser'
print(json.dumps({'asset': info, 'result': final}, indent=2, ensure_ascii=False))
print('Runtime mass, limits, inherited gains and effort limits agree with source USD; no Viser server in none mode')
