"""按教程入口检查真实环境交互；零/随机动作是机制检查，不是策略评估。"""

import json
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parents[2]
mode = sys.argv[1]
assert mode in ('zero', 'random')
environment = dict(os.environ, CUDA_VISIBLE_DEVICES='7', OMNI_KIT_ACCEPT_EULA='yes',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
result = subprocess.run([
    sys.executable, 'topics/06_rl_environment/g1_standing_env/scripts/check_env.py',
    '--device', 'cuda:0', '--num-envs', '4', '--steps', '300', '--mode', mode, '--viz', 'none',
], cwd=root, env=environment, capture_output=True, text=True, timeout=150)
(root / f'work_records/06_rl_environment/none_{mode}.log').write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.returncode


def records(label):
    prefix = f'[{label}] '
    return [json.loads(line[len(prefix):]) for line in result.stdout.splitlines() if line.startswith(prefix)]


contract = records('CONTRACT')[0]
assert contract['environment_class'] == 'ManagerBasedRLEnv'
assert contract['fixed_base'] is False
assert contract['observation_shape'] == [4, 80] and contract['action_dim'] == 12
assert len(set(contract['action_joint_names'])) == 12
assert contract['physics_dt'] == 0.005 and contract['environment_dt'] == 0.02
assert len(contract['reward_terms']) == 7 and len(contract['termination_terms']) == 3
assert contract['event_terms'] == {'reset': ['reset_robot'], 'interval': ['push']}
assert len(records('SAMPLE')) >= 6
final = records('RESULT')[0]
assert final['mode'] == mode and final['environment_steps'] == 300
assert final['physics_steps'] == 1200 and final['simulated_seconds'] == 6.0
assert final['observation_finite']
assert len(final['terminated_per_env']) == len(final['truncated_per_env']) == 4
assert not any(final['truncated_per_env']), '6s运行不应达到单回合10s超时'
assert 'listening *:' not in result.stdout + result.stderr
assert 'SimulationContext cleared' in result.stdout
print(json.dumps({'contract': contract, 'samples': records('SAMPLE'), 'result': final},
                 indent=2, ensure_ascii=False))
