"""CPU验收：帮助/非法参数、任务发现、契约允许项及拒绝项。"""

import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from g1_standing_training.experiment import build_contract, validate_resume
from g1_standing_training.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from g1_standing_training.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg


script = 'topics/07_ppo_training/g1_standing_training/scripts/train.py'
help_result = subprocess.run([sys.executable, script, '--help'], capture_output=True, text=True, timeout=60)
assert help_result.returncode == 0
for option in ('--num-envs', '--iterations', '--resume', '--run-name', '--seed', '--device', '--viz', '--viser-port'):
    assert option in help_result.stdout
assert 'KitLauncher initialization complete' not in help_result.stdout + help_result.stderr
invalid = (
    ['--iterations', '0'], ['--num-envs', '0'], ['--seed', '-1'], ['--seed', '4294967296'],
    ['--viser-port', '0'], ['--viser-port', '65536'], ['--resume', '/nonexistent/model.pt'],
    ['--run-name', '../outside'],
)
for arguments in invalid:
    result = subprocess.run([sys.executable, script, *arguments], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, (arguments, result.stderr)
    assert 'KitLauncher initialization complete' not in result.stdout + result.stderr
print('Help and 8 invalid-argument cases passed before Kit startup.')
agent = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
env = G1StandingEnvCfg()
contract = build_contract(env, agent)
with tempfile.TemporaryDirectory() as directory:
    checkpoint = Path(directory) / 'model_2.pt'
    checkpoint.touch()
    try:
        validate_resume(checkpoint, contract)
    except ValueError as error:
        assert 'contract.json' in str(error)
    else:
        raise AssertionError('Missing resume metadata accepted')
    (checkpoint.parent / 'contract.json').write_text(json.dumps(contract))
    validate_resume(checkpoint, contract)
    env.seed = 7
    env.scene.num_envs = 2
    agent.max_iterations = 2
    agent.device = 'cpu'
    validate_resume(checkpoint, build_contract(env, agent))
    for section, changed in (
        ('reward', lambda: setattr(env.rewards.alive, 'weight', 2.0)),
        ('network', lambda: setattr(agent.actor, 'hidden_dims', [64, 64])),
    ):
        changed()
        try:
            validate_resume(checkpoint, build_contract(env, agent))
        except ValueError as error:
            assert '不匹配' in str(error)
            print(f'{section} mismatch correctly rejected.')
        else:
            raise AssertionError(f'{section} mismatch accepted')
        env.rewards.alive.weight = 1.0
        agent.actor.hidden_dims = [128, 128]
print('Matching contract and allowed device/seed/num-envs/iteration overrides passed; missing contract rejected.')
runpy.run_path('topics/07_ppo_training/g1_standing_training/tests/test_registration.py')['test_task_registrations']()
result = subprocess.run(['isaaclab', 'list_envs', '--keyword', 'G1StandingTraining'],
                        capture_output=True, text=True, timeout=60)
assert result.returncode == 0 and 'G1StandingTraining-Stand-G1' in result.stdout and 'rsl_rl' in result.stdout
print(result.stdout)
print('Project registration test function and official discovery passed.')
