"""帮助/非法参数、契约匹配与拒绝以及任务登记的CPU检查。"""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg, check_rsl_rl_version
from g1_policy_evaluation.checkpoint import validate_checkpoint
from g1_policy_evaluation.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg
from g1_policy_evaluation.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

checkpoint=Path('topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing/2026-11-09_10-54-39_586545_standing_validation/model_299.pt')
for script in ('evaluate.py','export.py'):
    result=subprocess.run([sys.executable,'topics/08_evaluation/g1_policy_evaluation/scripts/'+script,'--help'],capture_output=True,text=True,timeout=60)
    assert result.returncode==0 and '--checkpoint' in result.stdout
    assert 'KitLauncher initialization complete' not in result.stdout+result.stderr
for extra in (['--num-envs','0'],['--episodes','0'],['--seed','-1'],['--steps','10'],['--play'],['--viser-port','0']):
    result=subprocess.run([sys.executable,'topics/08_evaluation/g1_policy_evaluation/scripts/evaluate.py','--checkpoint',str(checkpoint),*extra],capture_output=True,text=True,timeout=60)
    assert result.returncode==2,extra
cfg=G1StandingEnvCfg()
agent=handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version())
assert validate_checkpoint(checkpoint,cfg,agent)==42
for change in ('reward','network'):
    if change=='reward': cfg.rewards.alive.weight=2
    else: agent.actor.hidden_dims=[64,64]
    try: validate_checkpoint(checkpoint,cfg,agent)
    except ValueError: pass
    else: raise AssertionError(change)
    cfg.rewards.alive.weight=1
    agent.actor.hidden_dims=[128,128]
runpy.run_path('topics/08_evaluation/g1_policy_evaluation/tests/test_registration.py')['test_task_registrations']()
print('2 help, 6 invalid options, cross-project matching contract, reward/network mismatch rejection and registration: passed.')
