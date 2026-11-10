"""CPU验收：终态速度统计、等配额、命令选项和契约边界。"""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import torch
from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from g1_velocity_tracking.experiment import build_contract, validate_resume
from g1_velocity_tracking.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg
from g1_velocity_tracking.tasks.velocity.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

script='topics/09_locomotion/g1_velocity_tracking/scripts/evaluate.py'
run_controller=runpy.run_path(script)['run_controller']
class Wrapped:
 def get_observations(self): return {'policy':torch.zeros(2,85)}
 def step(self,actions):
  env.counter+=1
  done=torch.tensor([True,env.counter%3==0])
  env.reset_buf=done.clone()
  final=torch.zeros(2,85);final[:,1]=.2;final[:,83]=1
  returned=final.clone();returned[done]=0  # reset初态，不应作为旧回合的终态速度。
  return {'policy':returned},torch.tensor([1.,2.]),done,{'time_outs':done,'final_obs':{'policy':final}}
env=SimpleNamespace(num_envs=2,device='cpu',step_dt=.02,max_episode_length=4,counter=0,
                    sim=SimpleNamespace(is_running=lambda:True),reset_terminated=torch.zeros(2,dtype=torch.bool),
                    command_manager=SimpleNamespace(get_command=lambda name:torch.tensor([[.2,0,0],[.2,0,0]])))
env.reset=lambda seed:None
result=run_controller(env,Wrapped(),None,'pd',SimpleNamespace(seed=1,episodes=2,play=False,steps=None))
assert result['counts']==[2,2] and len(result['episodes'])==4 and result['steps']==6
assert abs(result['mean_return']-3.5)<1e-6
assert result['yaw_rmse']==0 and result['lateral_rmse']==0
assert result['velocity_rmse']==0 and abs(result['mean_vx']-.2)<1e-6 and result['single_support_fraction']==1
print('Unequal completion rates, equal quotas, final_obs speed and support metrics: passed.',flush=True)
smoke=json.loads([l.removeprefix('[RESULT] ') for l in Path('work_records/09_locomotion/smoke.log').read_text().splitlines() if l.startswith('[RESULT] ')][-1])
checkpoint=Path(smoke['checkpoint'])
cfg=G1VelocityEnvCfg();agent=handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version())
validate_resume(checkpoint,build_contract(cfg,agent))
old=Path('topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing/2026-11-09_10-54-39_586545_standing_validation/model_299.pt')
try: validate_resume(old,build_contract(cfg,agent))
except ValueError: print('Old 80-dimensional standing contract rejected.',flush=True)
else: raise AssertionError('Old contract accepted')
for extra in (['--speed','-.1'],['--speed','.4'],['--episodes','0'],['--play'],['--steps','0'],['--num-envs','0']):
 r=subprocess.run([sys.executable,script,'--checkpoint',str(checkpoint),*extra],capture_output=True,text=True,timeout=60)
 assert r.returncode==2,extra
for name in ('train.py','evaluate.py'):
 r=subprocess.run([sys.executable,'topics/09_locomotion/g1_velocity_tracking/scripts/'+name,'--help'],capture_output=True,text=True,timeout=60)
 assert r.returncode==0 and 'KitLauncher initialization complete' not in r.stdout+r.stderr
print('6 invalid parameter cases and 2 help commands passed before simulation.',flush=True)

# 模拟手动Reset：done为真，但自然终止reset_buf为假，且没有final_obs。
class ManualReset(Wrapped):
 def step(self,actions):
  env.reset_buf=torch.zeros(2,dtype=torch.bool)
  return self.get_observations(),torch.zeros(2),torch.ones(2,dtype=torch.long),{}
try: run_controller(env,ManualReset(),None,'pd',SimpleNamespace(seed=1,episodes=1,play=False,steps=None))
except RuntimeError as error: assert '手动重置' in str(error)
else: raise AssertionError('Manual reset accepted into evaluation')
play=run_controller(env,ManualReset(),None,'pd',SimpleNamespace(seed=1,episodes=1,play=True,steps=2))
assert play['steps']==2 and play['episodes']==[]
print('Manual Reset rejected for evaluation and safe during play: passed.',flush=True)

import tempfile
from g1_velocity_tracking.experiment import saved_initial_seed
with tempfile.TemporaryDirectory() as folder:
 checkpoint=Path(folder)/'model.pt'
 (checkpoint.parent/'config.json').write_text(json.dumps({'agent':{'seed':7}}))
 (checkpoint.parent/'run.json').write_text(json.dumps({'initial_policy_seed':42}))
 assert saved_initial_seed(checkpoint)==42
print('Original initialization seed preserved despite resumed run seed=7: passed.',flush=True)
runpy.run_path('topics/09_locomotion/g1_velocity_tracking/tests/test_registration.py')['test_task_registrations']()
print('Unique project task registration: passed.',flush=True)
