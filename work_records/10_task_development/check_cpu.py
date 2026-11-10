"""CPU验收：终态、等配额、命令更新边界、缺失稳定期、契约与输入。"""
import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import torch
from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from g1_height_tracking.experiment import build_contract, validate_resume
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg
from g1_height_tracking.tasks.height.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

script = 'topics/10_task_development/g1_height_tracking/scripts/evaluate.py'
run_controller = runpy.run_path(script)['run_controller']
command = torch.full((2,1), .76)
class Wrapped:
    def get_observations(self):
        return {'policy': torch.zeros(2,81)}
    def step(self, actions):
        env.counter += 1
        done = torch.tensor([True, env.counter % 3 == 0])
        env.reset_buf = done.clone()
        final = torch.zeros(2,81)
        final[:,0] = command[:,0]  # 完美跟踪推进前的目标。
        command[:] = .72 if env.counter % 2 else .76  # 返回时目标已更新。
        returned = final.clone()
        returned[done] = 0  # 重置后的状态，必须排除。
        return {'policy':returned}, torch.tensor([1.,2.]), done, {'time_outs':done, 'final_obs':{'policy':final}}
env = SimpleNamespace(num_envs=2, device='cpu', step_dt=.5, max_episode_length=4, counter=0,
    sim=SimpleNamespace(is_running=lambda:True), reset_terminated=torch.zeros(2,dtype=torch.bool),
    command_manager=SimpleNamespace(get_command=lambda name:command))
env.reset = lambda seed:None
args = SimpleNamespace(seed=1, episodes=2, play=False, steps=None)
result = run_controller(env,Wrapped(),None,'pd',args)
assert result['counts']==[2,2] and len(result['episodes'])==4 and result['steps']==6
assert abs(result['mean_return']-3.5)<1e-6
assert result['height_rmse']==0 and result['settled_height_rmse']==0
assert result['settled_episodes']==2  # 另两回合只活0.5s，稳定期必须是None。
assert all(row['settled_height_rmse'] is None for row in result['episodes'] if row['env']==0)
print('PASS 终态、推进前目标、等配额、早期失败的稳定期缺失值', flush=True)
class ManualReset(Wrapped):
    def step(self,actions):
        env.reset_buf = torch.zeros(2,dtype=torch.bool)
        return self.get_observations(),torch.zeros(2),torch.ones(2,dtype=torch.long),{}
try:
    run_controller(env,ManualReset(),None,'pd',args)
except RuntimeError as error:
    assert '手动重置' in str(error)
else:
    raise AssertionError('手动Reset不应混入正式评估')
args.play=True;args.steps=2
assert run_controller(env,ManualReset(),None,'pd',args)['steps']==2
print('PASS 正式评估拒绝手动Reset，回放允许Reset', flush=True)
smoke=json.loads([line[9:] for line in Path('work_records/10_task_development/smoke.log').read_text().splitlines() if line.startswith('[RESULT] ')][-1])
checkpoint=Path(smoke['checkpoint'])
cfg=G1HeightEnvCfg()
agent=handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version())
contract=build_contract(cfg,agent)
validate_resume(checkpoint,contract)
for key in ('model_sha256','task','agent','task_function_ast_sha256','observation_dim'):
    changed=copy.deepcopy(contract);changed[key]='changed'
    try: validate_resume(checkpoint,changed)
    except ValueError: pass
    else: raise AssertionError(key)
cfg.scene.num_envs=123;cfg.seed=7;cfg.sim.device='cpu'
assert build_contract(cfg,agent)==contract
print('PASS 契约拒绝模型/任务/网络/命令代码变化，允许副本数/seed/设备变化',flush=True)
for extra in (['--height','.71'],['--height','.81'],['--height','nan'],['--episodes','0'],['--play'],['--steps','0'],['--num-envs','0']):
    child=subprocess.run([sys.executable,script,'--checkpoint',str(checkpoint),*extra],capture_output=True,text=True,timeout=60)
    assert child.returncode==2,(extra,child.stderr[-500:])
for name in ('train.py','evaluate.py'):
    child=subprocess.run([sys.executable,'topics/10_task_development/g1_height_tracking/scripts/'+name,'--help'],capture_output=True,text=True,timeout=60)
    assert child.returncode==0 and 'KitLauncher initialization complete' not in child.stdout+child.stderr
print('PASS 7类非法输入与2个help在GPU启动前处理',flush=True)
runpy.run_path('topics/10_task_development/g1_height_tracking/tests/test_registration.py')['test_task_registrations']()
print('PASS 唯一任务注册',flush=True)
