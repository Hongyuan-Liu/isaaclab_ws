"""原生配置/旧审计双格式，匹配网络与任务，以及输入参数转发。"""
import copy
import importlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
import torch
from isaaclab_rl.rsl_rl import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg

records=Path('work_records/official_training_cli')
smokes=json.loads((records/'smokes.json').read_text())
for record in smokes:
 project=record['project']
 if project=='g1_standing_training':
  module=importlib.import_module('g1_policy_evaluation.checkpoint')
  cfg_type=importlib.import_module('g1_policy_evaluation.tasks.standing.config.g1.env_cfg').G1StandingEnvCfg
  agent_type=importlib.import_module('g1_policy_evaluation.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg').PPORunnerCfg
 else:
  family='velocity' if 'velocity' in project else 'height'
  module=importlib.import_module(project+'.experiment')
  cfg_type=getattr(importlib.import_module(project+'.tasks.'+family+'.config.g1.env_cfg'),'G1VelocityEnvCfg' if family=='velocity' else 'G1HeightEnvCfg')
  agent_type=importlib.import_module(project+'.tasks.'+family+'.config.g1.agents.rsl_rl_ppo_cfg').PPORunnerCfg
 cfg=cfg_type();agent=handle_deprecated_rsl_rl_cfg(agent_type(),check_rsl_rl_version())
 current=module.build_contract(cfg,agent)
 for name in ('checkpoint','resumed'):
  checkpoint=Path(record[name])
  seed=module.validate_native_checkpoint(checkpoint,current)
  assert seed==42
  if project=='g1_standing_training':
   assert module.validate_checkpoint(checkpoint,cfg,agent)==42
  else:
   module.validate_resume(checkpoint,current)
   assert module.saved_initial_seed(checkpoint)==42
 for key in ('task','agent','physics'):
  changed=copy.deepcopy(current)
  changed[key]={'changed':True} if key!='task' else {**changed[key],'episode_length_s':11.}
  try: module.validate_native_checkpoint(Path(record['checkpoint']),changed)
  except (ValueError,KeyError): pass
  else: raise AssertionError((project,key))
 print('PASS 原生配置、续训产物、拒绝任务/网络/物理变化',project,flush=True)
# 保留的完整训练权重仍按原哈希契约核对。
from g1_policy_evaluation.checkpoint import validate_checkpoint
from g1_policy_evaluation.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg
from g1_policy_evaluation.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
old=Path('topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing/2026-11-09_10-54-39_586545_standing_validation/model_299.pt')
assert validate_checkpoint(old,G1StandingEnvCfg(),handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version()))==42
for package,record_file,cfgname,family in [('g1_velocity_tracking','09_locomotion','G1VelocityEnvCfg','velocity'),('g1_height_tracking','10_task_development','G1HeightEnvCfg','height')]:
 module=importlib.import_module(package+'.experiment')
 cfg=getattr(importlib.import_module(package+'.tasks.'+family+'.config.g1.env_cfg'),cfgname)()
 agent=importlib.import_module(package+'.tasks.'+family+'.config.g1.agents.rsl_rl_ppo_cfg').PPORunnerCfg()
 agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version())
 old=Path(json.loads((Path('work_records')/record_file/'trained_result.json').read_text())['checkpoint'])
 module.validate_resume(old,module.build_contract(cfg,agent))
print('PASS 07/09/10原完整训练检查点仍兼容',flush=True)
