"""三专题原生训练与续训；保存官方模型和配置，验证优化器步数确实接续。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

root=Path(__file__).resolve().parents[2]
records=root/'work_records/official_training_cli'
environment=dict(os.environ,CUDA_VISIBLE_DEVICES='7',OMNI_KIT_ACCEPT_EULA='yes',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
results=[]
for topic,project,task,experiment in [
 ('07_ppo_training','g1_standing_training','G1StandingTraining-Stand-G1','g1_standing'),
 ('09_locomotion','g1_velocity_tracking','G1VelocityTracking-Flat-G1','g1_velocity'),
 ('10_task_development','g1_height_tracking','G1HeightTracking-Flat-G1','g1_height')]:
 script=root/'topics'/topic/project/'scripts/train.py'
 log=records/f'{project}_train.log'
 with log.open('w') as out:
  result=subprocess.run([sys.executable,str(script),'--rl_library','rsl_rl','--task',task,'--num_envs','8','--max_iterations','2','--run_name','official_smoke','--device','cuda:0','--viz','none'],cwd=root,env=environment,stdout=out,stderr=subprocess.STDOUT,timeout=150)
 assert result.returncode==0,(project,log.read_text()[-2500:])
 folder=sorted((root/'topics'/topic/project/'logs/rsl_rl'/experiment).glob('*_official_smoke'))[-1]
 checkpoint=folder/'model_1.pt'
 assert checkpoint.is_file() and (folder/'params/env.yaml').is_file() and (folder/'params/agent.yaml').is_file()
 state=torch.load(checkpoint,map_location='cpu',weights_only=False)
 assert all(torch.isfinite(value).all() for key in ('actor_state_dict','critic_state_dict') for value in state[key].values())
 print('PASS 官方训练',project,'iter',state['iter'],flush=True)
 # checkpoint路径故意按工作区根目录给出，验证入口切换日志目录不破坏相对路径。
 log=records/f'{project}_resume.log'
 with log.open('w') as out:
  result=subprocess.run([sys.executable,str(script),'--rl_library','rsl_rl','--task',task,'--num_envs','4','--max_iterations','2','--run_name','official_resume','--checkpoint',str(checkpoint.relative_to(root)),'--device','cuda:0','--viz','none'],cwd=root,env=environment,stdout=out,stderr=subprocess.STDOUT,timeout=150)
 assert result.returncode==0,(project,log.read_text()[-2500:])
 resumed_folder=sorted((folder.parent).glob('*_official_resume'))[-1]
 resumed=resumed_folder/'model_2.pt'
 new_state=torch.load(resumed,map_location='cpu',weights_only=False)
 # 官方入口不手动+1，读取iter=1后执行1、2两轮，保存model_2。
 assert state['iter']==1 and new_state['iter']==2
 old_steps=[float(value['step']) for value in state['optimizer_state_dict']['state'].values() if 'step' in value]
 new_steps=[float(value['step']) for value in new_state['optimizer_state_dict']['state'].values() if 'step' in value]
 assert old_steps and min(new_steps)>max(old_steps),(old_steps,new_steps)
 print('PASS 官方续训',project,'iter1→2, optimizer step',old_steps[0],'→',new_steps[0],flush=True)
 results.append({'project':project,'topic':topic,'checkpoint':str(checkpoint),'resumed':str(resumed)})
 (records/'smokes.json').write_text(json.dumps(results,indent=2))
