"""新官方训练产物经08/09/10加载并实际推进；08导出沿用现有运行库。"""
import json
import os
from pathlib import Path
import subprocess
import sys

records=Path('work_records/official_training_cli')
environment=dict(os.environ,CUDA_VISIBLE_DEVICES='7',OMNI_KIT_ACCEPT_EULA='yes',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
for record in json.loads((records/'smokes.json').read_text()):
 if record['project']=='g1_standing_training':
  project='g1_policy_evaluation';topic='08_evaluation'
 else:
  project=record['project'];topic=record['topic']
 script=f'topics/{topic}/{project}/scripts/evaluate.py'
 for mode in ('trained','initial','pd'):
  log=records/f'{project}_{mode}.log'
  with log.open('w') as out:
   result=subprocess.run([sys.executable,script,'--checkpoint',record['checkpoint'],'--mode',mode,'--num-envs','4','--play','--steps','12','--device','cuda:0','--viz','none'],env=environment,stdout=out,stderr=subprocess.STDOUT,timeout=150)
  assert result.returncode==0,(project,mode,log.read_text()[-2000:])
  print('PASS 原生检查点实际回放',project,mode,flush=True)
 if project=='g1_policy_evaluation':
  with (records/'export.log').open('w') as out:
   result=subprocess.run([sys.executable,f'topics/{topic}/{project}/scripts/export.py','--checkpoint',record['checkpoint']],env=environment,stdout=out,stderr=subprocess.STDOUT,timeout=180)
  assert result.returncode==0,(records/'export.log').read_text()[-3000:]
  print('PASS 原生07检查点经08导出JIT/ONNX和数值对照',flush=True)
