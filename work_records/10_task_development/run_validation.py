"""正式训练完成后，顺序检查不同命令、续训seed谱系和Viser。"""
import json
import os
from pathlib import Path
import subprocess
import sys

records=Path('work_records/10_task_development')
lines=(records/'train_500.log').read_text().splitlines()
trained=json.loads([line.removeprefix('[RESULT] ') for line in lines if line.startswith('[RESULT] ')][-1])
assert trained['completed_iterations']==500 and trained['actor_changed']
(records/'trained_result.json').write_text(json.dumps(trained,indent=2))
reports=[]
for height in (0.72,0.76,0.80):
 log=records/f'eval_{height}.log'
 with log.open('w') as out:
  result=subprocess.run([sys.executable,'topics/10_task_development/g1_height_tracking/scripts/evaluate.py',
    '--checkpoint',trained['checkpoint'],'--device','cuda:0','--num-envs','16','--episodes','2',
    '--mode','compare','--height',str(height),'--viz','none'],stdout=out,stderr=subprocess.STDOUT,timeout=300)
 assert result.returncode==0,(height,result.returncode)
 report_path=Path([line.removeprefix('[REPORT] ') for line in log.read_text().splitlines() if line.startswith('[REPORT] ')][-1])
 report=json.loads(report_path.read_text())
 for item in report['results']:
  assert item['counts']==[2]*16 and len(item['episodes'])==32
  print(height,{key:value for key,value in item.items() if key not in ('episodes','counts')},flush=True)
 reports.append({'path':str(report_path),'report':report})
(records/'evaluation_results.json').write_text(json.dumps(reports,indent=2))
# 验证允许新采样seed续训时，原始策略初始化seed仍可追踪。
smoke=json.loads([line.removeprefix('[RESULT] ') for line in (records/'smoke.log').read_text().splitlines() if line.startswith('[RESULT] ')][-1])
with (records/'resume.log').open('w') as out:
 result=subprocess.run([sys.executable,'topics/10_task_development/g1_height_tracking/scripts/train.py',
  '--resume',smoke['checkpoint'],'--seed','7','--device','cuda:0','--num-envs','16',
  '--iterations','2','--run-name','resume_seed7','--viz','none'],stdout=out,stderr=subprocess.STDOUT,timeout=120)
assert result.returncode==0
result=json.loads([line.removeprefix('[RESULT] ') for line in (records/'resume.log').read_text().splitlines() if line.startswith('[RESULT] ')][-1])
metadata=json.loads((Path(result['log_dir'])/'run.json').read_text())
assert result['start_iteration']==3 and result['last_iteration']==4 and result['optimizer_restored']
assert metadata['seed']==7 and metadata['initial_policy_seed']==42
print('Resume iterations3..4, optimizer restored, sampling seed7 and original policy seed42: passed.',flush=True)
with (records/'viser_checks.log').open('w') as out:
 result=subprocess.run([sys.executable,'work_records/10_task_development/check_viser.py'],stdout=out,stderr=subprocess.STDOUT,timeout=150)
assert result.returncode==0
print('Viser geometry, pose and SIGINT cleanup passed.',flush=True)
