"""交付检查：源码/文档、官方参数帮助、资产、依赖与原框架。"""
import ast
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

root=Path(__file__).resolve().parents[2]
records=root/'work_records/official_training_cli'
count=0
for topic,project in [('07_ppo_training','g1_standing_training'),('08_evaluation','g1_policy_evaluation'),('09_locomotion','g1_velocity_tracking'),('10_task_development','g1_height_tracking')]:
 folder=root/'topics'/topic/project
 for source in folder.rglob('*.py'):
  if 'logs' not in source.relative_to(folder).parts:
   ast.parse(source.read_text(),filename=str(source));count+=1
 model=folder/'src'/project/'assets/data/g1_29dof'
 manifest=json.loads((model/'manifest.json').read_text())
 for relative,entry in manifest['files'].items():
  assert hashlib.sha256((model/relative).read_bytes()).hexdigest()==entry['sha256']
 if topic!='08_evaluation':
  result=subprocess.run([sys.executable,str(folder/'scripts/train.py'),'--rl_library','rsl_rl','--help'],cwd=root,capture_output=True,text=True,timeout=60)
  assert result.returncode==0,(topic,result.stderr[-1000:])
  assert '--max_iterations' in result.stdout and '--num_envs' in result.stdout and 'KitLauncher initialization complete' not in result.stdout+result.stderr
print('PASS Python语法',count,'文件；16个USD哈希；3入口官方help且未启动Kit')
links=0
documents=[root/'topics/README.md',root/'topics/专题编写规范.md']
for topic in ('07_ppo_training','08_evaluation','09_locomotion','10_task_development'):
 documents.extend((root/'topics'/topic/'docs').glob('*.md'))
for document in documents:
 content=document.read_text()
 for command in re.findall(r'```bash\n(.*?)```',content,re.S):
  subprocess.run(['bash','-n'],input=command,text=True,check=True)
 for target in re.findall(r'\]\(([^)]+)\)',content):
  if target.startswith(('https://','http://','#','mailto:')): continue
  assert (document.parent/unquote(target.split('#',1)[0])).exists(),(document,target)
  links+=1
print('PASS Bash语法、文档链接',links)
current={distribution.metadata['Name']:distribution.version for distribution in metadata.distributions()}
before=json.loads((root/'work_records/10_task_development/packages_after.json').read_text())
assert before==current,({key:current.get(key) for key in current.keys()^before.keys()})
assert (root/'.runtime').is_dir() and not (root/'setup').exists()
assert subprocess.check_output(['git','-C',str(root/'IsaacLab'),'describe','--tags','--exact-match','HEAD'],text=True).strip()=='v3.0.0'
assert not subprocess.check_output(['git','-C',str(root/'IsaacLab'),'status','--porcelain'],text=True)
print('PASS 全部',len(current),'个包版本不变、框架干净v3.0.0、.runtime保留/setup未重建')
