"""不启动仿真：入口原样转发官方参数，转换本地路径并保持退出码。"""
import importlib
import os
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch

root=Path.cwd()
for topic,project in [('07_ppo_training','g1_standing_training'),('09_locomotion','g1_velocity_tracking'),('10_task_development','g1_height_tracking')]:
 script=root/'topics'/topic/project/'scripts/train.py'
 with tempfile.TemporaryDirectory(dir=root/'work_records/official_training_cli') as folder:
  model=Path(folder)/'model.pt';model.touch()
  relative=str(model.relative_to(root))
  for option,expected in [(['--checkpoint',relative],['--checkpoint',str(model)]),(['--checkpoint='+relative],['--checkpoint='+str(model)]),(['--checkpoint','latest'],['--checkpoint','latest']),(['--checkpoint','./latest'],['--checkpoint',str(root/'latest')]),(['--checkpoint',''],['--checkpoint','']),(['--checkpoint','missing/model.pt'],['--checkpoint',str(root/'missing/model.pt')]),(['--checkpoint','https://example.com/model.pt'],['--checkpoint','https://example.com/model.pt']),(['--checkpoint',str(Path(folder).relative_to(root))],['--checkpoint',folder])]:
   arguments=['--rl_library','rsl_rl','--task','SomeTask',*option,'--viz','none']
   called=[]
   def official(args):
    called.append((list(args),Path.cwd()))
    return 7
   try:
    with patch('isaaclab_rl.entrypoints.run_train_cli',side_effect=official),patch.object(sys,'argv',[str(script),*arguments]):
     try:runpy.run_path(str(script),run_name='__main__')
     except SystemExit as error: assert error.code==7
     else:raise AssertionError('退出码丢失')
   finally:os.chdir(root)
   assert called==[(['--rl_library','rsl_rl','--task','SomeTask',*expected,'--viz','none'],script.parents[1])],called
 print('PASS 文件/目录/等号形式/选择器、参数、工作目录和退出码',project)
