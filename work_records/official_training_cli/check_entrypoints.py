"""训练入口必须转发官方接口，不能自行创建环境或PPO runner。"""
import ast
from pathlib import Path

for topic,project in [('07_ppo_training','g1_standing_training'),('09_locomotion','g1_velocity_tracking'),('10_task_development','g1_height_tracking')]:
 path=Path('topics')/topic/project/'scripts/train.py'
 source=path.read_text(); tree=ast.parse(source)
 assert any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='run_train_cli' for node in ast.walk(tree)),path
 assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('OnPolicyRunner','instantiate','launch_simulation') for node in ast.walk(tree)),path
 print('PASS 官方训练入口',path)
