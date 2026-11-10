"""只读提取宇树纯张量奖励函数，与新接口实现对同一批输入比较。"""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from isaaclab.managers import SceneEntityCfg

from g1_locomotion.tasks.velocity.mdp.rewards import gait_contact, swing_clearance

source = Path('/home/liuhongyuan/workspace/unitree_rl/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py')
functions = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in ('feet_gait', 'foot_clearance_reward')]
namespace = {'torch': torch, 'SceneEntityCfg': SceneEntityCfg}
exec(compile('from __future__ import annotations\n' + '\n'.join(ast.unparse(node) for node in functions), str(source), 'exec'), namespace)
torch.manual_seed(2026)
n = 1000
positions = torch.randn(n, 2, 3) * .2
velocities = torch.randn(n, 2, 3)
contacts = (torch.rand(n, 2) > .5).float()
commands = torch.randn(n, 3) * .1
lengths = torch.randint(0, 1000, (n,))
old_robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=positions, body_lin_vel_w=velocities))
new_robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=SimpleNamespace(torch=positions), body_lin_vel_w=SimpleNamespace(torch=velocities)))
old_sensor = SimpleNamespace(data=SimpleNamespace(current_contact_time=contacts))
new_sensor = SimpleNamespace(data=SimpleNamespace(current_contact_time=SimpleNamespace(torch=contacts)))
old_scene = type('Scene', (dict,), {'sensors': {'contact_forces': old_sensor}})({'robot': old_robot})
new_scene = type('Scene', (dict,), {'sensors': {'contact_forces': new_sensor}})({'robot': new_robot})
common = dict(num_envs=n, device='cpu', episode_length_buf=lengths, step_dt=.02,
              command_manager=SimpleNamespace(get_command=lambda name: commands))
old_env = SimpleNamespace(scene=old_scene, **common)
new_env = SimpleNamespace(scene=new_scene, **common)
asset = SceneEntityCfg('robot', body_ids=[0, 1])
sensor = SceneEntityCfg('contact_forces', body_ids=[0, 1])
old_clearance = namespace['foot_clearance_reward'](old_env, asset, .1, .05, 2.)
new_clearance = swing_clearance(new_env, asset, .1, .05, 2.)
old_gait = namespace['feet_gait'](old_env, .8, [0., .5], sensor, .55, 'base_velocity')
new_gait = gait_contact(new_env, sensor, 'base_velocity', .8, (0., .5), .55)
result = {'samples':n, 'clearance_max_abs_error':(old_clearance-new_clearance).abs().max().item(),
          'gait_max_abs_error':(old_gait-new_gait).abs().max().item()}
assert result['clearance_max_abs_error'] == 0. and result['gait_max_abs_error'] == 0., result
print(json.dumps(result))
Path('work_records/g1_locomotion/alignment_differential.json').write_text(json.dumps(result, indent=2))
