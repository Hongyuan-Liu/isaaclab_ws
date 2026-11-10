"""高度奖励是否真正依赖命令，以及新任务注册的最小检查。"""
from pathlib import Path
import importlib
import math
import types
import torch

root = Path(__file__).resolve().parents[2]
entry = root / 'topics/10_task_development/g1_height_tracking/scripts/train.py'
assert entry.is_file(), '专题10尚无训练入口'
module = importlib.import_module('g1_height_tracking.tasks.height.mdp.height')
command = torch.tensor([[.72], [.80]])
robot = types.SimpleNamespace(data=types.SimpleNamespace(
    root_link_pos_w=types.SimpleNamespace(torch=torch.tensor([[0., 0., .72], [0., 0., .76]]))))
env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_command=lambda name: command),
                            scene={'robot': robot})
result = module.track_height_exp(env, command_name='base_height', std=.04)
assert torch.allclose(result, torch.tensor([1., math.exp(-1.)]), atol=1e-5)
command[:] = .76
result2 = module.track_height_exp(env, command_name='base_height', std=.04)
assert result2[1] > result[1], '同一姿态必须随目标改变奖励'
import gymnasium as gym
import g1_height_tracking.tasks
assert gym.spec('G1HeightTracking-Flat-G1').entry_point == 'isaaclab.envs:ManagerBasedRLEnv'
print('PASS 高度命令实际影响奖励；唯一任务注册')
