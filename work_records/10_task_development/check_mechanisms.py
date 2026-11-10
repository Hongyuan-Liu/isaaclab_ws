"""真实仿真：高度命令、采样隔离、奖励公式及允许的屈膝范围。"""
import json
import torch
from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg
from g1_height_tracking.tasks.height.mdp import track_height_exp

cfg = G1HeightEnvCfg()
cfg.scene.num_envs = 4
env = None
with launch_simulation(cfg, {'device': 'cuda:0', 'visualizer': []}):
    try:
        env = instantiate(cfg)
        obs, _ = env.reset(seed=42)
        assert obs['policy'].shape == (4, 81)
        assert env.action_manager.total_action_dim == 12 and not env.scene['robot'].is_fixed_base
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(torch.zeros((4, 12), device=env.device))
        robot = env.scene['robot']
        command = env.command_manager.get_command('base_height')
        assert torch.equal(obs['policy'][:, 80:81], command)
        assert ((command >= .72) & (command <= .80)).all()
        actual = track_height_exp(env, command_name='base_height', std=.04)
        expected = torch.exp(-(robot.data.root_link_pos_w.torch[:, 2]-command[:, 0]).square()/.04**2)
        assert torch.allclose(actual, expected)
        old_command = command.clone()
        before_pose = robot.data.root_link_pos_w.torch.clone()
        before_joint = robot.data.joint_pos.torch.clone()
        env.command_manager.compute(dt=6.)
        assert not torch.equal(old_command, command)
        assert torch.equal(before_pose, robot.data.root_link_pos_w.torch)
        assert torch.equal(before_joint, robot.data.joint_pos.torch)
        # 局部重置只重采样选中副本；固定上下界在评估中产生常量目标。
        term = env.command_manager.get_term('base_height')
        old_command = command.clone()
        term.cfg.height_range = (.76, .76)
        term.reset(torch.tensor([1], device=env.device))
        assert command[1, 0] == .76
        assert torch.equal(command[[0, 2, 3]], old_command[[0, 2, 3]])
        assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
        print('[MECHANISMS] ' + json.dumps({'obs': [4,81], 'actions':12,
            'root_height': before_pose[:,2].tolist(), 'sampled_commands':old_command.tolist(),
            'reward':actual.tolist(), 'command_changes_physics':False}), flush=True)
    finally:
        if env is not None:
            env.close()
        else:
            SimulationContext.clear_instance()
