"""真实Manager-based环境的定向机制验收；干预仅用于诊断，不是策略评估。"""

import json
from pathlib import Path

import torch

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate


root = Path(__file__).resolve().parents[2]
cfg_file = root / 'topics/06_rl_environment/g1_standing_env/src/g1_standing_env/tasks/standing/config/g1/env_cfg.py'
assert cfg_file.is_file(), '尚未实现G1StandingEnvCfg'

# 测试自身在运行时启动前仅载入配置；不提前导入实际环境类。
from g1_standing_env.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg, LEG_JOINT_NAMES


cfg = G1StandingEnvCfg()
cfg.scene.num_envs = 4
cfg.seed = 42
env = None
with launch_simulation(cfg, {'device': 'cuda:0', 'visualizer': []}):
    try:
        env = instantiate(cfg)
        obs, _ = env.reset(seed=42)
        robot = env.scene['robot']
        assert not robot.is_fixed_base and obs['policy'].shape == (4, 80)
        assert env.action_manager.total_action_dim == 12
        leg_ids, names = robot.find_joints(LEG_JOINT_NAMES, preserve_order=True)
        assert names == LEG_JOINT_NAMES
        other_ids = [index for index in range(robot.num_joints) if index not in leg_ids]
        zeros = torch.zeros((4, 12), device=env.device)
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(zeros)
        assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
        terms = dict(env.reward_manager.get_active_iterable_terms(0))
        reconstructed = sum(value[0] for value in terms.values()) * env.step_dt
        assert abs(reconstructed - reward[0].item()) < 1e-5
        action_term = env.action_manager.get_term('leg_position')
        action_term.process_actions(torch.full_like(zeros, 100.0))
        high = action_term.processed_actions.clone()
        assert (high.abs() < 2.0).all(), high
        assert torch.allclose(robot.actuators.target_command.position.torch[:, other_ids],
                              robot.data.default_joint_pos.torch[:, other_ids])

        # 同一个env.step中让env0因高度失败、env1因时间结束，另外两行正常继续。
        pose = robot.data.root_link_pose_w.torch[0:1].clone()
        pose[:, 2] = 0.3
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=[0])
        env.episode_length_buf[1] = env.max_episode_length - 1
        untouched_before = env.episode_length_buf[2:].clone()
        obs, reward, terminated, truncated, info = env.step(zeros)
        assert terminated[0] and not truncated[0]
        assert truncated[1] and not terminated[1]
        assert not (terminated[2:] | truncated[2:]).any()
        assert (env.episode_length_buf[:2] == 0).all()
        assert torch.equal(env.episode_length_buf[2:], untouched_before + 1)
        assert info['final_obs']['policy'][0, 0] < 0.5
        assert torch.allclose(obs['policy'][:2, 0], torch.full((2,), 0.8, device=env.device), atol=1e-4)
        assert torch.allclose(robot.data.joint_pos.torch[:2], robot.data.default_joint_pos.torch[:2], atol=1e-5)
        assert torch.allclose(robot.actuators.target_command.position.torch[:2], robot.data.default_joint_pos.torch[:2])

        # 通过EventManager推进interval计时，在同一物理时刻比较速度增量。
        velocity_before = robot.data.root_com_vel_w.torch.clone()
        env.event_manager.apply(mode='interval', dt=5.0)
        velocity_after = robot.data.root_com_vel_w.torch.clone()
        delta = velocity_after - velocity_before
        assert delta[:, :2].abs().max() <= 0.25001 and delta[:, :2].abs().max() > 1e-6
        assert delta[:, 2:].abs().max() < 1e-5
        print('[MECHANISMS] ' + json.dumps({
            'observation_shape': list(obs['policy'].shape), 'action_dim': 12, 'floating_base': not robot.is_fixed_base,
            'reward_rate_terms_env0': terms, 'reconstructed_reward': reconstructed,
            'terminated': terminated.tolist(), 'truncated': truncated.tolist(),
            'episode_counters': env.episode_length_buf.tolist(), 'returned_height_m': obs['policy'][:, 0].tolist(),
            'processed_large_action_rad': high[0].tolist(), 'push_velocity_delta': delta.tolist(),
        }), flush=True)
    finally:
        if env is not None:
            env.close()
        else:
            SimulationContext.clear_instance()
