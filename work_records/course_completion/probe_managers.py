"""用真实Manager-based环境核对课程中关键数据关系；不更新策略。"""

import argparse
import json
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import instantiate
from isaaclab_tasks.utils import parse_env_cfg

import g1_curriculum.tasks  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args = parser.parse_args()
    cfg = parse_env_cfg("G1Curriculum-Velocity-G1", device=args.device, num_envs=4)
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.scene.terrain.terrain_generator.num_cols = 1
    cfg.scene.terrain.max_init_terrain_level = 0
    results = {}
    with launch_simulation(cfg, args):
        env = instantiate(cfg)
        try:
            assert not env.sim.has_active_visualizers()
            results["viz_none_has_no_active_visualizers"] = True
            obs, _ = env.reset()
            assert list(obs["policy"].shape) == [4, 480]
            assert list(obs["critic"].shape) == [4, 495]
            results["observation_shapes"] = {k: list(v.shape) for k, v in obs.items()}
            robot = env.scene["robot"]
            action = torch.full_like(env.action_manager.action, 0.4)
            env.action_manager.process_action(action)
            term = env.action_manager.get_term("joint_position")
            torch.testing.assert_close(term.processed_actions, robot.data.default_joint_pos.torch + 0.1)
            results["action_raw_0_4_to_offset_rad"] = 0.1
            obs, reward, terminated, truncated, _ = env.step(action)
            rates = env.reward_manager._step_reward
            torch.testing.assert_close(reward, rates.sum(dim=1) * env.step_dt)
            assert torch.isfinite(reward).all()
            results["reward_terms"] = len(env.reward_manager.active_terms)
            results["weighted_rate_times_dt"] = True
            results["step_dt_s"] = env.step_dt

            # 固定采样区间，用读回值确认世界坐标速度增量及副本选择。
            before = robot.data.root_vel_w.torch.clone()
            ids = torch.tensor([0], device=env.device)
            cfg.events.push.func(
                env, env_ids=ids, velocity_range={"x": (0.2, 0.2), "y": (-0.1, -0.1)},
                asset_cfg=SceneEntityCfg("robot"),
            )
            expected = before.clone()
            expected[0, 0] += 0.2
            expected[0, 1] -= 0.1
            torch.testing.assert_close(robot.data.root_vel_w.torch, expected)
            results["push_world_delta_m_s"] = [0.2, -0.1]
            results["push_only_env_0"] = True
            before_interval = robot.data.root_vel_w.torch.clone()
            env.event_manager.apply(mode="interval", dt=5.0)
            interval_delta = robot.data.root_vel_w.torch - before_interval
            assert (interval_delta[:, :2].abs() <= 0.500001).all()
            assert (interval_delta[:, :2].norm(dim=1) > 1.0e-8).all()
            torch.testing.assert_close(interval_delta[:, 2:], torch.zeros_like(interval_delta[:, 2:]))
            results["interval_manager_5s_delta_world_m_s"] = interval_delta[:, :2].cpu().tolist()
            cfg.events.joint_state.func(env, env_ids=ids, **cfg.events.joint_state.params)
            torch.testing.assert_close(robot.data.joint_vel.torch[0], torch.zeros_like(robot.data.joint_vel.torch[0]))
            results["zero_default_velocity_times_random_multiplier"] = True

            env.episode_length_buf[:] = 0
            env.episode_length_buf[0] = env.max_episode_length
            timeout = cfg.terminations.timeout.func(env)
            assert timeout.tolist() == [True, False, False, False]
            results["timeout_only_env_0"] = True

            # 控制累计奖励及触发步，检查严格阈值和边界；不是训练成绩。
            command = env.command_manager.get_term("base_velocity")
            course = cfg.curriculum.velocity
            weight = env.reward_manager.get_term_cfg("track_linear").weight
            base = tuple(command.cfg.ranges.lin_vel_x)
            env.common_step_counter = env.max_episode_length
            score = weight * course.params["threshold"]
            env.reward_manager._episode_sums["track_linear"][:] = score * env.max_episode_length_s
            course.func(env, torch.arange(4, device=env.device), **course.params)
            assert tuple(command.cfg.ranges.lin_vel_x) == base
            env.reward_manager._episode_sums["track_linear"][:] = (score + 0.1) * env.max_episode_length_s
            for _ in range(30):
                course.func(env, torch.arange(4, device=env.device), **course.params)
            torch.testing.assert_close(torch.tensor(command.cfg.ranges.lin_vel_x), torch.tensor(command.cfg.limit_ranges.lin_vel_x))
            torch.testing.assert_close(torch.tensor(command.cfg.ranges.lin_vel_y), torch.tensor(command.cfg.limit_ranges.lin_vel_y))
            results["curriculum_equal_threshold_no_expansion"] = True
            results["curriculum_above_threshold_clamps_to_limits"] = True
            results["curriculum_x_limits_m_s"] = list(command.cfg.ranges.lin_vel_x)
            results["curriculum_y_limits_m_s"] = list(command.cfg.ranges.lin_vel_y)
            output = Path(__file__).with_name("manager_probes.json")
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
