"""有限步读回本章管理器；launch之后由cfg.class_type构造真实环境。"""

import argparse
import json
import math

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate
from isaaclab_tasks.utils import parse_env_cfg

import g1_randomization.tasks  # noqa: F401  导入本工程的任务注册。


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--action_amplitude", type=float, default=0.1, help="全部关节同一正弦raw动作的幅值，无单位")
parser.add_argument("--no_corruption", action="store_true", help="构造管理器前关闭policy观测噪声")
parser.add_argument("--reset_at", type=int, default=-1, help="在指定环境步之前执行一次全量reset；-1表示不额外重置")
add_launcher_args(parser)
args, overrides = parser.parse_known_args()


def main():
    if args.steps < 1 or args.num_envs < 1 or not math.isfinite(args.action_amplitude):
        parser.error("steps和num_envs必须为正数，action_amplitude必须有限")
    cfg = parse_env_cfg("G1Randomization-Velocity-G1", device=args.device, num_envs=args.num_envs, overrides=overrides)
    if args.no_corruption:
        cfg.observations.policy.enable_corruption = False
    with launch_simulation(cfg, args):
        env = instantiate(cfg)
        try:
            env.reset()
            robot = env.scene["robot"]
            term = env.action_manager.get_term("joint_position")
            print(json.dumps({
                "task": "G1Randomization-Velocity-G1", "num_envs": env.num_envs,
                "step_dt_s": env.step_dt, "seed": cfg.seed,
                "joint_names": robot.joint_names,
                "body_names": robot.body_names,
                "default_joint_pos_rad_0": robot.data.default_joint_pos.torch[0].tolist(),
                "observation_terms": env.observation_manager.active_terms,
                "reward_terms": env.reward_manager.active_terms,
                "termination_terms": env.termination_manager.active_terms,
                "event_terms": env.event_manager.active_terms,
                "curriculum_terms": env.curriculum_manager.active_terms,
            }, ensure_ascii=False))
            with torch.inference_mode():
                for step in range(args.steps):
                    if not env.sim.is_running():
                        raise RuntimeError(f"仿真提前关闭：仅执行{step}/{args.steps}步")
                    if step == args.reset_at:
                        env.reset()
                        print(json.dumps({"explicit_reset_before_step": step}))
                    # 这是接口检查输入，并非训练策略；0动作的目标是默认关节角。
                    actions = torch.full_like(env.action_manager.action, args.action_amplitude)
                    actions *= torch.sin(torch.tensor(step * env.step_dt * 2.0 * torch.pi, device=env.device))
                    obs, reward, terminated, truncated, info = env.step(actions)
                    # 在launch上下文内失败，确保官方运行时保留非零退出码。
                    tensors = [reward, *obs.values(), robot.data.joint_pos.torch, robot.data.root_vel_w.torch]
                    if not all(torch.isfinite(value).all().item() for value in tensors):
                        raise RuntimeError(f"第{step}步出现非有限观测、奖励或状态")
                    if step in (0, args.steps - 1) or step % 50 == 0:
                        row = {
                            "step": step, "sim_time_s": (step + 1) * env.step_dt,
                            "command_0": env.command_manager.get_command("base_velocity")[0].tolist(),
                            "raw_action_0": term.raw_actions[0].tolist(),
                            "processed_target_rad_0": term.processed_actions[0].tolist(),
                            "actual_joint_pos_rad_0": robot.data.joint_pos.torch[0].tolist(),
                            "root_velocity_world_0": robot.data.root_vel_w.torch[0].tolist(),
                            "observation_shapes": {name: list(value.shape) for name, value in obs.items()},
                            "policy_first_20": obs["policy"][0, :20].tolist(),
                            "critic_first_20": obs["critic"][0, :20].tolist(),
                            "reward_0": reward[0].item(),
                            "reward_rates_0": dict(env.reward_manager.get_active_iterable_terms(0)),
                            "terminated_count": terminated.sum().item(), "truncated_count": truncated.sum().item(),
                            "termination_flags_0": dict(env.termination_manager.get_active_iterable_terms(0)),
                            "curriculum_state_0": dict(env.curriculum_manager.get_active_iterable_terms(0)),
                            "velocity_ranges": str(env.command_manager.get_term("base_velocity").cfg.ranges),
                        }
                        row["body_mass_kg_0"] = robot.data.body_mass.torch[0].tolist()
                        print(json.dumps(row, ensure_ascii=False))
                print(json.dumps({"completed_steps": args.steps, "finite": True}))
        finally:
            env.close()


if __name__ == "__main__":
    main()
