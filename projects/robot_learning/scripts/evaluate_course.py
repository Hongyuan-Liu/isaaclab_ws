"""在 Isaac 中按 sim2sim 的条件在试验场上做重复试验，统计每块地形的摔倒率，结果可在 MuJoCo 中原样重放对照。

每块地形 --trials 个机器人同时跑同一份命令表：出生在地形块 −x 边缘内 0.5 m 附近（第 0 次在标称点，其余在
前后 ±0.25 m、左右 ±1 m 内随机）、朝 +x；标称动力学（见 course_env_cfg）；关闭观测噪声、推扰和课程。
摔倒判据同 MuJoCo（基座离地 < 0.4 m 或倾角 > 0.8 rad），另外 Isaac 的终止（倾斜、躯干触地）也算摔倒。

输出 <run>/isaac_course/<时间>/：
- trials.csv：每次试验的地形、出生点、摔倒时间与所在命令段、各类命令的跟踪误差；
- summary.json：每块地形的摔倒率与平均跟踪误差；
- course.npz：本次 Isaac 实际用的地形（random_rough 每次启动都不同），供 `mujoco-sim2sim evaluate` 重放。

用法：python projects/robot_learning/scripts/evaluate_course.py --checkpoint <run>/model_N.pt --viz none
"""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

import robot_learning.tasks  # noqa: F401 -- 注册任务
from robot_learning.course import course_env_cfg, ground_height, rasterize, scanned_terrain_mesh
from robot_learning.evaluation import (
    command_at,
    fallen,
    load_segments,
    spawn_points,
    trial_metrics,
)
from robot_learning.tasks.velocity.config.g1_rough import TASK_ID
from robot_learning.tasks.velocity.config.g1_rough.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg

# 与 MuJoCo 用同一份命令表，两边才能逐段比较。
DEFAULT_COMMANDS = Path(__file__).resolve().parents[2] / "mujoco_sim2sim" / "commands" / "default.yaml"
TRIAL_FIELDS = ["tile", "trial", "x", "y", "fall_time", "fall_segment", "err_walk", "err_side", "err_turn"]


def evaluation_cfg(difficulty: float, device: str, trials: int, duration: float):
    cfg = course_env_cfg(difficulty, device)
    cfg.scene.num_envs *= trials  # 环境按块连续分配：第 i 个环境在第 i // trials 块地形
    cfg.events.root_state.params["pose_range"] = {}  # 出生在环境原点、朝 +x；原点在运行时设为各自的出生点
    cfg.episode_length_s = duration + 5.0  # 不会超时；终止条件保留，摔倒的机器人立即重置（见 evaluation.fallen）
    command = cfg.commands.base_velocity
    command.resampling_time_range = (1e9, 1e9)  # 命令只由本脚本写入
    command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
    return cfg


def summarize(names: list[str], trials: list[dict]) -> dict:
    """每块地形：试验次数、摔倒次数与比例、摔倒所在命令段的计数、各类命令的平均跟踪误差。"""
    result = {}
    for name in names:
        rows = [t for t in trials if t["tile"] == name]
        falls = [t for t in rows if t["fall_time"] is not None]
        segments: dict[int, int] = {}
        for t in falls:
            segments[t["fall_segment"]] = segments.get(t["fall_segment"], 0) + 1
        mean = {
            k: round(float(np.mean(v)), 3) if (v := [t[k] for t in rows if t[k] is not None]) else None
            for k in ("err_walk", "err_side", "err_turn")
        }
        result[name] = {
            "trials": len(rows),
            "falls": len(falls),
            "fall_rate": round(len(falls) / len(rows), 3),
            "fall_segments": dict(sorted(segments.items())),
            **mean,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--difficulty", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=30, help="每块地形的试验次数")
    parser.add_argument("--seed", type=int, default=0, help="出生点随机偏移的种子")
    parser.add_argument("--commands", type=Path, default=DEFAULT_COMMANDS)
    add_launcher_args(parser)
    args = parser.parse_args()
    segments = load_segments(args.commands)
    duration = sum(s.duration for s in segments)
    out_dir = args.checkpoint.resolve().parent / "isaac_course" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    env_cfg = evaluation_cfg(args.difficulty, args.device or "cuda:0", args.trials, duration)
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK_ID, cfg=env_cfg)
        vec_env = RslRlVecEnvWrapper(env)
        agent_cfg = handle_deprecated_rsl_rl_cfg(G1RoughPPORunnerCfg(), check_rsl_rl_version())
        runner = create_rsl_rl_runner(vec_env, agent_cfg)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        base = env.unwrapped
        robot, dt, device = base.scene["robot"], base.step_dt, base.device
        names = list(env_cfg.scene.terrain.terrain_generator.sub_terrains)
        terrain = base.scene.terrain
        course = rasterize(scanned_terrain_mesh(base.scene["height_scanner"]), device=device)
        tile_origins = terrain.terrain_origins[0].cpu().numpy()  # 1 行 × N 块，各块中心
        out_dir.mkdir(parents=True)
        np.savez_compressed(
            out_dir / "course.npz",
            **course,
            tile_origins=tile_origins,
            tile_names=np.array(names),
            difficulty=args.difficulty,
        )

        # 每个环境的原点设为它的出生点，高度取该处地面；复位后机器人就站在出生点上。
        half = float(tile_origins[1, 1] - tile_origins[0, 1]) / 2
        spawns = spawn_points(tile_origins[:, :2], half, args.trials, args.seed).reshape(-1, 2)
        origins = terrain.env_origins
        origins[:, :2] = torch.tensor(spawns, dtype=origins.dtype, device=device)
        origins[:, 2] = torch.tensor(ground_height(course, spawns), dtype=origins.dtype, device=device)
        obs, _ = vec_env.reset()

        command = base.command_manager.get_term("base_velocity").vel_command_b
        steps = round(duration / dt)
        log = np.zeros((steps, base.num_envs, 8))
        with torch.inference_mode():
            for k in range(steps):
                # 本步结束时算出的观测供下一步的策略使用，所以这里写入下一步的命令。
                command[:] = torch.tensor(command_at(segments, (k + 1) * dt), device=device)
                obs, _, _, _ = vec_env.step(policy(obs))
                data = robot.data
                pos = data.root_pos_w.torch.cpu().numpy()
                lin = data.root_lin_vel_b.torch.cpu().numpy()
                ang = data.root_ang_vel_b.torch.cpu().numpy()
                tilt = np.arccos(np.clip(-data.projected_gravity_b.torch[:, 2].cpu().numpy(), -1.0, 1.0))
                height = pos[:, 2] - ground_height(course, pos[:, :2])
                log[k, :, 0] = (k + 1) * dt
                log[k, :, 1:4] = command_at(segments, k * dt)
                log[k, :, 4:7] = np.stack([lin[:, 0], lin[:, 1], ang[:, 2]], axis=1)
                terminated = base.termination_manager.terminated.cpu().numpy()
                log[k, :, 7] = fallen(height, tilt, terminated)
                if (k + 1) % 1000 == 0:  # 每 20 s 仿真时间报告一次进度：至今摔倒过的试验数
                    falls = int(log[: k + 1, :, 7].any(axis=0).sum())
                    print(f"t = {(k + 1) * dt:5.0f} s, fallen {falls}/{base.num_envs}", flush=True)
        trials = []
        for i in range(len(spawns)):
            tile, trial = divmod(i, args.trials)
            metrics = trial_metrics(segments, log[:, i])
            trials.append({"tile": names[tile], "trial": trial, "x": spawns[i, 0], "y": spawns[i, 1], **metrics})
        with open(out_dir / "trials.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, TRIAL_FIELDS)
            writer.writeheader()
            writer.writerows(trials)
        summary = {
            "simulator": "isaac",
            "checkpoint": str(args.checkpoint.resolve()),
            "difficulty": args.difficulty,
            "trials_per_tile": args.trials,
            "tiles": summarize(names, trials),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        for name, s in summary["tiles"].items():
            print(f"{name:22s} falls {s['falls']:3d}/{s['trials']:<3d} walk {s['err_walk']} side {s['err_side']}")
        print(f"wrote {out_dir}")
        env.close()  # 退出仿真上下文会结束进程，所以结果要在这之前写完


if __name__ == "__main__":
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    main()
