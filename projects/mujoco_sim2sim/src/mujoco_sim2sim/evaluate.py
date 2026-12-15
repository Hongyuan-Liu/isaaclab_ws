"""重复试验：在 MuJoCo 中重放 robot_learning 的 evaluate_course.py 做过的全部试验，统计每块地形的摔倒率。

地形取 Isaac 那次评估保存的 course.npz（random_rough 每次启动 Isaac 都不同），出生点取它的 trials.csv，
命令表、摔倒判据和指标定义与 Isaac 侧相同，两边的摔倒率可以直接比较。不渲染，按 CPU 核数多进程并行。
"""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from mujoco_sim2sim.commands import Segment, command_at
from mujoco_sim2sim.deploy import load_deploy
from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scene import Course, build_model
from mujoco_sim2sim.sim import Sim2Sim

FIELDS = ["tile", "trial", "x", "y", "fall_time", "fall_segment", "err_walk", "err_side", "err_turn"]
ERRORS = ("err_walk", "err_side", "err_turn")


def run_trial(sim: Sim2Sim, segments: list[Segment], x: float, y: float) -> np.ndarray:
    """从 (x, y) 处地面出生，按命令表运行到结束或第一次摔倒。每行：time、命令、基座系实际速度、fallen。"""
    z = sim.ground_height(x, y)
    if not np.isfinite(z):
        raise ValueError(f"spawn ({x:.2f}, {y:.2f}) is outside the terrain")
    sim.reset(np.array([x, y, z]))
    dt = sim.deploy.sim_dt * sim.deploy.decimation
    rows = []
    for k in range(round(sum(s.duration for s in segments) / dt)):
        command = command_at(segments, k * dt)
        sim.step(command)
        fallen = sim.fallen
        rows.append([(k + 1) * dt, *command, *sim.base_velocity(), int(fallen)])
        if fallen:
            break
    return np.array(rows)


def trial_metrics(segments: list[Segment], rows: np.ndarray) -> dict:
    """摔倒时间与所在命令段，以及摔倒前行走（只有 vx）、横移（vy）、转向（wz）三类命令的平均绝对跟踪误差。"""
    fallen = np.flatnonzero(rows[:, 7] > 0)
    fall_time = float(rows[fallen[0], 0]) if len(fallen) else None
    ends = np.cumsum([s.duration for s in segments])
    upright = rows[: fallen[0]] if len(fallen) else rows
    cmd, vel = upright[:, 1:4], upright[:, 4:7]
    masks = [(cmd[:, 0] != 0) & (cmd[:, 1] == 0) & (cmd[:, 2] == 0), cmd[:, 1] != 0, cmd[:, 2] != 0]
    errors = {
        k: float(np.abs(vel[m, i] - cmd[m, i]).mean()) if m.any() else None
        for i, (k, m) in enumerate(zip(ERRORS, masks, strict=True))
    }
    return {
        "fall_time": fall_time,
        "fall_segment": None if fall_time is None else int(np.searchsorted(ends, fall_time - 1e-9)),
        **errors,
    }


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
            k: round(float(np.mean(v)), 3) if (v := [t[k] for t in rows if t[k] is not None]) else None for k in ERRORS
        }
        result[name] = {
            "trials": len(rows),
            "falls": len(falls),
            "fall_rate": round(len(falls) / len(rows), 3),
            "fall_segments": dict(sorted(segments.items())),
            **mean,
        }
    return result


_worker: dict = {}


def _init_worker(exported: Path, course: Path, segments: list[Segment]) -> None:
    deploy = load_deploy(exported / "deploy.yaml")
    policy = OnnxPolicy(exported / "policy.onnx", deploy.obs_dim, threads=1)
    _worker.update(deploy=deploy, policy=policy, course=course, segments=segments, sims={})


def _run(task: tuple[int, str, int, float, float]) -> dict:
    tile, name, trial, x, y = task
    sims = _worker["sims"]
    if tile not in sims:  # 每个进程每块地形只建一次模型
        deploy = _worker["deploy"]
        sims[tile] = Sim2Sim(deploy, build_model(deploy, Course(_worker["course"], tile)), _worker["policy"])
    rows = run_trial(sims[tile], _worker["segments"], x, y)
    return {"tile": name, "trial": trial, "x": x, "y": y, **trial_metrics(_worker["segments"], rows)}


def evaluate(exported: Path, isaac_dir: Path, segments: list[Segment], workers: int | None = None) -> Path:
    """重放 isaac_dir 中的全部试验，结果写到 <run>/sim2sim/evaluate_<时间>/，返回该目录。"""
    course = isaac_dir / "course.npz"
    names = [str(n) for n in np.load(course)["tile_names"]]
    with open(isaac_dir / "trials.csv") as f:
        tasks = [
            (names.index(r["tile"]), r["tile"], int(r["trial"]), float(r["x"]), float(r["y"]))
            for r in csv.DictReader(f)
        ]
    with ProcessPoolExecutor(
        workers or os.cpu_count(), initializer=_init_worker, initargs=(exported, course, segments)
    ) as pool:
        trials = list(pool.map(_run, tasks, chunksize=4))

    out = exported.resolve().parent / "sim2sim" / f"evaluate_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    out.mkdir(parents=True)
    with open(out / "trials.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(trials)
    isaac = json.loads((isaac_dir / "summary.json").read_text())
    summary = {"simulator": "mujoco", "isaac": str(isaac_dir.resolve()), "tiles": summarize(names, trials)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"{'tile':22s} {'falls Isaac':>12s} {'falls MuJoCo':>13s} {'walk err I/M':>14s}")
    for name in names:
        i, m = isaac["tiles"][name], summary["tiles"][name]
        falls = f"{i['falls']:>5d}/{i['trials']:<6d} {m['falls']:>6d}/{m['trials']:<6d}"
        print(f"{name:22s} {falls} {i['err_walk']}/{m['err_walk']}")
    return out
