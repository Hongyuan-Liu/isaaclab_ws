"""录制：按命令时间表运行，离屏渲染 MP4，并写逐步日志和汇总。适合 SSH 服务器。"""

import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from mujoco_sim2sim.commands import Segment, command_at
from mujoco_sim2sim.session import Session, follow_camera, render

AFTER_FALL = 1.0  # 摔倒后再录 1 s 便于看清过程


def record(session: Session, segments: list[Segment], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    sim, dt = session.sim, session.control_dt
    renderer, camera = mujoco.Renderer(session.model, 480, 640), follow_camera(session)
    rows, fall_time = [], None
    with imageio.get_writer(output / "video.mp4", fps=round(1 / dt)) as video:
        for k in range(round(sum(s.duration for s in segments) / dt)):
            t = k * dt
            command = command_at(segments, t)
            sim.step(command)
            fallen = sim.fallen
            rows.append([round(t + dt, 4), *command, *sim.base_velocity(), sim.base_height(), int(fallen)])
            video.append_data(render(renderer, session, camera))
            if fallen and fall_time is None:
                fall_time = t + dt
            if fall_time is not None and t + dt - fall_time >= AFTER_FALL:
                break
    renderer.close()

    header = ["time", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "base_height", "fallen"]
    with open(output / "log.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    summary = {"tile": session.spawns[session.tile][0], "fall_time": fall_time, "segments": tracking(segments, rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def tracking(segments: list[Segment], rows: list[list[float]]) -> list[dict]:
    """各段速度跟踪的平均绝对误差，只统计摔倒前的步。"""
    log = np.array(rows)
    upright = log[log[:, 8] == 0] if len(log) else log
    result, start = [], 0.0
    for seg in segments:
        end = start + seg.duration
        part = upright[(upright[:, 0] > start) & (upright[:, 0] <= end)]
        err = np.abs(part[:, 4:7] - part[:, 1:4]).mean(axis=0) if len(part) else [None] * 3
        result.append(
            {
                "command": [seg.vx, seg.vy, seg.wz],
                "steps": len(part),
                "mean_abs_error": [None if e is None else round(float(e), 4) for e in err],
            }
        )
        start = end
    return result
