"""试验场重复试验的纯计算部分：命令表、出生点、单次试验指标。与 mujoco_sim2sim 的 evaluate 用同样的定义。

日志每行：time（该控制周期结束时刻）、cmd_vx、cmd_vy、cmd_wz、vx、vy、wz（基座系实际速度）、fallen。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

FALL_HEIGHT, FALL_TILT = 0.4, 0.8  # 基座离地 < 0.4 m 或倾角 > 0.8 rad 记为摔倒，同 mujoco_sim2sim
SPAWN_JITTER = (0.25, 1.0)  # 出生点相对边缘出生点的随机偏移范围：前后 ±0.25 m、左右 ±1 m


@dataclass(frozen=True)
class Segment:
    duration: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


def load_segments(path: Path) -> list[Segment]:
    return [Segment(**{k: float(v) for k, v in item.items()}) for item in yaml.safe_load(Path(path).read_text())]


def command_at(segments: list[Segment], t: float) -> np.ndarray:
    end = 0.0
    for seg in segments:
        end += seg.duration
        if t < end:
            return np.array([seg.vx, seg.vy, seg.wz])
    return np.zeros(3)


def fallen(height: np.ndarray, tilt: np.ndarray, terminated: np.ndarray) -> np.ndarray:
    """基座离地 < 0.4 m、倾角 > 0.8 rad，或这一步被 Isaac 的终止条件（倾斜、躯干触地）判了终止。

    评估保留 Isaac 的终止：摔倒后躺着不动的机器人会让 PhysX 卡死在某一步（见问题与修复记录），
    终止后立即重置就没有这个问题；重置在同一步内完成，事后读到的是重置后的状态，所以终止本身也算摔倒。
    """
    return (height < FALL_HEIGHT) | (tilt > FALL_TILT) | terminated


def spawn_points(centers: np.ndarray, half: float, trials: int, seed: int) -> np.ndarray:
    """(块数, trials, 2)：地形块 −x 边缘内 0.5 m 为标称出生点，第 0 次不偏移，其余在 SPAWN_JITTER 内均匀随机。"""
    nominal = np.asarray(centers)[:, None, :] - [half - 0.5, 0.0]
    jitter = np.random.default_rng(seed).uniform(-1.0, 1.0, (len(centers), trials, 2)) * SPAWN_JITTER
    jitter[:, 0] = 0.0
    return nominal + jitter


def trial_metrics(segments: list[Segment], rows: np.ndarray) -> dict:
    """摔倒时间与所在命令段，以及摔倒前行走（只有 vx）、横移（vy）、转向（wz）三类命令的平均绝对跟踪误差。"""
    fallen = np.flatnonzero(rows[:, 7] > 0)
    fall_time = float(rows[fallen[0], 0]) if len(fallen) else None
    ends = np.cumsum([s.duration for s in segments])
    upright = rows[: fallen[0]] if len(fallen) else rows
    cmd, vel = upright[:, 1:4], upright[:, 4:7]
    kinds = {
        "err_walk": (cmd[:, 0] != 0) & (cmd[:, 1] == 0) & (cmd[:, 2] == 0),
        "err_side": cmd[:, 1] != 0,
        "err_turn": cmd[:, 2] != 0,
    }
    axis = {"err_walk": 0, "err_side": 1, "err_turn": 2}
    errors = {k: float(np.abs(vel[m, axis[k]] - cmd[m, axis[k]]).mean()) if m.any() else None for k, m in kinds.items()}
    return {
        "fall_time": fall_time,
        "fall_segment": None if fall_time is None else int(np.searchsorted(ends, fall_time - 1e-9)),
        **errors,
    }
