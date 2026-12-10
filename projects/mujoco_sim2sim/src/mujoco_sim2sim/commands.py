"""速度命令时间表：YAML 中按顺序列出分段，每段 duration 秒内保持 (vx, vy, wz)。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_COMMANDS = Path(__file__).resolve().parents[2] / "commands" / "default.yaml"
RANGE_KEYS = {"vx": "lin_vel_x", "vy": "lin_vel_y", "wz": "ang_vel_z"}


@dataclass(frozen=True)
class Segment:
    duration: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


def load_commands(path: Path, ranges: dict[str, tuple[float, float]] | None = None) -> list[Segment]:
    segments = [Segment(**{k: float(v) for k, v in item.items()}) for item in yaml.safe_load(Path(path).read_text())]
    for i, seg in enumerate(segments):
        for key, range_key in RANGE_KEYS.items():
            lo, hi = (ranges or {}).get(range_key, (-np.inf, np.inf))
            if not lo <= getattr(seg, key) <= hi:
                raise ValueError(f"segment {i}: {key}={getattr(seg, key)} outside training range [{lo}, {hi}]")
    return segments


def command_at(segments: list[Segment], t: float) -> np.ndarray:
    end = 0.0
    for seg in segments:
        end += seg.duration
        if t < end:
            return np.array([seg.vx, seg.vy, seg.wz])
    return np.zeros(3)
