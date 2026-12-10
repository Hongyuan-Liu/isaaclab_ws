"""策略观测：按 deploy.yaml 的顺序读取各项，先裁剪后缩放（同 Isaac Lab 观测管理器），再拼历史。

各项与 Isaac Lab 的对应：
- base_ang_vel：基座系角速度。MuJoCo 自由关节的 qvel[3:6] 本身就在基座局部系。
- projected_gravity：重力方向 (0, 0, −1) 在基座系下的表示，R_baseᵀ·(0, 0, −1)。
- joint_pos_rel / joint_vel_rel：相对默认关节角 / 关节速度（默认速度为 0）。
- last_action：上一步策略原始输出（缩放前）。
- height_scan：HeightScanner 的读数。
"""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import DeployConfig


@dataclass
class State:
    data: mujoco.MjData
    command: np.ndarray
    last_action: np.ndarray
    scan: np.ndarray
    deploy: DeployConfig


def projected_gravity(data: mujoco.MjData) -> np.ndarray:
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, data.qpos[3:7])
    return rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])


READERS: dict[str, Callable[[State], np.ndarray]] = {
    "base_ang_vel": lambda s: s.data.qvel[3:6],
    "projected_gravity": lambda s: projected_gravity(s.data),
    "velocity_commands": lambda s: s.command,
    "joint_pos_rel": lambda s: s.data.qpos[7:] - s.deploy.default_joint_pos,
    "joint_vel_rel": lambda s: s.data.qvel[6:],
    "last_action": lambda s: s.last_action,
    "height_scan": lambda s: s.scan,
}


class ObservationBuilder:
    """单帧 = 各项依次拼接；history_order="term" 时输出 = 各项各自的 history_length 帧（旧→新）依次拼接。"""

    def __init__(self, deploy: DeployConfig):
        unknown = [t.name for t in deploy.observations if t.name not in READERS]
        if unknown:
            raise KeyError(f"unknown observation terms {unknown}; known: {sorted(READERS)}")
        if deploy.history_order != "term":
            raise ValueError(f"unsupported history_order {deploy.history_order!r}")
        self.terms = deploy.observations
        self.history: list[np.ndarray] = []  # 每项一个 (history_length, dim) 环形窗口

    def read(self, state: State) -> list[np.ndarray]:
        parts = []
        for t in self.terms:
            value = np.asarray(READERS[t.name](state), dtype=np.float64)
            if t.clip is not None:
                value = np.clip(value, *t.clip)
            parts.append(value * t.scale)
        return parts

    def frame(self, state: State) -> np.ndarray:
        return np.concatenate(self.read(state))

    def reset(self, state: State) -> None:
        """回合开始时用当前帧填满全部历史，与 Isaac Lab 历史缓冲首次写入的行为一致。"""
        self.history = [
            np.repeat(p[None], t.history_length, axis=0) for p, t in zip(self.read(state), self.terms, strict=True)
        ]

    def __call__(self, state: State) -> np.ndarray:
        for window, part in zip(self.history, self.read(state), strict=True):
            window[:-1] = window[1:]
            window[-1] = part
        return np.concatenate([w.ravel() for w in self.history])
