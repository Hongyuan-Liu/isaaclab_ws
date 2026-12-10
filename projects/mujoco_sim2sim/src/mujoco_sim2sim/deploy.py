"""读取训练端导出的 deploy.yaml：关节、增益、时序、观测排布和高度扫描参数。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class ObsTerm:
    name: str
    dim: int
    scale: float
    clip: tuple[float, float] | None
    history_length: int


@dataclass(frozen=True)
class ScanSpec:
    body: str
    offset_z: float
    ray_xy: np.ndarray  # (R, 2)，躯干偏航系下的射线水平坐标，顺序同训练端
    offset: float
    clip: tuple[float, float]


@dataclass(frozen=True)
class DeployConfig:
    robot: str
    joint_names: list[str]
    default_joint_pos: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    armature: np.ndarray
    action_scale: float
    sim_dt: float
    decimation: int
    observations: list[ObsTerm]
    history_order: str
    scan: ScanSpec
    command_ranges: dict[str, tuple[float, float]]

    @property
    def frame_dim(self) -> int:
        return sum(t.dim for t in self.observations)

    @property
    def obs_dim(self) -> int:
        return sum(t.dim * t.history_length for t in self.observations)


def load_deploy(path: Path) -> DeployConfig:
    d = yaml.safe_load(Path(path).read_text())
    scan = d["height_scan"]
    return DeployConfig(
        robot=d["robot"],
        joint_names=list(d["joint_names"]),
        **{
            k: np.asarray(d[k], dtype=np.float64) for k in ("default_joint_pos", "kp", "kd", "effort_limit", "armature")
        },
        action_scale=float(d["action_scale"]),
        sim_dt=float(d["sim_dt"]),
        decimation=int(d["decimation"]),
        observations=[
            ObsTerm(
                o["name"],
                int(o["dim"]),
                float(o["scale"]),
                tuple(o["clip"]) if o["clip"] else None,
                int(o["history_length"]),
            )
            for o in d["observations"]
        ],
        history_order=d["history_order"],
        scan=ScanSpec(
            scan["body"],
            float(scan["offset_z"]),
            np.asarray(scan["ray_xy"], dtype=np.float64),
            float(scan["offset"]),
            tuple(scan["clip"]),
        ),
        command_ranges={k: tuple(v) for k, v in d["command_ranges"].items()},
    )
