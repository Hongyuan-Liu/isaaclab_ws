"""对照检查：把 Isaac 录制的每一步状态原样写进 MuJoCo，复算躯干位置、高度扫描和单帧观测并逐项比较。

状态相同而读数不同，说明两边的运动学、地形、扫描或观测定义不一致；这一步不涉及策略和动力学。

扫描的容差按射线分别给：试验场在 MuJoCo 里是 0.02 m 的高度场，竖直的台阶边缘变成一个栅格宽的斜坡，
落在斜坡上的射线读数可以相差到当地的起伏。所以每条射线允许的误差 = SCAN_TOL + 命中点周围一个栅格内的
高度起伏，按 99.9 分位判定：random_rough 上偶有沿网格对角线、比栅格还细的棱，棱顶高于周围所有采样点，
这类射线不到 0.01%。镜像、错位、偏航错误会让大多数射线超出容差。重置那一帧 Isaac 的扫描仍是重置前的读数，跳过。
"""

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import load_deploy
from mujoco_sim2sim.observations import ObservationBuilder, State
from mujoco_sim2sim.scan import HeightScanner
from mujoco_sim2sim.scene import Course, build_model

TORSO_TOL = 1e-3
SCAN_TOL = 2e-3
OBS_TOL = 1e-4
EDGE_RELIEF = 5e-3  # 起伏超过 5 mm 的射线计为"边缘附近"，只用于报告


@dataclass
class Report:
    max_error: dict[str, float] = field(default_factory=dict)
    scan_median: float = 0.0
    scan_excess: float = 0.0  # (误差 − 当地起伏) 的 99.9 分位
    scan_excess_max: float = 0.0
    edge_fraction: float = 0.0
    tile_scan_excess: dict[str, float] = field(default_factory=dict)
    frames: int = 0
    skipped_resets: int = 0

    @property
    def passed(self) -> bool:
        obs_ok = all(v <= OBS_TOL for k, v in self.max_error.items() if k not in ("torso_pos_w", "height_scan"))
        return (
            self.max_error["torso_pos_w"] <= TORSO_TOL
            and self.scan_median <= SCAN_TOL
            and self.scan_excess <= SCAN_TOL
            and obs_ok
        )

    def table(self) -> str:
        rows = [f"{'term':<22}{'max |err|':>12}  limit"]
        for k, v in self.max_error.items():
            limit = {"torso_pos_w": f"{TORSO_TOL:g}", "height_scan": "relief + 0.002"}.get(k, f"{OBS_TOL:g}")
            rows.append(f"{k:<22}{v:>12.3e}  {limit}")
        rows.append(f"{'scan median':<22}{self.scan_median:>12.3e}  {SCAN_TOL:g}")
        rows.append(f"{'scan err-relief p99.9':<22}{self.scan_excess:>12.3e}  {SCAN_TOL:g}")
        rows.append(f"{'scan err-relief max':<22}{self.scan_excess_max:>12.3e}")
        rows += [f"  {name:<20}{v:>12.3e}" for name, v in self.tile_scan_excess.items()]
        rows.append(
            f"rays near edges {self.edge_fraction:.1%}; frames {self.frames}, skipped resets {self.skipped_resets}"
        )
        rows.append("PASSED" if self.passed else "FAILED")
        return "\n".join(rows)


def local_relief(course, xy: np.ndarray) -> np.ndarray:
    """高度表上每个点周围 ±1 个栅格内的最大高差；落在高度表外为 0。"""
    heights, res = np.asarray(course["heights"]), float(course["resolution"])
    ij = np.rint((xy - np.asarray(course["origin_xy"])) / res).astype(int)[:, ::-1]  # (行=y, 列=x)
    window = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1).reshape(-1, 2)
    cells = ij[:, None, :] + window[None]
    inside = np.all((cells >= 0) & (cells < heights.shape), axis=-1)
    values = heights[np.clip(cells[..., 0], 0, heights.shape[0] - 1), np.clip(cells[..., 1], 0, heights.shape[1] - 1)]
    hi = np.where(inside, values, -np.inf).max(axis=1)
    lo = np.where(inside, values, np.inf).min(axis=1)
    return np.where(np.isfinite(hi - lo), hi - lo, 0.0)


def compare(exported: Path) -> Report:
    exported = Path(exported)
    deploy = load_deploy(exported / "deploy.yaml")
    course = np.load(exported / "course.npz")
    model = build_model(deploy, Course(exported / "course.npz"))
    data = mujoco.MjData(model)
    scanner, builder = HeightScanner(model, deploy.scan), ObservationBuilder(deploy)
    torso = model.body(deploy.scan.body).id
    ref = np.load(exported / "reference.npz")
    tiles = [str(n) for n in course["tile_names"]]
    steps, envs = ref["root_pos_w"].shape[:2]
    just_reset = ref["just_reset"] if "just_reset" in ref.files else np.zeros((steps, envs), dtype=bool)

    names = [t.name for t in deploy.observations]
    bounds = np.cumsum([0] + [t.dim for t in deploy.observations])
    errors = {k: 0.0 for k in ["torso_pos_w", *names]}
    scan_err, excess, edge, tile = [], [], [], []
    for t in range(steps):
        for n in range(envs):
            if just_reset[t, n]:
                continue
            data.qpos[:] = np.concatenate(
                [ref["root_pos_w"][t, n], ref["root_quat_wxyz"][t, n], ref["joint_pos"][t, n]]
            )
            data.qvel[:] = np.concatenate(
                [ref["root_lin_vel_w"][t, n], ref["root_ang_vel_b"][t, n], ref["joint_vel"][t, n]]
            )
            mujoco.mj_forward(model, data)
            errors["torso_pos_w"] = max(
                errors["torso_pos_w"], float(np.abs(data.xpos[torso] - ref["torso_pos_w"][t, n]).max())
            )
            state = State(data, ref["command"][t, n], ref["last_action"][t, n], scanner(data), deploy)
            diff = np.abs(builder.frame(state) - ref["policy_frame"][t, n])
            for name, lo, hi in zip(names, bounds[:-1], bounds[1:], strict=True):
                errors[name] = max(errors[name], float(diff[lo:hi].max()))
            relief = local_relief(course, scanner.ray_xy_world(data))
            err = diff[bounds[-2] :]
            scan_err.append(err)
            excess.append(err - relief)
            edge.append(relief > EDGE_RELIEF)
            tile.append(np.full(len(err), n))
    excess, tile = np.concatenate(excess), np.concatenate(tile)
    report = Report(
        errors,
        float(np.median(scan_err)),
        float(np.percentile(excess, 99.9)),
        float(excess.max()),
        float(np.mean(edge)),
        frames=len(scan_err),
        skipped_resets=int(just_reset.sum()),
    )
    if len(tiles) == envs:
        report.tile_scan_excess = {name: float(np.percentile(excess[tile == i], 99.9)) for i, name in enumerate(tiles)}
    return report
