"""对照检查：把 Isaac 录制的每一步状态原样写进 MuJoCo，复算躯干位置、高度扫描和单帧观测并逐项比较。

状态相同而读数不同，说明两边的运动学、地形、扫描或观测定义不一致；这一步不涉及策略和动力学。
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
SCAN_MEDIAN_TOL = 2e-3
SCAN_P99_TOL = 2e-2  # 台阶竖直边缘处受高度场 0.02 m 分辨率影响
OBS_TOL = 1e-4


@dataclass
class Report:
    max_error: dict[str, float] = field(default_factory=dict)
    scan_median: float = 0.0
    scan_p99: float = 0.0
    tile_scan_p99: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        obs_ok = all(v <= OBS_TOL for k, v in self.max_error.items() if k not in ("torso_pos_w", "height_scan"))
        return (
            self.max_error["torso_pos_w"] <= TORSO_TOL
            and self.scan_median <= SCAN_MEDIAN_TOL
            and self.scan_p99 <= SCAN_P99_TOL
            and obs_ok
        )

    def table(self) -> str:
        rows = [f"{'term':<20}{'max |err|':>12}  limit"]
        for k, v in self.max_error.items():
            limit = {"torso_pos_w": f"{TORSO_TOL:g}", "height_scan": "see below"}.get(k, f"{OBS_TOL:g}")
            rows.append(f"{k:<20}{v:>12.3e}  {limit}")
        rows.append(f"{'scan median':<20}{self.scan_median:>12.3e}  {SCAN_MEDIAN_TOL:g}")
        rows.append(f"{'scan p99':<20}{self.scan_p99:>12.3e}  {SCAN_P99_TOL:g}")
        rows += [f"  p99 {name:<15}{v:>12.3e}" for name, v in self.tile_scan_p99.items()]
        rows.append("PASSED" if self.passed else "FAILED")
        return "\n".join(rows)


def compare(exported: Path) -> Report:
    exported = Path(exported)
    deploy = load_deploy(exported / "deploy.yaml")
    model = build_model(deploy, Course(exported / "course.npz"))
    data = mujoco.MjData(model)
    scanner, builder = HeightScanner(model, deploy.scan), ObservationBuilder(deploy)
    torso = model.body(deploy.scan.body).id
    ref = np.load(exported / "reference.npz")
    tiles = [str(n) for n in np.load(exported / "course.npz")["tile_names"]]
    steps, envs = ref["root_pos_w"].shape[:2]

    names = [t.name for t in deploy.observations]
    bounds = np.cumsum([0] + [t.dim for t in deploy.observations])
    errors = {k: 0.0 for k in ["torso_pos_w", *names]}
    scan_err = np.zeros((steps, envs, bounds[-1] - bounds[-2]))
    for t in range(steps):
        for n in range(envs):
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
            scan_err[t, n] = diff[bounds[-2] :] if names[-1] == "height_scan" else 0.0
    report = Report(errors, float(np.median(scan_err)), float(np.percentile(scan_err, 99)))
    if len(tiles) == envs:
        report.tile_scan_p99 = {name: float(np.percentile(scan_err[:, i], 99)) for i, name in enumerate(tiles)}
    return report
