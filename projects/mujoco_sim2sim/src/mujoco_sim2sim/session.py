"""一次运行的共用部分：读取导出目录、组装场景、加载策略、确定出生点。三种运行方式只在显示和输入上不同。"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import DeployConfig, load_deploy
from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scene import Course, Flat, Step, build_model, tile_spawns
from mujoco_sim2sim.sim import Sim2Sim

# 单侧台阶场景：台阶在机器人左侧，机器人沿台阶边缘外 0.5 m 平行走过。扫描若左右颠倒，策略会以为台阶在右侧。
STEP = Step(height=0.1, side="left")
STEP_SPAWN = np.array([-2.0, -0.5])


@dataclass
class Session:
    """exported 目录 + 场景名 + 当前地形块。试验场每次只加载一块，换块时重建模型。"""

    exported: Path
    scene: str
    deploy: DeployConfig
    policy: OnnxPolicy
    spawns: list[tuple[str, np.ndarray]]
    tile: int = 0
    sim: Sim2Sim | None = None

    @property
    def model(self) -> mujoco.MjModel:
        return self.sim.model

    @property
    def control_dt(self) -> float:
        return self.deploy.sim_dt * self.deploy.decimation

    def select(self, tile: int) -> None:
        """切换到另一块地形（重建模型），并复位。"""
        self.tile = tile
        terrain = {"course": lambda: Course(self.exported / "course.npz", tile), "flat": Flat, "step": lambda: STEP}
        self.sim = Sim2Sim(self.deploy, build_model(self.deploy, terrain[self.scene]()), self.policy)
        self.reset()

    def reset(self) -> None:
        x, y = self.spawns[self.tile][1]
        z = self.sim.ground_height(x, y)
        if not np.isfinite(z):
            raise ValueError(f"spawn ({x:.2f}, {y:.2f}) is outside the terrain")
        self.sim.reset(np.array([x, y, z]))


def course_spawns(npz_path: Path) -> list[tuple[str, np.ndarray]]:
    """试验场出生点：地形块 −x 边缘内 0.5 m，朝 +x，前进时穿过整块（块为正方形，边长 = 块原点间距）。"""
    tiles = tile_spawns(npz_path)
    half = (tiles[1][1][1] - tiles[0][1][1]) / 2 if len(tiles) > 1 else 0.5
    return [(name, origin[:2] - [half - 0.5, 0.0]) for name, origin in tiles]


def open_session(exported: Path, scene: str, tile: str | int = 0) -> Session:
    exported = Path(exported)
    deploy = load_deploy(exported / "deploy.yaml")
    spawns = {
        "course": lambda: course_spawns(exported / "course.npz"),
        "flat": lambda: [("flat", np.zeros(2))],
        "step": lambda: [("step_left", STEP_SPAWN)],
    }[scene]()
    names = [n for n, _ in spawns]
    index = names.index(tile) if isinstance(tile, str) and not tile.isdigit() else int(tile)
    session = Session(exported, scene, deploy, OnnxPolicy(exported / "policy.onnx", deploy.obs_dim), spawns, index)
    session.select(index)
    return session


def follow_camera(session: Session) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = session.model.body("pelvis").id
    camera.distance, camera.elevation, camera.azimuth = 3.0, -20.0, 135.0
    return camera


def render(renderer: mujoco.Renderer, session: Session, camera: mujoco.MjvCamera) -> np.ndarray:
    """离屏渲染一帧。关闭阴影：阴影要把高度场再画一遍，渲染时间约增加 3 倍。"""
    renderer.update_scene(session.sim.data, camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    return renderer.render()
