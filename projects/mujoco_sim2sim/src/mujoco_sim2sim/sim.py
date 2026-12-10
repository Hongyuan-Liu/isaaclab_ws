"""Sim2Sim 控制循环：观测 → 策略 → 关节目标 → decimation 个物理步的 PD 力矩。

Isaac 侧执行器是 PhysX 隐式 PD，这里在每个物理步显式计算
τ = clip(kp·(q* − q) − kd·q̇, ±effort_limit) 并写入 MuJoCo 的电机（gear = 1）。
"""

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import DeployConfig
from mujoco_sim2sim.observations import ObservationBuilder, State, projected_gravity
from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scan import DOWN, HeightScanner

SPAWN_HEIGHT = 0.8  # 基座初始高度，同训练端 init_state.pos
FALL_HEIGHT = 0.4
FALL_TILT = 0.8  # rad，同训练端 tilt 终止条件


class Sim2Sim:
    def __init__(self, deploy: DeployConfig, model: mujoco.MjModel, policy: OnnxPolicy):
        self.deploy = deploy
        self.model = model
        self.data = mujoco.MjData(model)
        self.policy = policy
        self.scanner = HeightScanner(model, deploy.scan)
        self.obs = ObservationBuilder(deploy)
        self.command = np.zeros(3)
        self.last_action = np.zeros(len(deploy.joint_names))
        self.groups = self.scanner.groups

    @property
    def time(self) -> float:
        return float(self.data.time)

    def state(self) -> State:
        return State(self.data, self.command, self.last_action, self.scanner(self.data), self.deploy)

    def reset(self, spawn_xyz: np.ndarray, yaw: float = 0.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [spawn_xyz[0], spawn_xyz[1], spawn_xyz[2] + SPAWN_HEIGHT]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qpos[7:] = self.deploy.default_joint_pos
        mujoco.mj_forward(self.model, self.data)
        self.command = np.zeros(3)
        self.last_action = np.zeros_like(self.last_action)
        self.obs.reset(self.state())

    def step(self, command: np.ndarray) -> None:
        self.command = np.asarray(command, dtype=np.float64)
        action = self.policy(self.obs(self.state()))
        target = self.deploy.default_joint_pos + self.deploy.action_scale * action
        d = self.deploy
        for _ in range(d.decimation):
            q, qd = self.data.qpos[7:], self.data.qvel[6:]
            self.data.ctrl[:] = np.clip(d.kp * (target - q) - d.kd * qd, -d.effort_limit, d.effort_limit)
            mujoco.mj_step(self.model, self.data)
        self.last_action = action

    def ground_below_base(self) -> float:
        base = self.data.qpos[:3].copy()
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, base, DOWN, self.groups, 1, -1, geomid)
        return base[2] - dist if dist >= 0 else -np.inf

    @property
    def fallen(self) -> bool:
        tilt = np.arccos(np.clip(-projected_gravity(self.data)[2], -1.0, 1.0))
        return bool(self.data.qpos[2] - self.ground_below_base() < FALL_HEIGHT or tilt > FALL_TILT)
