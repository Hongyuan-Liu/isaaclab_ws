"""Sim2Sim 控制循环：观测 → 策略 → 关节目标 → 一个控制周期内逐物理步计算 PD 力矩。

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
RAY_START_Z = 100.0


class Sim2Sim:
    def __init__(self, deploy: DeployConfig, model: mujoco.MjModel, policy: OnnxPolicy):
        self.deploy = deploy
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)  # 算出地形几何体位姿，出生前就能查地面高度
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
        for _ in range(round(d.sim_dt * d.decimation / self.model.opt.timestep)):  # 一个控制周期
            q, qd = self.data.qpos[7:], self.data.qvel[6:]
            self.data.ctrl[:] = np.clip(d.kp * (target - q) - d.kd * qd, -d.effort_limit, d.effort_limit)
            mujoco.mj_step(self.model, self.data)
        self.last_action = action

    def ground_height(self, x: float, y: float) -> float:
        """(x, y) 处地形表面高度：从高处竖直向下只对地形几何体求交；未命中为 −inf。"""
        geomid = np.zeros(1, dtype=np.int32)
        start = np.array([x, y, RAY_START_Z])
        dist = mujoco.mj_ray(self.model, self.data, start, DOWN, self.groups, 1, -1, geomid)
        return RAY_START_Z - dist if dist >= 0 else -np.inf

    def base_height(self) -> float:
        """基座离脚下地面的高度。"""
        return float(self.data.qpos[2] - self.ground_height(*self.data.qpos[:2]))

    def base_velocity(self) -> np.ndarray:
        """基座系 (vx, vy, wz)，与速度命令同一坐标系。"""
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, self.data.qpos[3:7])
        vx, vy, _ = rot.reshape(3, 3).T @ self.data.qvel[:3]
        return np.array([vx, vy, self.data.qvel[5]])

    @property
    def fallen(self) -> bool:
        tilt = np.arccos(np.clip(-projected_gravity(self.data)[2], -1.0, 1.0))
        return self.base_height() < FALL_HEIGHT or bool(tilt > FALL_TILT)
