"""测试共用：夹具路径、部署配置和摆放机器人。"""

from pathlib import Path

import mujoco
import numpy as np

from mujoco_sim2sim.deploy import load_deploy

DATA = Path(__file__).resolve().parent / "data"
DEPLOY = load_deploy(DATA / "deploy_sample.yaml")


def pose_robot(model, data, x=0.0, y=0.0, z=1.0, yaw=0.0, pitch=0.0):
    """把浮动基座放到给定位置和偏航/俯仰，关节取默认角，再做一次前向运动学。"""
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, [0.0, pitch, yaw], "XYZ")
    data.qpos[:3] = [x, y, z]
    data.qpos[3:7] = quat
    data.qpos[7:] = DEPLOY.default_joint_pos
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
