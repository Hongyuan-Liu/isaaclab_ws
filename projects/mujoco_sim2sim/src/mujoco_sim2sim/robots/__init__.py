"""各机器人的 MuJoCo 模型；名字与 deploy.yaml 的 robot 字段一致。"""

from pathlib import Path

import mujoco

ROBOTS = {"g1_29dof": Path(__file__).resolve().parent / "g1" / "g1_29dof_rev_1_0.xml"}

# MJCF 与 Isaac 训练用的 USD 碰撞形状不同，按 USD 调整（左右相同）。平地上只有脚底四个小球着地，看不出差别；
# 踩到台阶边、方块角、凸起时，鞋底盒托住脚，多出的碰撞件会碰到 Isaac 里碰不到的地方。
ADD_COLLISIONS = {  # (机体后缀, 类型, MuJoCo 尺寸, 位置)
    "g1_29dof": [
        ("ankle_roll_link", mujoco.mjtGeom.mjGEOM_BOX, [0.075, 0.03, 0.0075], [0.035, 0.0, -0.016]),  # 鞋底 15×6×1.5 cm
        ("ankle_roll_link", mujoco.mjtGeom.mjGEOM_SPHERE, [0.005, 0.0, 0.0], [0.14, 0.0, -0.028]),  # 脚尖小球
    ]
}
NO_COLLISION = {  # USD 里没有碰撞形状的机体
    "g1_29dof": ["hip_roll_link", "ankle_pitch_link", "shoulder_roll_link", "elbow_link", "wrist_pitch_link"]
}


def robot_spec(name: str) -> mujoco.MjSpec:
    """读入机器人 MJCF，删去自带地面，碰撞形状按 USD 调整。"""
    spec = mujoco.MjSpec.from_file(str(ROBOTS[name]))
    spec.delete(spec.geom("floor"))
    for side in ("left", "right"):
        for body, geom_type, size, pos in ADD_COLLISIONS[name]:
            spec.body(f"{side}_{body}").add_geom(type=geom_type, size=size, pos=pos, group=3)
        for body in NO_COLLISION[name]:
            for geom in spec.body(f"{side}_{body}").geoms:
                geom.contype = geom.conaffinity = 0
    return spec
