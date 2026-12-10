"""各机器人的 MuJoCo 模型；名字与 deploy.yaml 的 robot 字段一致。"""

from pathlib import Path

ROBOTS = {"g1_29dof": Path(__file__).resolve().parent / "g1" / "g1_29dof_rev_1_0.xml"}


def robot_xml(name: str) -> Path:
    return ROBOTS[name]
