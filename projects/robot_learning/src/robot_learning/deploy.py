"""部署配置：把策略运行所需的参数从任务配置整理成一份字典，写成 deploy.yaml 给 sim2sim/部署程序读取。

不启动仿真即可生成：关节顺序由 G1_CFG.joint_ordering 固定，增益和默认角按正则解析到每个关节，
扫描射线坐标直接调用 Isaac Lab 的 grid_pattern 计算，避免另一端自行生成时排错顺序。
"""

import re

from isaaclab.managers import ObservationTermCfg
from isaaclab.sensors.ray_caster.patterns import grid_pattern

from robot_learning.assets.g1 import JOINT_NAMES

# 每个观测项的单帧维度；新任务增加观测项时在这里登记。
JOINT_TERMS = ("joint_pos_rel", "joint_vel_rel", "last_action")
VECTOR3_TERMS = ("base_ang_vel", "base_lin_vel", "projected_gravity", "velocity_commands")


def resolve(value, joint: str, default: float | None = None) -> float:
    """标量直接返回；{正则: 值} 字典返回第一个完整匹配该关节的值。"""
    if not isinstance(value, dict):
        return float(value)
    for pattern, v in value.items():
        if re.fullmatch(pattern, joint):
            return float(v)
    if default is None:
        raise KeyError(f"{joint} 未匹配任何正则：{list(value)}")
    return default


def actuator_of(actuators: dict, joint: str):
    groups = [a for a in actuators.values() if any(re.fullmatch(p, joint) for p in a.joint_names_expr)]
    if len(groups) != 1:
        raise ValueError(f"{joint} 应恰好属于一个执行器组，实际 {len(groups)} 个")
    return groups[0]


def observation_terms(group) -> list[tuple[str, ObservationTermCfg]]:
    return [(name, term) for name, term in vars(group).items() if isinstance(term, ObservationTermCfg)]


def term_dim(name: str, num_rays: int) -> int:
    if name in JOINT_TERMS:
        return len(JOINT_NAMES)
    if name in VECTOR3_TERMS:
        return 3
    if name == "height_scan":
        return num_rays
    raise KeyError(f"未登记观测项 {name} 的维度")


def scan_rays(scanner_cfg) -> list[list[float]]:
    starts, _ = grid_pattern(scanner_cfg.pattern_cfg, "cpu")
    return [[round(float(x), 6), round(float(y), 6)] for x, y in starts[:, :2].tolist()]


def build_deploy_config(env_cfg, task_id: str = "RobotLearning-Velocity-Rough-G1") -> dict:
    robot = env_cfg.scene.robot

    def per_joint(field: str) -> list[float]:
        return [resolve(getattr(actuator_of(robot.actuators, j), field), j) for j in JOINT_NAMES]

    scanner = env_cfg.scene.height_scanner
    rays = scan_rays(scanner)
    policy = env_cfg.observations.policy
    observations = [
        {
            "name": name,
            "dim": term_dim(name, len(rays)),
            "scale": 1.0 if term.scale is None else float(term.scale),
            "clip": None if term.clip is None else [float(c) for c in term.clip],
            "history_length": int(policy.history_length),
        }
        for name, term in observation_terms(policy)
    ]
    scan_term = dict(observation_terms(policy))["height_scan"]
    ranges = env_cfg.commands.base_velocity.limit_ranges
    return {
        "task_id": task_id,
        "robot": "g1_29dof",
        "joint_names": list(JOINT_NAMES),
        "default_joint_pos": [resolve(robot.init_state.joint_pos, j, default=0.0) for j in JOINT_NAMES],
        "action_scale": float(env_cfg.actions.joint_position.scale),
        "kp": per_joint("stiffness"),
        "kd": per_joint("damping"),
        "effort_limit": per_joint("joint_effort_limit"),
        "armature": per_joint("armature"),
        "sim_dt": float(env_cfg.sim.dt),
        "decimation": int(env_cfg.decimation),
        "observations": observations,
        "history_order": policy.history_order,
        "height_scan": {
            "body": scanner.prim_path.rsplit("/", 1)[-1],
            "offset_z": float(scanner.offset.pos[2]),
            "alignment": scanner.ray_alignment,
            "ray_xy": rays,
            "offset": float(scan_term.params.get("offset", 0.5)),
            "clip": [float(c) for c in scan_term.clip],
        },
        "command_ranges": {
            "lin_vel_x": list(ranges.lin_vel_x),
            "lin_vel_y": list(ranges.lin_vel_y),
            "ang_vel_z": list(ranges.ang_vel_z),
        },
    }


def check_against_snapshot(deploy: dict, env_snapshot: dict) -> None:
    """训练 run 的 params/env.yaml 与当前代码生成的部署配置不一致时报错，防止代码改动后导出错配参数。"""
    policy = env_snapshot["observations"]["policy"]
    scanner = env_snapshot["scene"]["height_scanner"]
    snapshot_terms = [k for k, v in policy.items() if isinstance(v, dict) and "func" in v]
    expected = {
        "observation names": ([o["name"] for o in deploy["observations"]], snapshot_terms),
        "history_length": (deploy["observations"][0]["history_length"], policy["history_length"]),
        "history_order": (deploy["history_order"], policy["history_order"]),
        "scan resolution": (
            deploy["height_scan"]["ray_xy"][1][0] - deploy["height_scan"]["ray_xy"][0][0],
            scanner["pattern_cfg"]["resolution"],
        ),
        "scan size": (_extent(deploy["height_scan"]["ray_xy"]), [float(v) for v in scanner["pattern_cfg"]["size"]]),
        "scan offset_z": (deploy["height_scan"]["offset_z"], list(scanner["offset"]["pos"])[2]),
    }
    mismatched = {k: v for k, v in expected.items() if not _same(*v)}
    if mismatched:
        raise ValueError(f"部署配置与训练快照不一致：{mismatched}")


def _extent(rays: list[list[float]]) -> list[float]:
    xs, ys = zip(*rays, strict=True)
    return [round(max(xs) - min(xs), 6), round(max(ys) - min(ys), 6)]


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < 1e-6
    return a == b
