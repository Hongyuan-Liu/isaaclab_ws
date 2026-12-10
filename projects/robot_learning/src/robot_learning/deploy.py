"""部署配置：把策略运行所需的参数从任务配置整理成一份字典，写成 deploy.yaml 给 sim2sim/部署程序读取。

不启动仿真即可生成：关节顺序由 G1_CFG.joint_ordering 固定，增益和默认角按正则解析到每个关节，
扫描射线坐标直接调用 Isaac Lab 的 grid_pattern 计算，避免另一端自行生成时排错顺序。
"""

import re

from isaaclab.managers import ObservationTermCfg
from isaaclab.sensors.ray_caster.patterns import grid_pattern
from isaaclab.utils.dict import class_to_dict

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
    # 命令范围取训练能到达的：线速度课程把 vx、vy 放宽到 limit_ranges，偏航不在课程里，始终是初始 ranges。
    command = env_cfg.commands.base_velocity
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
            "lin_vel_x": list(command.limit_ranges.lin_vel_x),
            "lin_vel_y": list(command.limit_ranges.lin_vel_y),
            "ang_vel_z": list(command.ranges.ang_vel_z),
        },
    }


# 决定策略输入输出含义的配置子树：训练后其中任何一项改动，都意味着导出的部署参数不再是训练时的。
DEPLOY_RELEVANT = (
    "observations.policy",
    "actions.joint_position",
    "scene.robot.actuators",
    "scene.robot.init_state.joint_pos",
    "scene.robot.joint_ordering",
    "scene.height_scanner",
    "commands.base_velocity.ranges",
    "commands.base_velocity.limit_ranges",
    "sim.dt",
    "decimation",
)
IGNORED_KEYS = {"noise", "debug_vis", "visualizer_cfg"}  # 只影响训练或显示
ENV_NAMESPACE = re.compile(r"^/World/envs/env_\[\^/\]\+")  # 快照里 {ENV_REGEX_NS} 已被展开成这个形式


def check_against_snapshot(env_cfg, env_snapshot: dict) -> None:
    """当前任务配置与训练 run 的 params/env.yaml 在 DEPLOY_RELEVANT 子树上逐项比较，不一致时列出路径并报错。"""
    current = class_to_dict(env_cfg)
    mismatched = []
    for path in DEPLOY_RELEVANT:
        mismatched += _diff(_get(current, path), _get(env_snapshot, path), path)
    if mismatched:
        raise ValueError("部署配置与训练快照不一致（训练后改过配置？）：" + "; ".join(mismatched))


def _get(tree: dict, path: str):
    for key in path.split("."):
        tree = tree[key]
    return tree


def _diff(a, b, path: str) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = (set(a) | set(b)) - IGNORED_KEYS
        return [d for k in sorted(keys) for d in _diff(a.get(k), b.get(k), f"{path}.{k}")]
    if isinstance(a, list | tuple) and isinstance(b, list | tuple) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _diff(x, y, f"{path}[{i}]")]
    if isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
        return [] if abs(a - b) < 1e-9 else [f"{path}: {b} -> {a}"]
    if isinstance(b, str):
        b = ENV_NAMESPACE.sub("{ENV_REGEX_NS}", b)
    return [] if a == b else [f"{path}: {b} -> {a}"]
