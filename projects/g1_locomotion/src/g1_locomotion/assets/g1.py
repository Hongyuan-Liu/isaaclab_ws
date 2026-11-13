"""G1 29DOF资产配置：模型路径、预期关节名称、初态和PD执行器参数。"""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg


# 根据本文件所在位置找到模型，从其他目录启动程序也能找到它。
MODEL_DIR = Path(__file__).resolve().parent / "data/g1_29dof"
MODEL_PATH = MODEL_DIR / "g1_29dof_rev_1_0.usd"

FEET_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]  # 左右脚的连杆名；步态、滑动等奖励按它选择脚部刚体。

# 用于检查模型是否包含这29个关节：左右腿各6个、腰3个、左右臂各7个。
# 读取关节数据时，每一列对应哪个关节，要看robot.joint_names的实际顺序。
JOINT_NAMES = (
    [
        f"{side}_{name}_joint"
        for side in ("left", "right")
        for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [
        f"{side}_{name}_joint"
        for side in ("left", "right")
        for name in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
)


# 官方ArticulationCfg配置关节机器人：怎样加载、从什么姿态开始，以及关节怎样响应控制目标。
G1_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",  # 在各并行环境下创建名为Robot的场景节点。

    # 官方UsdFileCfg指定USD模型文件，并配置加载时要覆盖的物理属性。
    spawn=UsdFileCfg(
        usd_path=str(MODEL_PATH),       # 从这个USD文件加载模型。
        fix_root_link=False,            # 控制是否固定根部：False允许整体移动，True将根部固定在世界中。
        activate_contact_sensors=True,  # 允许接触传感器读取机器人与其他物体的接触力。

        # 各刚体的物理属性：重力、阻尼和速度限制。
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,           # 控制是否禁用重力：False受重力影响，True不受重力影响。
            # 程序施加的外力，在当前物理步用完后，要不要继续保留到下一步：False不保留，True保留。
            retain_accelerations=False,
            linear_damping=0.0,              # 减缓连杆平移的阻力系数，1/s；0表示不增加这项阻力。
            angular_damping=0.0,             # 减缓连杆转动的阻力系数，1/s；0表示不增加这项阻力。
            max_linear_velocity=1000.0,      # 连杆平移速度的上限，m/s。
            max_angular_velocity=1000.0,     # 连杆转动速度的上限，deg/s。
            max_depenetration_velocity=1.0,  # 物体发生重叠时，将它们推开的最大速度，m/s。
        ),

        # 整个机器人的关节系统属性：自身碰撞和约束求解次数。
        # 对于求解器的迭代次数需要多轮计算减少误差，
        # 例如，脚接触地面时，既要避免脚陷入地面，又要满足膝盖、髋部等关节的连接要求。
        # 这些要求相互影响，一轮计算可能无法同时处理好，所以需要多轮求解。
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,       # 控制自身碰撞：True允许，False关闭；模型排除的碰撞对仍不碰撞。
                solver_position_iteration_count=8,  # 进行8轮位置约束求解，改善接触穿透、关节连接等误差。
                solver_velocity_iteration_count=4,  # 进行4轮速度约束求解，计算接触和关节约束下的速度。
            )
        ],
    ),

    soft_joint_pos_limit_factor=0.9,    # 关节位置软限位：取硬限位范围的中间90%，不自动裁剪目标角度。

    # 设置机器人开始时的位置、姿态和关节状态。
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),        # 根连杆相对环境原点的位置，m；0.8是根部高度，不是脚底高度。
        rot=(0.0, 0.0, 0.0, 1.0),   # 根连杆的朝向，四元数顺序xyzw；这里不旋转。
        joint_pos={                 # 按关节名设置初始角度(rad)；.*可匹配左右两侧的名称前缀。
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},      # 所有关节开始时都不转动，角速度为0 rad/s。
    ),

    # 官方ImplicitActuatorCfg配置由物理引擎求解的位置/速度PD驱动；joint_names_expr指定每组控制哪些关节。
    # stiffness是Kp：同样的角度误差下，值越大，拉回目标角度的力矩越大，单位N·m/rad。
    # damping是Kd：同样的速度误差下，值越大，纠正转速的力矩越大，单位N·m·s/rad。
    actuators={
        # 髋部俯仰、偏航及腰部偏航，共5个关节。
        "hip_yaw_pitch": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"],
            joint_effort_limit=88.0,    # 关节驱动力矩的最大幅值，N·m。
            joint_velocity_limit=32.0,  # 关节转动速度的上限，rad/s。
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,              # 给关节增加转动惯量，使相同力矩更难改变转速，kg·m²。
        ),

        # 髋部侧摆和膝关节，共4个关节。
        "hip_roll_knee": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_joint", ".*_knee_joint"],
            joint_effort_limit=139.0,
            joint_velocity_limit=20.0,
            stiffness={".*_hip_roll_joint": 100.0, ".*_knee_joint": 150.0},
            damping={".*_hip_roll_joint": 2.0, ".*_knee_joint": 4.0},
            armature=0.01,
        ),

        # 踝、肩、肘、腕部滚转、腰部侧倾和俯仰，共16个关节。
        "ankle_upper_body": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_ankle_.*",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            joint_effort_limit=25.0,
            joint_velocity_limit=37.0,
            stiffness=40.0,
            damping={
                ".*_shoulder_.*": 1.0,
                ".*_elbow_joint": 1.0,
                ".*_wrist_roll_joint": 1.0,
                ".*_ankle_.*": 2.0,
                "waist_.*": 5.0,
            },
            armature=0.01,
        ),

        # 腕部俯仰和偏航，共4个关节。
        "wrist_pitch_yaw": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_yaw_joint"],
            joint_effort_limit=5.0,
            joint_velocity_limit=22.0,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
