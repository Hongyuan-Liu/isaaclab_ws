"""同源本地G1的浮动基座配置；姿态与PD参考Unitree同模型配置。"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from . import G1_VELOCITY_TRACKING_ASSETS_DIR


G1_CFG = ArticulationCfg(
    prim_path='{ENV_REGEX_NS}/Robot',
    spawn=UsdFileCfg(
        usd_path=str(G1_VELOCITY_TRACKING_ASSETS_DIR / 'g1_29dof/g1_29dof_rev_1_0.usd'),
        fix_root_link=False,
        activate_contact_sensors=True,  # 为刚体启用接触报告，供脚部接触传感器读取。
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=[PhysxArticulationCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        )],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8), rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={
            '.*_hip_pitch_joint': -0.1, '.*_knee_joint': 0.3, '.*_ankle_pitch_joint': -0.2,
            '.*_shoulder_pitch_joint': 0.3, 'left_shoulder_roll_joint': 0.25, 'right_shoulder_roll_joint': -0.25,
            '.*_elbow_joint': 0.97, 'left_wrist_roll_joint': 0.15, 'right_wrist_roll_joint': -0.15,
        },
        joint_vel={'.*': 0.0},
    ),
    actuators={
        'all_joints': ImplicitActuatorCfg(
            joint_names_expr=['.*'],
            stiffness={
                '.*_hip_.*': 100.0, '.*_knee_joint': 150.0, '.*_ankle_.*': 40.0,
                'waist_.*': 100.0, '.*_shoulder_.*': 40.0, '.*_elbow_joint': 40.0, '.*_wrist_.*': 40.0,
            },
            damping={
                '.*_hip_.*': 2.0, '.*_knee_joint': 4.0, '.*_ankle_.*': 2.0,
                'waist_.*': 5.0, '.*_shoulder_.*': 1.0, '.*_elbow_joint': 1.0, '.*_wrist_.*': 1.0,
            },
            armature=0.01,
            # 力矩和速度上限未覆盖，沿用当前USD，不宣称是实机标定参数。
        ),
    },
)
