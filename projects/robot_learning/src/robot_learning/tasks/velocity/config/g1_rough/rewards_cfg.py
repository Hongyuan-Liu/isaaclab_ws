"""奖励：宇树平地奖励集，身高与抬脚改为相对地面，新增单脚腾空时间奖励和撑地脚放平惩罚。"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.rewards import (
    feet_air_time_positive_biped,
    feet_slide,
    track_lin_vel_xy_yaw_frame_exp,
)

from robot_learning.assets.g1 import FEET_NAMES

from ... import mdp as task_mdp


def feet_contacts():
    return SceneEntityCfg("contact_forces", body_names=FEET_NAMES, preserve_order=True)


def feet_bodies():
    return SceneEntityCfg("robot", body_names=FEET_NAMES, preserve_order=True)


def joints(names):
    return SceneEntityCfg("robot", joint_names=names)


@configclass
class RewardsCfg:
    track_linear = RewardTermCfg(
        func=track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    track_yaw = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.5}
    )
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.15)

    vertical_velocity = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0)
    angular_velocity = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_velocity = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acceleration = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_change = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05)
    joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0)
    power = RewardTermCfg(func=task_mdp.joint_power, weight=-2e-5, params={"asset_cfg": SceneEntityCfg("robot")})

    arm_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": joints([".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"])},
    )
    waist_posture = RewardTermCfg(func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": joints("waist_.*")})
    hip_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": joints([".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-5.0)
    # 传入扫描器后，目标高度 = 0.78 m + 扫描命中点平均高度，即相对脚下地面的高度。
    height = RewardTermCfg(
        func=mdp.base_height_l2,
        weight=-10.0,
        params={"target_height": 0.78, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )

    gait = RewardTermCfg(
        func=task_mdp.gait_contact,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": feet_contacts(),
            "period": 0.8,
            "offsets": (0.0, 0.5),
            "stance_ratio": 0.55,
        },
    )
    feet_air_time = RewardTermCfg(
        func=feet_air_time_positive_biped,
        weight=0.5,
        params={"command_name": "base_velocity", "threshold": 0.5, "sensor_cfg": feet_contacts()},
    )
    sliding = RewardTermCfg(
        func=feet_slide, weight=-0.2, params={"sensor_cfg": feet_contacts(), "asset_cfg": feet_bodies()}
    )
    clearance = RewardTermCfg(
        func=task_mdp.swing_clearance,
        weight=1.0,
        params={
            "asset_cfg": feet_bodies(),
            "target_height": 0.15,  # 踝触地时离地约 4.4 cm，0.15 m 即抬脚约 10 cm，跨过粗糙地面的起伏
            "std": 0.05,
            "tanh_mult": 2.0,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    # 撑地脚放平：踩在粗糙地面格子边缘时脚掌歪斜、随后失衡，是粗糙地面上最主要的摔法（问题与修复记录第 17、18 条）。
    stance_foot_flat = RewardTermCfg(
        func=task_mdp.stance_foot_tilt,
        weight=-2.0,
        params={"sensor_cfg": feet_contacts(), "asset_cfg": feet_bodies(), "threshold": 1.0},
    )
    non_foot_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*")},
    )
