"""奖励配置：选择评分函数、参数和权重，公式实现由MDP函数负责。"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.rewards import feet_slide, track_lin_vel_xy_yaw_frame_exp

from g1_policy_playback.assets.g1 import FEET_NAMES

from ... import mdp as task_mdp


def feet_sensor():
    return SceneEntityCfg("contact_forces", body_names=FEET_NAMES, preserve_order=True)


def feet_asset():
    return SceneEntityCfg("robot", body_names=FEET_NAMES, preserve_order=True)


@configclass
class RewardsCfg:
    track_linear = RewardTermCfg(
        func=track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    track_yaw = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
        },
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
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"]),
        },
    )
    waist_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*"),
        },
    )
    hip_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"]),
        },
    )
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-5.0)
    height = RewardTermCfg(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})
    gait = RewardTermCfg(
        func=task_mdp.gait_contact,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": feet_sensor(),
            "period": 0.8,
            "offsets": (0.0, 0.5),
            "stance_ratio": 0.55,
        },
    )
    sliding = RewardTermCfg(
        func=feet_slide,
        weight=-0.2,
        params={
            "sensor_cfg": feet_sensor(),
            "asset_cfg": feet_asset(),
        },
    )
    clearance = RewardTermCfg(
        func=task_mdp.swing_clearance,
        weight=1.0,
        params={
            "asset_cfg": feet_asset(),
            "target_height": 0.1,
            "std": 0.05,
            "tanh_mult": 2.0,
        },
    )
    non_foot_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*"),
        },
    )
