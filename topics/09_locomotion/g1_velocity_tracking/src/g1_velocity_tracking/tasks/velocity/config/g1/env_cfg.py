"""低速前向命令跟踪任务；环境按这些配置构造并执行各管理项。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.core.velocity.mdp.rewards import feet_air_time_positive_biped
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_velocity_tracking.assets.g1 import G1_CFG

from ... import mdp as velocity_mdp


# 明确动作顺序，与运行时原始关节排列解耦。
LEG_JOINT_NAMES = [
    f'{side}_{joint}_joint' for side in ('left', 'right')
    for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
]


@configclass
class VelocitySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path='/World/Ground',
        spawn=sim_utils.GroundPlaneCfg(
            size=(20.0, 20.0),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.8, dynamic_friction=0.6),
        ),
    )
    robot: ArticulationCfg = replace(G1_CFG, prim_path='{ENV_REGEX_NS}/Robot')
    contact_forces = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/[^/]*', history_length=3,
        track_air_time=True, force_threshold=1.0, update_period=0.005,
    )
    light = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class ActionsCfg:
    leg_position = mdp.JointPositionActionCfg(
        asset_name='robot', joint_names=LEG_JOINT_NAMES, preserve_order=True,
        scale=0.25, use_default_offset=True,
        # 官方clip作用于变换后的rad目标，不是raw动作。
        clip={
            '.*_hip_pitch_joint': (-1.2, 1.2), '.*_hip_roll_joint': (-0.45, 0.45),
            '.*_hip_yaw_joint': (-1.0, 1.0), '.*_knee_joint': (0.05, 1.6),
            '.*_ankle_pitch_joint': (-0.6, 0.4), '.*_ankle_roll_joint': (-0.2, 0.2),
        },
    )


@configclass
class CommandsCfg:
    # 命令是期望机体速度，不是直接写入根速度；CommandManager负责采样和更新。
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name='robot', resampling_time_range=(3.0, 5.0),
        heading_command=False, rel_standing_envs=0.1,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 0.3), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0),
        ),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # 拼接顺序就是策略输入契约，85维；重力项是单位方向向量。
        height = ObservationTermCfg(func=mdp.base_pos_z)
        linear_velocity = ObservationTermCfg(func=mdp.base_lin_vel)
        angular_velocity = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
        gravity = ObservationTermCfg(func=mdp.projected_gravity)
        joint_position = ObservationTermCfg(func=mdp.joint_pos_rel)
        joint_velocity = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
        previous_action = ObservationTermCfg(func=mdp.last_action)
        # 追加3维速度命令和左右脚2维接触标志；原80维位置保持不变。
        command = ObservationTermCfg(func=mdp.generated_commands, params={'command_name': 'base_velocity'})
        contacts = ObservationTermCfg(func=velocity_mdp.foot_contacts, params={
            'sensor_cfg': SceneEntityCfg('contact_forces', body_names=['left_ankle_roll_link', 'right_ankle_roll_link'], preserve_order=True),
        })

        def __post_init__(self) -> None:
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.5)
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.0)
    height = RewardTermCfg(func=mdp.base_height_l2, weight=-20.0, params={'target_height': 0.8})
    # 用速度跟踪替换站立任务的水平运动惩罚，避免奖励目标互相冲突。
    linear_tracking = RewardTermCfg(func=mdp.track_lin_vel_xy_exp, weight=3.0,
                                   params={'command_name': 'base_velocity', 'std': 0.15})
    yaw_tracking = RewardTermCfg(func=mdp.track_ang_vel_z_exp, weight=1.0,
                                params={'command_name': 'base_velocity', 'std': 0.25})
    single_support = RewardTermCfg(func=feet_air_time_positive_biped, weight=1.0, params={
        'command_name': 'base_velocity', 'threshold': 0.25,
        'sensor_cfg': SceneEntityCfg('contact_forces', body_names='.*_ankle_roll_link'),
    })
    angular_motion = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.1)
    action_change = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
    failure = RewardTermCfg(func=mdp.is_terminated, weight=-10.0)


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    low_height = TerminationTermCfg(func=mdp.root_height_below_minimum, params={'minimum_height': 0.5})
    tilted = TerminationTermCfg(func=mdp.bad_orientation, params={'limit_angle': 0.7})


@configclass
class EventsCfg:
    reset_robot = EventTermCfg(func=velocity_mdp.reset_robot, mode='reset', params={'xy_range': 0.02})
    # 本章先只增加速度目标；关闭额外推扰，便于观察命令跟踪。


@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: VelocitySceneCfg = VelocitySceneCfg(num_envs=4, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self) -> None:
        self.seed = 42
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg()
        self.sim.visualizer_cfgs = ViserVisualizerCfg()  # --viz决定是否启用；端口可由官方配置覆盖。
        self.compute_final_obs = True
        self.ui_window_class_type = None
