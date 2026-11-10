"""目标站立高度跟踪任务；环境按这些配置构造并执行各管理项。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_height_tracking.assets.g1 import G1_CFG

from ... import mdp as height_mdp
from ...height_command import HeightCommandCfg


# 明确动作顺序，与运行时原始关节排列解耦。
LEG_JOINT_NAMES = [
    f'{side}_{joint}_joint' for side in ('left', 'right')
    for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
]


@configclass
class HeightSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path='/World/Ground',
        spawn=sim_utils.GroundPlaneCfg(
            size=(20.0, 20.0),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.8, dynamic_friction=0.6),
        ),
    )
    robot: ArticulationCfg = replace(G1_CFG, prim_path='{ENV_REGEX_NS}/Robot')
    light = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class ActionsCfg:
    leg_position = mdp.JointPositionActionCfg(
        asset_name='robot', joint_names=LEG_JOINT_NAMES, preserve_order=True,
        scale=0.75, use_default_offset=True,  # raw±1先变成默认角度±0.75rad，允许屈膝。
        # 官方clip作用于变换后的rad目标，不是raw动作。
        clip={
            '.*_hip_pitch_joint': (-1.2, 1.2), '.*_hip_roll_joint': (-0.45, 0.45),
            '.*_hip_yaw_joint': (-1.0, 1.0), '.*_knee_joint': (0.05, 1.6),
            '.*_ankle_pitch_joint': (-0.6, 0.4), '.*_ankle_roll_joint': (-0.2, 0.2),
        },
    )


@configclass
class CommandsCfg:
    # 目标描述希望达到的高度，不是根位置写入操作。
    base_height: HeightCommandCfg = HeightCommandCfg()



@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # 拼接顺序就是策略输入契约，81维；重力项是单位方向向量。
        height = ObservationTermCfg(func=mdp.base_pos_z)
        linear_velocity = ObservationTermCfg(func=mdp.base_lin_vel)
        angular_velocity = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
        gravity = ObservationTermCfg(func=mdp.projected_gravity)
        joint_position = ObservationTermCfg(func=mdp.joint_pos_rel)
        joint_velocity = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
        previous_action = ObservationTermCfg(func=mdp.last_action)
        # 80维本体状态后追加1维目标高度；省略它，策略就不知道应蹲到多低。
        command = ObservationTermCfg(func=mdp.generated_commands, params={'command_name': 'base_height'})

        def __post_init__(self) -> None:
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.5)
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-3.0)
    # 误差尺度0.04m：误差4cm时分数exp(-1)，不是高斯采样噪声。
    height_tracking = RewardTermCfg(func=height_mdp.track_height_exp, weight=3.0,
                                   params={'command_name': 'base_height', 'std': 0.04})
    horizontal_motion = RewardTermCfg(func=height_mdp.horizontal_speed_l2, weight=-1.0)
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
    reset_robot = EventTermCfg(func=height_mdp.reset_robot, mode='reset', params={'xy_range': 0.02})
    # 本章只增加高度目标，先在无额外推扰的平地验证需求。


@configclass
class G1HeightEnvCfg(ManagerBasedRLEnvCfg):
    scene: HeightSceneCfg = HeightSceneCfg(num_envs=4, env_spacing=2.0)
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
