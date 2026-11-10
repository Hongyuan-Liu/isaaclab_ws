"""完整Manager-based站立任务；环境按这些配置构造并执行各管理项。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.physics import PhysxCfg
from isaaclab_visualizers.viser import ViserVisualizerCfg

from g1_standing_training.assets.g1 import G1_CFG

from ... import mdp as standing_mdp


# 明确动作顺序，与运行时原始关节排列解耦。
LEG_JOINT_NAMES = [
    f'{side}_{joint}_joint' for side in ('left', 'right')
    for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
]


@configclass
class StandingSceneCfg(InteractiveSceneCfg):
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
        scale=0.25, use_default_offset=True,
        # 官方clip作用于变换后的rad目标，不是raw动作。
        clip={
            '.*_hip_pitch_joint': (-1.2, 1.2), '.*_hip_roll_joint': (-0.45, 0.45),
            '.*_hip_yaw_joint': (-1.0, 1.0), '.*_knee_joint': (0.05, 1.6),
            '.*_ankle_pitch_joint': (-0.6, 0.4), '.*_ankle_roll_joint': (-0.2, 0.2),
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # 拼接顺序就是策略输入契约，80维；重力项是单位方向向量。
        height = ObservationTermCfg(func=mdp.base_pos_z)
        linear_velocity = ObservationTermCfg(func=mdp.base_lin_vel)
        angular_velocity = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
        gravity = ObservationTermCfg(func=mdp.projected_gravity)
        joint_position = ObservationTermCfg(func=mdp.joint_pos_rel)
        joint_velocity = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
        previous_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    alive = RewardTermCfg(func=mdp.is_alive, weight=1.0)
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.0)
    height = RewardTermCfg(func=mdp.base_height_l2, weight=-20.0, params={'target_height': 0.8})
    horizontal_motion = RewardTermCfg(func=standing_mdp.horizontal_speed_l2, weight=-0.5)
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
    reset_robot = EventTermCfg(func=standing_mdp.reset_robot, mode='reset', params={'xy_range': 0.02})
    push = EventTermCfg(func=standing_mdp.push_robot, mode='interval', interval_range_s=(2.0, 4.0),
                        params={'max_velocity': 0.25})


@configclass
class G1StandingEnvCfg(ManagerBasedRLEnvCfg):
    scene: StandingSceneCfg = StandingSceneCfg(num_envs=4, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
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
