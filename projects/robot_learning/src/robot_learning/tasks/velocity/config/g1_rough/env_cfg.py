"""环境配置：组合场景、观测、奖励、终止，并定义动作、命令、事件、课程和仿真节奏。"""

from isaaclab_visualizers.viser import ViserVisualizerCfg

from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel

from ... import mdp as task_mdp
from .observations_cfg import ObservationsCfg
from .rewards_cfg import RewardsCfg
from .scene_cfg import RoughSceneCfg
from .terminations_cfg import TerminationsCfg


@configclass
class ActionsCfg:
    # 目标关节角 = 默认关节角 + 0.25 × 策略输出。
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class VelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    # 线速度课程能扩展到的上限。
    limit_ranges: mdp.UniformVelocityCommandCfg.Ranges = mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2)
    )


@configclass
class CommandsCfg:
    base_velocity = VelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        heading_command=False,
        rel_heading_envs=1.0,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)
        ),
    )


@configclass
class EventsCfg:
    material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": False,
        },
    )
    torso_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
            "distribution": "uniform",
            "recompute_inertia": True,
            "min_mass": 1e-6,
        },
    )
    root_state = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    joint_state = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    push = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"asset_cfg": SceneEntityCfg("robot"), "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CurriculumCfg:
    terrain = CurriculumTermCfg(func=terrain_levels_vel)
    velocity = CurriculumTermCfg(
        func=task_mdp.lin_vel_cmd_levels,
        params={"command_name": "base_velocity", "reward_name": "track_linear", "threshold": 0.8, "increment": 0.1},
    )


@configclass
class G1RoughEnvCfg(ManagerBasedRLEnvCfg):
    scene: RoughSceneCfg = RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.seed = 42
        self.decimation = 4  # 物理 0.005 s，策略每 0.02 s 决策一次
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.visualizer_cfgs = [ViserVisualizerCfg()]  # 列表形式：官方 --video 只认列表
        self.ui_window_class_type = None
        self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain is not None

    def play_mode(self):
        """演示：小地图、各难度都有，命令取上限范围，显示扫描命中点。"""
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 6
        self.scene.terrain.max_init_terrain_level = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.scene.height_scanner.debug_vis = True
