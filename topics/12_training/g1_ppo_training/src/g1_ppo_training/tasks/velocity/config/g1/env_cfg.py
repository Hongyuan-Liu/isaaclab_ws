"""环境配置入口：组合各职责配置，设置仿真时间和play模式。"""

from isaaclab_visualizers.viser import ViserVisualizerCfg

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .curriculum_cfg import CurriculumCfg
from .events_cfg import EventsCfg
from .observations_cfg import ObservationsCfg
from .rewards_cfg import RewardsCfg
from .scene_cfg import FlatSceneCfg
from .terminations_cfg import TerminationsCfg


@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: FlatSceneCfg = FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.seed = 42
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.visualizer_cfgs = ViserVisualizerCfg()
        self.ui_window_class_type = None
        self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain is not None

    def play_mode(self):
        # 保持宇树RobotPlayEnvCfg：缩小地图，并直接使用完整命令上限。
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
