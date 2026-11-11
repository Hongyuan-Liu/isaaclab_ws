"""同一机器人与Manager-based流程的新目标：零速度、默认姿态站立。"""

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from ...mdp.standing_rewards import default_posture_l2
from .env_cfg import G1VelocityEnvCfg


@configclass
class G1StandingEnvCfg(G1VelocityEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        command = self.commands.base_velocity
        command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
        command.limit_ranges.lin_vel_x = command.limit_ranges.lin_vel_y = command.limit_ranges.ang_vel_z = (0.0, 0.0)
        command.rel_standing_envs = 1.0
        # 站立无需交替触地相位或摆腿净空；关闭后也不调用这些项。
        self.rewards.gait = None
        self.rewards.clearance = None
        self.rewards.standing_posture = RewardTermCfg(
            func=default_posture_l2, weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.curriculum.velocity = None
        self.curriculum.terrain = None
        self.scene.terrain.terrain_generator.curriculum = False

    def play_mode(self):
        super().play_mode()
        # limit_ranges也恒零，因此父类play_mode不会恢复非零命令。
