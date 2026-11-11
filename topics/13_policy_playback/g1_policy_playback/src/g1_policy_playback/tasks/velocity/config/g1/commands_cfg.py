"""命令配置：机器人要跟踪的速度采样范围、重采样周期和课程上限。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


@configclass
class VelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    # 训练只启用线速度课程；play按宇树配置使用完整上限。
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
            lin_vel_x=(-0.1, 0.1),
            lin_vel_y=(-0.1, 0.1),
            ang_vel_z=(-0.1, 0.1),
        ),
    )
