"""奖励配置：选择评分函数、参数和权重，公式实现由MDP函数负责。"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.rewards import track_lin_vel_xy_yaw_frame_exp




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
