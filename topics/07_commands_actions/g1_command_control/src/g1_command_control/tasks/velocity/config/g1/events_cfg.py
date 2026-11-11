"""确定性回合重置；物理随机化和推扰在专题10加入。"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


@configclass
class EventsCfg:
    root_state = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "pose_range": {}, "velocity_range": {}},
    )
    joint_state = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "position_range": (1.0, 1.0), "velocity_range": (1.0, 1.0)},
    )
