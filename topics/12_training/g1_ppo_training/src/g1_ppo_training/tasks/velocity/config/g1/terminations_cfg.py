"""终止配置：区分回合时间截断和机器人失败条件。"""

from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass


@configclass
class TerminationsCfg:
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)
    low_height = TerminationTermCfg(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    tilt = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 0.8})
