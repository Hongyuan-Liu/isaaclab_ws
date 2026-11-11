"""本章只保留20秒时间截断；失败判据在专题09展开。"""

from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass


@configclass
class TerminationsCfg:
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)
