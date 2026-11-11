"""动作配置：将29维策略输出转换为各关节的位置目标。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


@configclass
class ActionsCfg:
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],  # 与宇树训练一致，采用默认仿真关节顺序。
        scale=0.25,
        use_default_offset=True,
    )
