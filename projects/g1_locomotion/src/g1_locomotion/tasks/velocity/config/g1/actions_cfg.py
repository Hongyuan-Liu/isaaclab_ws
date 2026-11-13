"""动作配置：将29维策略输出转换为各关节的位置目标。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


@configclass
class ActionsCfg:
    """组织任务的动作配置：将策略输出转换为G1各关节的目标角度。

    在环境配置中通过actions = ActionsCfg()使用，框架据此创建动作项。
    本例每个环境有29维动作，每一维对应一个关节。
    """

    # joint_position是自行指定的动作项名。
    # mdp.JointPositionActionCfg是Isaac Lab官方的关节位置动作配置类，
    # 用于配置如何选择关节，以及如何将输入动作缩放、加偏置，转换为关节位置目标。
    # 本例将目标角度交给隐式PD执行器，由执行器驱动关节，不会直接改写实际关节角度。
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",  # 指定此动作控制的机器人，名称须与场景配置中的robot属性一致。

        # joint_names按关节名称选择控制对象；正则表达式“.*”匹配所有关节，本例共29个。
        # 默认按机器人运行时的关节顺序排列，动作各列依次对应robot.joint_names中的关节。
        joint_names=[".*"],

        # 将每一维输入动作乘以0.25，作为相对默认关节角度的变化量，单位rad。
        # 例如输入1表示增加0.25 rad，输入-1表示减少0.25 rad；此参数不限制输入只能在[-1, 1]内。
        scale=0.25,

        # True：以机器人资产初态配置中的默认关节角度作为偏置，不是使用当前实际角度。
        # 最终目标角度 = 输入动作×0.25 + 默认关节角度。
        # 例如默认角为0.3 rad、输入动作为1，则目标角为0.55 rad；输入为0时目标就是默认角。
        # False：改用offset参数指定的偏置；本例未设置offset，其默认值为0。
        use_default_offset=True,
    )
