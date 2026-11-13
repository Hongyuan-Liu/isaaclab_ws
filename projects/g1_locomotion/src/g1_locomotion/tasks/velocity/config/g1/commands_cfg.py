"""命令配置：机器人要跟踪的速度采样范围、重采样周期和课程上限。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


# mdp.UniformVelocityCommandCfg是Isaac Lab官方提供的配置类，
# 用于配置在给定范围内均匀随机采样目标速度的命令生成器。
# 可设置前后、侧向和转向目标速度的范围，以及多久重新采样等规则。
@configclass
class VelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    """扩展官方速度命令配置，增加本工程的速度范围上限。"""

    # 本工程新增的配置：规定目标速度范围允许扩大到的边界。
    # 速度课程会根据训练成绩，逐步扩大前后、侧向目标速度的范围。
    # UniformVelocityCommandCfg.Ranges是该官方类内部定义的范围配置类，
    # 用来保存各速度分量的上下界，每个二元组依次表示最小值、最大值。
    limit_ranges: mdp.UniformVelocityCommandCfg.Ranges = mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.5, 1.0),  # 前后目标速度的最大范围，m/s；正值向前，负值向后。
        lin_vel_y=(-0.3, 0.3),  # 左右目标速度的最大范围，m/s；正值向左，负值向右。
        ang_vel_z=(-0.2, 0.2),  # 转向目标角速度的最大范围，rad/s；正值左转，负值右转。
    )


@configclass
class CommandsCfg:
    """组织任务的命令配置：本例为每个环境中的G1生成前后、侧向和转向目标速度。

    在环境配置中通过commands = CommandsCfg()使用，框架据此创建命令生成器。
    命令给出希望机器人达到的速度；策略需要通过关节动作让实际速度接近目标。
    """

    # base_velocity是自行指定的命令项名；观测、奖励和课程通过此名称找到该命令。
    # VelocityCommandCfg继承官方速度命令配置，按下面的范围均匀随机采样目标速度。
    base_velocity = VelocityCommandCfg(
        asset_name="robot",  # 指定此速度命令对应的机器人，名称须与场景配置中的robot属性一致。

        # 每次生成目标速度时，从这两个值之间均匀随机抽取下一次重新采样的等待时间，单位为仿真秒。
        # (10.0, 10.0)表示每次固定等待10秒；若设为(8.0, 10.0)，则每次随机等待8～10秒。
        # 各环境分别采样、分别计时；环境重置时立即重新采样，不必等当前间隔结束。
        resampling_time_range=(10.0, 10.0),

        # 每次换目标速度时，每个环境有2%的概率练习原地站立：前后、左右、转向目标速度全设为0；
        # 其余98%的概率使用随机生成的运动目标。这样让策略同时练习运动和原地站立。
        # 零速度目标不会锁住机器人，策略仍需控制关节，使机器人保持平衡、不移动。
        rel_standing_envs=0.02,

        # 是否启用目标朝向控制，即根据“希望朝向哪里”与当前朝向的差，计算目标转向角速度。
        # False：直接随机生成目标转向角速度，忽略下面的rel_heading_envs；站立目标仍会将其置零。
        # True：启用后，再按rel_heading_envs的概率选择哪些环境使用目标朝向控制，并非全部自动使用。
        heading_command=False,

        # 仅在heading_command=True时生效：每个环境采用目标朝向控制的概率。
        # 每次重新采样目标速度命令时（本例每隔10秒仿真时间，或环境重置时），各环境独立选择一次：
        # 1.0表示全部使用目标朝向控制；0.5表示每个环境有50%的概率使用；0.0表示全部不使用。
        # 未选中的环境直接使用随机生成的目标转向角速度，不按目标朝向转向。
        rel_heading_envs=1.0,

        debug_vis=True,  # 控制速度箭头显示：True显示目标/实际速度箭头，False隐藏；不改变目标或实际运动。

        # ranges是从官方父类继承的字段，指定当前随机生成目标速度时使用的范围。
        # UniformVelocityCommandCfg.Ranges是官方的范围配置类；每项依次填写最小值、最大值。
        # 各环境、各速度分量独立均匀采样；下面的方向均相对机器人机体坐标系。
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1),  # 前后目标速度为-0.1～0.1 m/s；正值向前，负值向后。
            lin_vel_y=(-0.1, 0.1),  # 左右目标速度为-0.1～0.1 m/s；正值向左，负值向右。
            ang_vel_z=(-0.1, 0.1),  # 转向目标角速度为-0.1～0.1 rad/s；正值左转，负值右转。
        ),
    )
