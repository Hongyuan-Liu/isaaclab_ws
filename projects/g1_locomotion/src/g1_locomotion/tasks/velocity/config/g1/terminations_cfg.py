"""终止配置：区分回合时间截断和机器人失败条件。"""

from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass


@configclass
class TerminationsCfg:
    """配置每个环境何时结束当前回合，在环境配置中通过terminations = TerminationsCfg()使用。

    本类配置的终止项：
    - timeout：达到最大回合时长时结束，属于时间限制截断。
    - low_height：机器人根部高度低于0.2 m时，判定失败并结束回合。
    - tilt：机器人整体倾斜角大于0.8 rad时，判定失败并结束回合。

    框架在每个环境步检查这些条件，任意一项满足就结束对应环境的回合，并自动重置该环境。
    各环境独立判断；某个环境回合结束，不会让其他环境同时结束。
    """

    # TerminationTermCfg是Isaac Lab官方的单项终止配置类：func指定判断函数。
    # 本例params用于指定判断阈值，如最低根部高度minimum_height、最大倾斜角limit_angle。
    # 下方mdp中的三个判断函数均由官方提供，各自返回每个环境是否满足条件的布尔值，形状为(N,)。
    # timeout、low_height和tilt是自行指定的终止项名；N为并行环境数量。

    # timeout：限制每回合的最大仿真时长，避免一个回合无限运行。
    # 官方mdp.time_out判断已执行的回合步数是否达到最大回合步数；本例由env_cfg.py中的20秒换算而来。
    timeout = TerminationTermCfg(
        func=mdp.time_out,
        # 控制此项触发后是否归为时间限制截断：True记为truncated，False记为任务终止terminated。
        # 此参数只决定结束类型，不设置时长，也不负责检查时间；是否超时由上面的func判断。
        time_out=True,
    )

    # low_height：根部过低时结束回合，用于识别机器人倒下或严重下坠。
    # 官方root_height_below_minimum读取robot根部位置的世界Z坐标，与最低高度比较。
    # 这里不是脚底高度，也不是根部到当地地面的距离；本例地面位于世界Z=0处。
    low_height = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2},  # 允许的最低根部世界高度，m；低于0.2 m时触发，等于时不触发。
    )

    # tilt：整体倾斜过大时结束回合，用于识别失去直立姿态。
    # 官方bad_orientation利用机体坐标系中的重力方向计算机体Z轴偏离世界竖直向上的夹角。
    # 判断的是整体倾斜程度，不是分别限制侧倾角、俯仰角，也不限制绕竖直方向的转向角。
    tilt = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.8},  # 允许的最大倾斜角，rad；约45.8°，大于此值时触发，等于时不触发。
    )
    # low_height和tilt未设置time_out，沿用官方默认False，因此触发时记为任务终止。
