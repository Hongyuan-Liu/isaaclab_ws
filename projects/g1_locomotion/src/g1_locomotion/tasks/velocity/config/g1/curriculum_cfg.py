"""课程配置：地形等级与线速度范围的调整规则。"""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel

from ... import mdp as task_mdp


@configclass
class CurriculumCfg:
    """组织任务的课程配置，即根据训练表现调整任务难度的规则。

    在环境配置中通过curriculum = CurriculumCfg()使用，框架在环境重置前调用指定函数。

    本类配置的课程项：
    - terrain：根据机器人距环境原点的水平距离调整地形等级，决定下一回合所在的地形块。
    - velocity：根据线速度跟踪奖励成绩，逐步扩大目标前后、侧向速度的随机取值范围。
    """

    # CurriculumTermCfg是Isaac Lab官方的单项课程配置类：
    # func指定执行哪一个课程函数，params将配置参数传给该函数。
    # 框架提供env（运行中的环境对象）和env_ids（本次要重置的环境编号），函数完成判断和配置或状态调整。
    # terrain、velocity是自行指定的课程项名，真正的调整规则由各自的func实现。

    # terrain：根据机器人距环境原点的水平距离，调整下一回合使用的地形等级。
    # 通过官方terrain_levels_vel实现，该函数判断升降级，并更新对应环境的等级和原点位置。
    # 回合超时或提前终止、需要重置时，先用机器人尚未重置的位置执行以下判断：
    # 1. 计算机器人距环境原点的水平直线距离，不累计它走过的路程。
    # 2. 距离大于地形块X方向长度的一半，请求升一级；本例地形块长8 m，即距离大于4 m。
    # 3. 如果不满足升级条件，且距离小于“当前目标水平速度大小×最大回合时长×0.5”，请求降一级。
    #    例如目标向前0.2 m/s、不侧移，最大回合时长20 s，则距离小于2 m时降级，2～4 m时保持等级。
    #    即使提前终止，仍按最大回合时长计算此阈值，不改用实际运行的回合时长。
    # 最低等级不能低于0；最高等级再次升级时，会随机分配一个已有等级。
    # 调整等级后，下一回合将机器人放到对应的地形块上。
    # 本例所有地形块都是平地，因此升级只会更换每回合开始时放置机器人的位置，不会增加地面起伏。
    terrain = CurriculumTermCfg(func=terrain_levels_vel)

    # velocity：根据线速度跟踪奖励成绩，逐步扩大目标速度的随机取值范围，让策略练习更大的速度。
    # 通过本工程的lin_vel_cmd_levels实现，该函数读取奖励成绩，判断是否扩大命令配置中的ranges。
    # 当前只扩大前后、侧向线速度范围，不调整转向角速度范围。
    # 除奖励成绩达标外，还要求训练已执行的环境step次数是最大回合步数的整数倍。
    # 本例每步推进0.02秒、最大回合20秒，即只在第1000、2000……步发生重置时允许扩大。
    velocity = CurriculumTermCfg(
        func=task_mdp.lin_vel_cmd_levels,
        params={
            "command_name": "base_velocity",  # 要扩大范围的命令项，对应CommandsCfg.base_velocity。
            "reward_name": "track_linear",    # 用于评价实际水平线速度与目标速度的接近程度，对应RewardsCfg.track_linear。

            # 读取本次要重置的每个环境在这一回合中获得的track_linear累计奖励，
            # 再对这些环境取平均。例如3个环境分别累计得到12、16、14，平均就是(12+16+14)/3=14。
            # 成绩 = 上述平均累计奖励 ÷ 最大回合时长；不是对历次回合取平均。
            # threshold=0.8表示：成绩大于track_linear奖励权重的80%时，才扩大速度范围。
            "threshold": 0.8,

            # 每次奖励成绩达标，将前后、侧向速度范围的下界减0.1、上界加0.1，单位m/s。
            # 例如(-0.1, 0.1)扩大为(-0.2, 0.2)，两端均不超过命令配置中limit_ranges规定的边界。
            "increment": 0.1,
        },
    )
