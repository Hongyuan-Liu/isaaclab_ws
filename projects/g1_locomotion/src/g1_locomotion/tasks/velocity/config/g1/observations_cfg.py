"""观测配置：actor/critic输入、噪声、缩放和五步历史。"""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg


def joint_selection():
    """为当前观测项指定读取对象：场景中的robot机器人，默认读取全部关节。

    SceneEntityCfg是官方的场景对象选择配置类，此处通过asset_cfg参数传给观测函数。
    每次返回一个新配置，避免多个观测项共用同一个对象；框架解析关节名称时会更新配置中的索引。
    """
    return SceneEntityCfg("robot")


# ObservationGroupCfg是官方观测组配置类，用于组织一组观测，并配置拼接、历史帧和噪声开关。
# ObservationTermCfg是官方单项观测配置类，指定读取函数func、函数参数params，以及缩放和噪声规则。
# UniformNoiseCfg是官方均匀随机噪声配置类，默认向每个观测分量加上n_min～n_max之间的随机值。
# 本例处理顺序为：调用func读取观测 → 加噪声（若启用）→ 乘scale → 保存历史并拼接。
# 噪声和缩放只影响提供给网络的观测，不修改机器人实际状态；未设置scale时不缩放。
# 下方mdp中的观测函数均由Isaac Lab官方提供，未另行指定asset_cfg的状态读取函数默认读取robot。
@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    """配置策略网络的输入，帮助策略根据机器人状态和运动目标选择关节动作。

    单帧包含机体角速度3维、重力方向3维、目标速度3维、关节角度差29维、
    关节角速度差29维、上次输入动作29维，共96维；叠加5帧后每个环境为480维。
    """

    # base_ang_vel：读取机体坐标系下绕X、Y、Z轴的实际角速度，让策略感知机器人怎样转动。
    base_ang_vel = ObservationTermCfg(
        func=mdp.base_ang_vel,
        scale=0.2,  # 加噪声后的三个角速度分量都乘0.2，减小输入数值的幅度。
        noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),  # 缩放前各分量随机加-0.2～0.2 rad/s。
    )

    # projected_gravity：读取重力单位方向在机体坐标系中的XYZ分量，无单位，用于判断机器人是否倾斜。
    # 直立时通常接近(0, 0, -1)；不是大小为9.81 m/s²的重力加速度。
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))

    # velocity_commands：读取命令管理器中base_velocity当前生成的目标，让策略知道希望怎样运动。
    # 三个分量依次为机体前后速度(m/s)、侧向速度(m/s)、转向角速度(rad/s)；此项不加噪声。
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    # joint_pos_rel：读取29个关节的“实际角度-默认角度”，单位rad，让策略知道当前姿态偏离默认姿态多少。
    # 默认角度来自assets/g1.py的初态配置，不是上一时刻角度，也不是当前控制目标。
    joint_pos_rel = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": joint_selection()},  # 指定此观测读取robot的全部关节，按机器人运行时的关节顺序排列。
        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),  # 每个关节角度差随机加-0.01～0.01 rad。
    )

    # joint_vel_rel：读取29个关节的“实际角速度-默认角速度”，单位rad/s，让策略感知关节运动。
    # 本例默认关节角速度为0，因此缩放、加噪声前的数值就是实际关节角速度。
    joint_vel_rel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": joint_selection()},
        scale=0.05,  # 最终观测值 =（角速度差 + 随机噪声）×0.05。
        noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5),  # 缩放前各关节随机加-1.5～1.5 rad/s。
    )

    # last_action：读取上次提交给环境的29维输入动作，帮助策略结合之前的控制选择下一步动作。
    # 计算下一次决策的观测时，这里读取刚执行过的输入动作，尚未乘以0.25、加上默认关节角度。
    # 本例未裁剪策略输出，因此该输入就是策略输出；环境重置时清零。
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        """配置对象创建后，统一设置本组观测的历史帧、排列方式及噪声开关。"""
        # 每项保留最近5帧，包含当前帧和之前4帧；重置后的首帧会填满历史。
        self.history_length = 5

        # history_order控制历史帧的排列：term把同一观测项的5帧放在一起，再拼接下一项；time按整帧排列。
        # 当前采用term，各项内部按从旧到新的顺序排列；历史默认展平，输出形状为(N, 480)，N为环境数。
        self.history_order = "term"

        # 控制是否拼接本组的观测项：True输出一个张量，False按观测项名称返回字典。
        self.concatenate_terms = True

        # 控制是否应用各项noise：True启用已配置的噪声，False全部禁用；未配置noise的项始终不加噪声。
        self.enable_corruption = True


@configclass
class CriticObservationsCfg(ObservationGroupCfg):
    """配置价值网络的输入，用于训练时估计未来累计奖励。

    相比策略观测，额外读取3维机体线速度，且不加观测噪声；其余观测项和缩放系数保持一致。
    单帧99维，5帧共495维。策略演示时，选择动作只需要policy组。
    """

    # base_lin_vel：读取机体坐标系下沿X、Y、Z轴的实际线速度，单位m/s，帮助价值网络评价运动状态。
    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)

    # base_ang_vel：读取机体三轴角速度(rad/s)，各分量乘0.2，不加噪声。
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)

    # projected_gravity：读取机体坐标系下的重力单位方向，用于判断倾斜状态。
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)

    # velocity_commands：读取base_velocity中的前后、侧向和转向目标速度，不是机器人的实际速度。
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    # joint_pos_rel：读取29个关节的“实际角度-默认角度”，单位rad。
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": joint_selection()})

    # joint_vel_rel：读取29个关节的“实际角速度-默认角速度”(rad/s)，各分量乘0.05。
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": joint_selection()}, scale=0.05)

    # last_action：与policy组相同，读取刚执行过的29维输入动作，缩放和加偏置前的值；重置时清零。
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        """设置价值网络观测的历史排列，并关闭观测噪声。"""
        self.history_length = 5             # 包含当前帧在内的最近5帧，与policy组相同。
        self.history_order = "term"         # 按观测项拼接历史，各项内部从旧到新排列。
        self.concatenate_terms = True       # 控制是否拼接观测项：True输出(N, 495)张量，False返回各项组成的字典。
        self.enable_corruption = False      # 控制是否添加观测噪声：False禁用，True启用各项配置的noise。


@configclass
class ObservationsCfg:
    """组织任务的观测配置，在环境配置中通过observations = ObservationsCfg()使用。

    policy组为策略网络提供选择动作所需的输入，critic组为价值网络提供评价状态所需的输入。
    本工程PPO配置通过obs_groups把actor映射到policy、critic映射到critic；组名与该映射保持一致。
    框架在计算观测时，调用各项func读取数据，再按本文件的配置处理并返回各组观测。
    """

    policy: PolicyObservationsCfg = PolicyObservationsCfg()
    critic: CriticObservationsCfg = CriticObservationsCfg()
