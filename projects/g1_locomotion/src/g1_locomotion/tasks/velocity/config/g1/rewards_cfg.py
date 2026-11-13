"""奖励配置：选择评分函数、参数和权重，公式实现由MDP函数负责。"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.rewards import feet_slide, track_lin_vel_xy_yaw_frame_exp

from g1_locomotion.assets.g1 import FEET_NAMES

from ... import mdp as task_mdp


def feet_sensor():
    """指定从contact_forces接触传感器中读取左右脚的数据。

    SceneEntityCfg是官方的对象选择配置类；body_names用assets/g1.py中的FEET_NAMES指定脚部刚体。
    preserve_order控制是否保持名称列表的顺序：True保持左脚、右脚顺序，False使用传感器内的匹配顺序。
    """
    return SceneEntityCfg("contact_forces", body_names=FEET_NAMES, preserve_order=True)


def feet_asset():
    """指定从robot机器人中读取左右脚刚体的位置、速度，顺序与feet_sensor一致。

    两者的数据来源不同：feet_sensor读取接触传感器，feet_asset读取机器人状态。
    每次返回新配置，避免各奖励项共用同一个会被框架更新索引的配置对象。
    """
    return SceneEntityCfg("robot", body_names=FEET_NAMES, preserve_order=True)


@configclass
class RewardsCfg:
    """配置训练中如何评价机器人的行为，在环境配置中通过rewards = RewardsCfg()使用。

    本类配置的奖励项：
    - track_linear、track_yaw：鼓励跟踪目标水平线速度和转向角速度。
    - alive：鼓励保持运行，未触发任务终止时给分。
    - vertical_velocity、angular_velocity：抑制机体上下运动及绕前后、左右轴的晃动。
    - joint_velocity、joint_acceleration：抑制过大的关节角速度和角加速度。
    - action_change：抑制相邻两次策略动作的突变。
    - joint_limits：惩罚关节角度超过软限位的部分。
    - power：抑制关节机械功率绝对值之和。
    - arm_posture、waist_posture、hip_posture：抑制指定关节偏离默认姿态。
    - upright、height：鼓励机体保持直立，并接近目标根部高度。
    - gait：鼓励左右脚按指定步态相位接触、离开地面。
    - sliding：抑制接触地面时的脚部水平滑动。
    - clearance：通过脚部高度误差和水平速度评价抬脚动作。
    - non_foot_contacts：惩罚指定非脚部刚体出现过大接触力。

    框架每个环境步调用各项函数，分别计算每个环境的奖励：
    每步总奖励 = 各项（函数返回值×weight）之和 × 环境步长；本例环境步长为0.02秒。
    本例各函数返回非负值，因此正权重用于奖励，负权重用于惩罚；权重为0时跳过该项。
    """

    # RewardTermCfg是Isaac Lab官方的单项奖励配置类：
    # func指定计算函数，weight指定该项在总奖励中的权重，params提供函数使用的参数。
    # 函数读取命令、机器人或传感器数据，返回每个环境的原始分数，形状为(N,)，N为环境数。
    # 本文件mdp中的函数和直接导入的两个函数由官方提供，task_mdp中的三个函数由本工程实现。
    # 未指定asset_cfg的机器人状态奖励默认读取场景中的robot；默认角度来自assets/g1.py的初态配置。

    # track_linear：鼓励实际前后、侧向速度接近目标速度。
    # 官方track_lin_vel_xy_yaw_frame_exp把实际速度转换到只跟随机器人偏航、保持Z轴竖直的坐标系，
    # 再计算两个水平分量的误差平方和error，返回exp(-error/std²)；完全一致时为1，误差越大越接近0。
    track_linear = RewardTermCfg(
        func=track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={
            "command_name": "base_velocity",        # 从此命令项读取目标前后、侧向速度，对应CommandsCfg.base_velocity。
            "std": 0.5,                             # 误差容忍尺度，m/s；越小则同样速度误差下得分越低，不是给速度加噪声。
            "asset_cfg": SceneEntityCfg("robot"),   # 指定从robot机器人读取实际速度和姿态。
        },
    )

    # track_yaw：鼓励实际转向角速度接近目标转向角速度。
    # 官方track_ang_vel_z_exp比较目标值与机体坐标系Z轴角速度，返回exp(-(目标-实际)²/std²)。
    track_yaw = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
        params={
            "command_name": "base_velocity",  # 读取该命令的第三个分量，即目标转向角速度。
            "std": 0.5,                       # 转向角速度误差的容忍尺度，rad/s；越小则对误差越敏感。
        },
    )

    # alive：鼓励保持运行。官方is_alive在未触发任务终止时返回1，触发时返回0；单纯超时不使该项变为0。
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.15)

    # vertical_velocity：抑制机体上下运动。官方lin_vel_z_l2返回机体坐标系Z轴线速度的平方。
    vertical_velocity = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0)

    # angular_velocity：抑制机体侧倾、俯仰方向的晃动。官方ang_vel_xy_l2返回机体X、Y轴角速度的平方和。
    angular_velocity = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # joint_velocity：抑制关节转动过快。官方joint_vel_l2返回全部29个关节角速度(rad/s)的平方和。
    joint_velocity = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.001)

    # joint_acceleration：抑制关节速度突变。官方joint_acc_l2返回全部关节角加速度(rad/s²)的平方和。
    joint_acceleration = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)

    # action_change：鼓励相邻动作平滑。官方action_rate_l2返回“本次输入动作-上次输入动作”的平方和，不除以时间。
    action_change = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05)

    # joint_limits：抑制关节角度超出软限位。官方joint_pos_limits累计各关节超出上下界的角度(rad)，范围内记0。
    joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0)

    # power：抑制过大的关节机械功率。本工程joint_power返回各关节|力矩×角速度|之和，单位W。
    # 力矩读取执行器的applied_effort；本例隐式PD提供的是估算力矩，不是物理引擎精确测得的关节力矩。
    power = RewardTermCfg(func=task_mdp.joint_power, weight=-2e-5, params={"asset_cfg": SceneEntityCfg("robot")})

    # arm_posture：鼓励双臂接近默认姿态。官方joint_deviation_l1累计指定关节|实际角度-默认角度|，单位rad。
    arm_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            # 指定本项评价robot的肩、肘、腕关节；列表中的正则表达式匹配左右两侧对应关节名。
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"]),
        },
    )

    # waist_posture：鼓励腰部接近默认姿态，同样用官方joint_deviation_l1计算角度偏差绝对值之和。
    waist_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*"),  # 本项只评价名称以waist_开头的腰部关节。
        },
    )

    # hip_posture：抑制髋部侧摆、扭转关节偏离默认角度，用官方joint_deviation_l1计算偏差。
    hip_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={
            # 指定本项只评价左右髋部的roll、yaw关节，不包含负责前后摆腿的hip_pitch关节。
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"]),
        },
    )

    # upright：鼓励机体保持直立。官方flat_orientation_l2返回机体坐标系重力单位方向X、Y分量的平方和。
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-5.0)

    # height：鼓励根部保持目标高度。官方base_height_l2返回(根部世界Z坐标-目标高度)²。
    # target_height=0.78表示目标根部世界高度为0.78 m；本例地面Z=0，未使用高度传感器修正目标。
    height = RewardTermCfg(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})

    # gait：鼓励双脚按左右交替的节奏接触、离开地面，由本工程gait_contact计算。
    # 每只脚的实际接触状态与期望支撑状态一致得1分，两脚合计0～2分。
    # 仅当base_velocity三个分量的数值范数大于0.1时给分；零速度站立命令下该项为0。
    gait = RewardTermCfg(
        func=task_mdp.gait_contact,
        weight=0.5,
        params={
            "command_name": "base_velocity",  # 通过目标速度命令判断当前是否需要运动。
            "sensor_cfg": feet_sensor(),      # 从接触传感器读取左右脚当前是否接触地面。
            "period": 0.8,                    # 一个完整步态周期为0.8秒仿真时间，从当前回合开始计时。
            "offsets": (0.0, 0.5),            # 左、右脚相位偏移，占周期的比例；0.5表示右脚与左脚相差半个周期。
            "stance_ratio": 0.55,             # 每只脚在周期前55%的相位期望接触地面，其余45%期望离地。
        },
    )

    # sliding：抑制脚部接触时的水平滑动，由官方feet_slide计算。
    # 传感器历史中该脚最大法向接触合力大于1 N时，累计该脚刚体的世界水平速度大小(m/s)。
    sliding = RewardTermCfg(
        func=feet_slide,
        weight=-0.2,
        params={
            "sensor_cfg": feet_sensor(),  # 从接触传感器判断左右脚是否存在接触。
            "asset_cfg": feet_asset(),    # 从机器人读取同样左右脚的实际水平速度。
        },
    )

    # clearance：鼓励运动中的脚部接近目标高度，由本工程swing_clearance计算。
    # 原始分数 = exp(-双脚[(脚部世界高度-目标高度)²×tanh(tanh_mult×脚部水平速度)]之和/std)。
    # tanh将非负的速度输入压到0～1之间，用作高度误差的权重。
    # 水平速度越大，高度误差的影响越明显；双脚水平速度都为0时原始分数为1。
    # 本项没有按接触状态筛选腾空脚，也没有按运动命令开关；脚部高度是刚体原点高度，不是脚底间隙。
    clearance = RewardTermCfg(
        func=task_mdp.swing_clearance,
        weight=1.0,
        params={
            "asset_cfg": feet_asset(),  # 指定从robot读取左右脚刚体的世界位置和水平速度。
            "target_height": 0.1,       # 脚部刚体原点的目标世界高度，m；本例地面Z=0。
            "std": 0.05,                # 高度误差平方和的容忍尺度，单位m²；此公式直接除以std，不是std²。
            "tanh_mult": 2.0,           # 水平速度乘此系数后送入tanh；系数越大，同样速度下高度误差的权重越接近1。
        },
    )

    # non_foot_contacts：抑制非预期身体部位的接触，由官方undesired_contacts计算。
    # 对每个指定刚体检查传感器历史中的最大法向接触合力，超过threshold就计1次，返回满足条件的刚体数。
    non_foot_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,  # 接触力大小的判断阈值，N；大于1 N时才计入惩罚。
            # 指定从contact_forces传感器读取刚体；正则表达式排除名称中含ankle的所有刚体。
            # 因此本项排除的是所有踝部刚体，不仅是FEET_NAMES中的左右脚。
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*"),
        },
    )
