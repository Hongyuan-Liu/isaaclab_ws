"""本工程自定义的奖励计算函数，由rewards_cfg.py选择并配置权重、参数。

- joint_power：计算关节机械功率绝对值之和，用于功率惩罚。
- gait_contact：评价左右脚的实际接触是否符合指定步态节奏。
- swing_clearance：根据双脚高度误差和水平速度评价抬脚动作。
- phase_contact_score、clearance_score：分别计算步态分数和抬脚分数的辅助函数。
- moving_command：根据目标速度命令判断当前是否需要运动，供步态奖励使用。

奖励函数返回每个环境的原始分数，不在这里乘奖励权重或环境步长，由官方奖励管理器统一处理。
下方N表示并行环境数，双脚数据的两列依次为左脚、右脚，关节数据的J列对应asset_cfg指定的关节。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    # 仅供类型检查工具识别env的类型；运行时不导入此环境类。
    from isaaclab.envs import ManagerBasedRLEnv


def phase_contact_score(contacts, elapsed, period, offsets, stance_ratio):
    """比较双脚的实际接触状态与期望状态，返回每个环境的步态分数，形状(N,)。

    contacts：实际接触状态，形状(N, 2)，True表示该脚正在接触，False表示没有接触。
    elapsed：各环境当前回合的计时，形状(N,)，单位为仿真秒；period为一个步态周期的秒数。
    offsets：左右脚各自的相位偏移，以完整周期为1，例如(0, 0.5)表示两脚相差半个周期。
    stance_ratio：每只脚在一个周期中期望接触地面的比例，例如0.55表示前55%的相位期望接触。
    """
    # elapsed % period先取当前周期内的时间，再除以period得到0～1之间的周期进度。
    # [:, None]将(N,)变为(N, 1)，加上左右脚的两个偏移后得到(N, 2)，最后%1将相位绕回0～1。
    # elapsed.new_tensor(offsets)让偏移数据与elapsed使用相同的设备和数据类型。
    phases = ((elapsed % period / period)[:, None] + elapsed.new_tensor(offsets)) % 1.0
    # phases < stance_ratio得到每只脚是否“应该接触地面”。
    # 与实际contacts比较：应该接触且确实接触、应该离地且确实离地，均得1分；不一致得0分。
    # 转为数值后沿双脚这一维相加，每个环境得到0、1或2分。
    return ((phases < stance_ratio) == contacts).float().sum(dim=1)


def clearance_score(heights, speeds, target_height, std, tanh_mult):
    """根据双脚高度误差计算抬脚分数，脚部水平速度决定各脚误差对分数的影响。

    heights：脚部刚体原点的世界高度(m)，speeds：脚部水平速度大小(m/s)，形状均为(N, 2)。
    target_height：目标世界高度(m)；std：指数公式分母中的误差容忍尺度(m²)，本例取0.05。
    tanh_mult：水平速度送入tanh前的乘数；tanh将非负输入压到0～1之间，作为高度误差的权重。
    返回形状(N,)的分数，范围0～1，越接近1越好。
    """
    # 每只脚先计算“当前高度-目标高度”的平方，再乘速度权重。
    # 脚水平移动越快，同样高度误差对得分的影响越大；水平速度为0时，该脚的误差不影响得分。
    weighted_error = (heights - target_height).square() * torch.tanh(tanh_mult * speeds)
    # 将双脚的加权误差相加，计算exp(-误差/std)；这里直接除以std，不是std的平方。
    # 双脚都无水平运动时误差项为0，得分为1，无论此时脚部高度是多少。
    return torch.exp(-weighted_error.sum(dim=1) / std)


def moving_command(env, command_name):
    """判断各环境的目标命令是否足够大，返回形状(N,)的布尔值，供步态奖励决定是否给分。"""
    # 从指定命令项读取(N, 3)的目标值：前后速度、侧向速度(m/s)和转向角速度(rad/s)。
    command = env.command_manager.get_command(command_name)
    # 每行计算sqrt(前后速度²+侧向速度²+转向角速度²)，大于0.1返回True，否则False。
    # 此处沿用宇树对三个原始数值的联合判断，不进行单位换算；它不是单独的线速度阈值。
    return command.norm(dim=1) > 0.1


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """计算各关节机械功率绝对值之和，返回形状(N,)的数值，单位W。

    asset_cfg指定机器人和参与计算的关节；rewards_cfg.py为本项设置负权重，功率越大扣分越多。
    """
    # 通过场景属性名取得运行中的机器人，例如asset_cfg.name为robot时读取env.scene["robot"]。
    robot = env.scene[asset_cfg.name]
    # 读取所指定关节的力矩(N·m)，形状(N, J)。本例隐式PD的applied_effort是估算值，
    # 可能与物理求解器实际施加的力矩不同，不是精确的力矩测量值。
    torque = robot.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    # 按同一关节顺序读取实际角速度(rad/s)，形状(N, J)。
    velocity = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    # 单关节机械功率=力矩×角速度；先逐关节取绝对值，再相加，避免正负功率相互抵消。
    return (torque * velocity).abs().sum(dim=1)


def gait_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    offsets: tuple,
    stance_ratio: float,
):
    """评价双脚接触是否符合期望步态；仅在目标命令满足运动条件时给分。

    sensor_cfg指定接触传感器中的左右脚，command_name指定目标速度命令项。
    period、offsets、stance_ratio分别指定周期、左右脚相位偏移和期望接触地面的周期比例。
    本例配置为0.8秒、(0, 0.5)、0.55；各参数的计算方式见phase_contact_score。
    返回每个环境的原始分数，形状(N,)，可为0、1或2。
    """
    # 读取传感器记录的当前连续接触时长(s)：大于0表示正在接触，得到(N, 2)的布尔值。
    contacts = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    # 此公式为双脚设计，配置必须提供左脚、右脚两列，避免把其他身体部位当成脚来评分。
    if contacts.shape[1] != 2:
        raise ValueError("G1步态奖励必须按左、右顺序选中两只脚")
    # 回合计步数×环境步长，得到各环境的回合计时(s)，再比较期望接触与实际接触，计算步态分数。
    score = phase_contact_score(contacts, env.episode_length_buf * env.step_dt, period, offsets, stance_ratio)
    # moving_command为True时保留分数，为False时乘0；例如零速度站立命令不获得步态分数。
    return score * moving_command(env, command_name)


def swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
):
    """读取双脚高度和水平速度，计算抬脚分数，返回形状(N,)的数值。

    asset_cfg指定机器人中的左右脚刚体；target_height、std、tanh_mult传给clearance_score计算。
    此项沿用宇树公式，不根据接触状态筛选腾空脚，也不因目标命令为零而关闭评分。
    """
    robot = env.scene[asset_cfg.name]
    # 取双脚刚体原点的世界Z坐标，形状(N, 2)，单位m；不是脚底到地面的间隙。
    heights = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    # 取双脚的世界X、Y方向线速度，再计算sqrt(vx²+vy²)，得到(N, 2)的水平速度大小，单位m/s。
    speeds = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    if heights.shape[1] != 2:
        raise ValueError("摆脚奖励需要左右两只脚")
    # 按“高度误差平方×水平速度权重”的指数公式计算每个环境的分数。
    return clearance_score(heights, speeds, target_height, std, tanh_mult)
