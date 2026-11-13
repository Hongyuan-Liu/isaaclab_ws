"""本工程的线速度课程实现，由curriculum_cfg.py中的velocity课程项调用。

根据线速度跟踪奖励成绩，扩大前后、侧向目标速度范围，直到命令配置的limit_ranges边界。
本文件实现判断和修改；执行时机、命令项名、奖励项名、阈值和扩大幅度由课程配置提供。
"""

import torch


def lin_vel_cmd_levels(env, env_ids, command_name, reward_name, threshold, increment):
    """读取奖励成绩，满足条件时扩大目标线速度的随机采样范围，不调整转向角速度。

    env是运行中的环境对象，env_ids是本次要重置的环境编号，均由框架在重置前提供。
    command_name指定调整哪个命令项，reward_name指定依据哪项奖励评价训练成绩。
    threshold是奖励成绩的达标比例，increment是速度范围两端每次扩大的幅度(m/s)。
    返回当前前向速度上界的标量张量，供课程管理器记录日志；它不是奖励分数。
    """
    # 取得命令项的运行对象，通过command.cfg访问它当前使用的范围配置。
    command = env.command_manager.get_term(command_name)
    # 取得奖励项配置，下面用其中的weight确定奖励成绩的达标阈值。
    reward_cfg = env.reward_manager.get_term_cfg(reward_name)
    # _episode_sums记录各环境已累计的加权奖励，累计时已乘环境步长；这里直接读取框架统计。
    # [env_ids]只取本次要重置的环境，mean()对这些环境取平均，再除以最大回合时长得到成绩。
    # 例如3个环境累计奖励为12、16、14，最大回合20秒，则成绩=((12+16+14)/3)/20=0.7。
    score = env.reward_manager._episode_sums[reward_name][env_ids].mean() / env.max_episode_length_s
    # 两个条件同时成立才扩大范围：全局环境步数是最大回合步数的整数倍，且成绩超过奖励权重×threshold。
    # 本例最大回合1000步，因此仅在第1000、2000……步发生重置且奖励成绩达标时扩大。
    if env.common_step_counter % env.max_episode_length == 0 and score > reward_cfg.weight * threshold:
        # 分别调整前后、侧向速度范围；不修改ang_vel_z转向角速度范围。
        for name in ("lin_vel_x", "lin_vel_y"):
            # getattr按字段名读取允许扩大的最小、最大边界，例如lin_vel_x的(-0.5, 1.0)。
            low, high = getattr(command.cfg.limit_ranges, name)
            # 读取当前采样范围，例如(-0.1, 0.1)，转换为设备上的张量以便计算。
            bounds = torch.tensor(getattr(command.cfg.ranges, name), device=env.device)
            # 下界减increment，上界加increment；本例increment=0.1，即扩大为(-0.2, 0.2)。
            bounds += torch.tensor([-increment, increment], device=env.device)
            # clamp防止两端超出允许边界，tolist转回列表，setattr按字段名写回ranges。
            # 该范围由所有环境共用，后续命令重新采样时使用；不会立即改写已有的目标速度值。
            setattr(command.cfg.ranges, name, bounds.clamp(low, high).tolist())
    # 无论本次是否扩大范围，都返回当前前向速度上界，便于在日志中观察课程进展。
    return torch.tensor(command.cfg.ranges.lin_vel_x[1], device=env.device)
