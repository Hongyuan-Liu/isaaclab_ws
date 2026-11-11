"""宇树线速度课程：直接使用框架累计，不另行维护奖励统计。"""

import torch


def lin_vel_cmd_levels(env, env_ids, command_name, reward_name, threshold, increment):
    """整回合步数处，按当前结束批的成绩扩展xy速度区间；yaw不变。"""
    command = env.command_manager.get_term(command_name)
    reward_cfg = env.reward_manager.get_term_cfg(reward_name)
    # 宇树原实现读取此累计字段；本地v3.0.0仍提供它，升级框架时核对此处。
    score = env.reward_manager._episode_sums[reward_name][env_ids].mean() / env.max_episode_length_s
    if env.common_step_counter % env.max_episode_length == 0 and score > reward_cfg.weight * threshold:
        for name in ("lin_vel_x", "lin_vel_y"):
            low, high = getattr(command.cfg.limit_ranges, name)
            bounds = torch.tensor(getattr(command.cfg.ranges, name), device=env.device)
            bounds += torch.tensor([-increment, increment], device=env.device)
            setattr(command.cfg.ranges, name, bounds.clamp(low, high).tolist())
    return torch.tensor(command.cfg.ranges.lin_vel_x[1], device=env.device)
