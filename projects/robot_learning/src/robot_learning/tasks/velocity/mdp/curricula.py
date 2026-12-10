"""线速度课程：速度跟踪成绩达标时，扩大前后、侧向命令范围，直到 limit_ranges。"""

import torch


def lin_vel_cmd_levels(env, env_ids, command_name, reward_name, threshold, increment):
    """每个回合长度检查一次；返回当前前向速度上界，供日志记录。"""
    command = env.command_manager.get_term(command_name)
    weight = env.reward_manager.get_term_cfg(reward_name).weight
    score = env.reward_manager._episode_sums[reward_name][env_ids].mean() / env.max_episode_length_s
    if env.common_step_counter % env.max_episode_length == 0 and score > weight * threshold:
        for name in ("lin_vel_x", "lin_vel_y"):
            low, high = getattr(command.cfg.limit_ranges, name)
            bounds = torch.tensor(getattr(command.cfg.ranges, name), device=env.device)
            bounds += torch.tensor([-increment, increment], device=env.device)
            setattr(command.cfg.ranges, name, bounds.clamp(low, high).tolist())
    return torch.tensor(command.cfg.ranges.lin_vel_x[1], device=env.device)
