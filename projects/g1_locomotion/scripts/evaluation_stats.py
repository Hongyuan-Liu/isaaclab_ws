"""速度任务评估统计：各环境完成相同数量的完整回合，汇总速度误差、姿态和失败比例。"""


class EpisodeQuota:
    """每个环境独立完成指定回合数；完成后继续仿真但不再计分。"""

    def __init__(self, num_envs, quota, step_dt):
        if num_envs < 1 or quota < 1 or step_dt <= 0:
            raise ValueError('num_envs, quota and step_dt must be positive')
        self.quota = quota
        self.step_dt = step_dt
        self.episodes = [[] for _ in range(num_envs)]
        # 每行依次累计线速度误差、偏航误差、关节姿态RMS、机体倾角和步数。
        self.running = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(num_envs)]

    @property
    def complete(self):
        return all(len(batch) == self.quota for batch in self.episodes)

    def update(self, linear_error, yaw_error, posture_rms, tilt, done, failed):
        for i, episodes in enumerate(self.episodes):
            if len(episodes) == self.quota:
                continue
            running = self.running[i]
            for column, value in enumerate((linear_error[i], yaw_error[i], posture_rms[i], tilt[i])):
                running[column] += float(value)
            running[4] += 1
            if bool(done[i]):
                means = tuple(running[column] / running[4] for column in range(4))
                episodes.append((*means, running[4] * self.step_dt, bool(failed[i])))
                self.running[i] = [0.0, 0.0, 0.0, 0.0, 0]

    def summary(self):
        """误差指标先在各回合内按步取平均，再对全部完整回合等权取平均；不按回合长短加权。"""
        if not self.complete:
            raise ValueError('Incomplete episode quotas; partial episodes cannot be compared')
        episodes = [episode for batch in self.episodes for episode in batch]
        return {
            'episodes_per_env': [len(batch) for batch in self.episodes],
            'mean_episode_linear_error_m_s': sum(e[0] for e in episodes) / len(episodes),
            'mean_episode_yaw_error_rad_s': sum(e[1] for e in episodes) / len(episodes),
            'mean_episode_posture_rms_rad': sum(e[2] for e in episodes) / len(episodes),
            'mean_episode_tilt_rad': sum(e[3] for e in episodes) / len(episodes),
            'mean_episode_duration_s': sum(e[4] for e in episodes) / len(episodes),
            'failure_fraction': sum(e[5] for e in episodes) / len(episodes),
        }


def assert_same_interface(expected, actual):
    """核对expected中的字段，并额外检查动作项和组内观测项的声明顺序。

    不检查expected未列出的顶层额外字段；调用方负责提供需要比较的配置。
    """
    differences = [key for key in expected if actual.get(key) != expected[key]]
    # dict相等不比较插入顺序，动作拼接与观测拼接却按声明顺序执行。
    # 仅显式比较功能项顺序；params等普通参数字典仍按键值比较。
    if not differences:
        for group_name, group in expected.get('observations', {}).items():
            if not isinstance(group, dict):
                continue
            names = [name for name, value in group.items() if isinstance(value, dict) and 'func' in value]
            other = actual['observations'][group_name]
            other_names = [name for name, value in other.items() if isinstance(value, dict) and 'func' in value]
            if names != other_names:
                differences.append(f'observations.{group_name}.term_order')
        action_names = [name for name, value in expected.get('actions', {}).items() if isinstance(value, dict)]
        other_action_names = [name for name, value in actual.get('actions', {}).items() if isinstance(value, dict)]
        if action_names != other_action_names:
            differences.append('actions.term_order')
    if differences:
        raise ValueError('Incompatible checkpoint interface: ' + ', '.join(differences))
