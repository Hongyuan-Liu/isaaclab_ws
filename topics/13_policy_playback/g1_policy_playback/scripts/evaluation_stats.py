"""本例专项评估的完整回合配额与接口核对；仅依赖Python标准库。"""


class EpisodeQuota:
    """每副本独立接收前quota个完整回合；完成后的副本继续仿真但不再计分。"""

    def __init__(self, num_envs, quota, step_dt):
        if num_envs < 1 or quota < 1 or step_dt <= 0:
            raise ValueError('num_envs, quota and step_dt must be positive')
        self.quota = quota
        self.step_dt = step_dt
        self.episodes = [[] for _ in range(num_envs)]
        self.running = [[0.0, 0.0, 0] for _ in range(num_envs)]

    @property
    def complete(self):
        return all(len(episodes) == self.quota for episodes in self.episodes)

    def update(self, linear_error, yaw_error, done, failed):
        """误差为步开始时的速度误差范数[m/s]、绝对偏航误差[rad/s]。"""
        for i, episodes in enumerate(self.episodes):
            if len(episodes) == self.quota:
                continue
            running = self.running[i]
            running[0] += float(linear_error[i])
            running[1] += float(yaw_error[i])
            running[2] += 1
            if bool(done[i]):
                episodes.append((running[0] / running[2], running[1] / running[2],
                                 running[2] * self.step_dt, bool(failed[i])))
                self.running[i] = [0.0, 0.0, 0]

    def summary(self):
        if not self.complete:
            raise ValueError('Incomplete episode quotas; partial episodes cannot be compared')
        episodes = [episode for batch in self.episodes for episode in batch]
        return {
            'episodes_per_env': [len(batch) for batch in self.episodes],
            'mean_episode_linear_error_m_s': sum(e[0] for e in episodes) / len(episodes),
            'mean_episode_yaw_error_rad_s': sum(e[1] for e in episodes) / len(episodes),
            'mean_episode_duration_s': sum(e[2] for e in episodes) / len(episodes),
            'failure_fraction': sum(e[3] for e in episodes) / len(episodes),
        }


def assert_same_interface(expected, actual):
    """显式比较已有接口字段；同形状但顺序/缩放不同仍拒绝。"""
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
