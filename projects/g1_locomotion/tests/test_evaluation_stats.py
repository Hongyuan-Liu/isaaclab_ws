"""评估统计CPU回归：等回合配额、配额后不计分、接口顺序比较。不运行物理或学习。"""

import importlib.util
from pathlib import Path
import unittest

# evaluation_stats.py 在 scripts/ 下，不是包成员；按文件路径加载。
_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluation_stats.py"
_spec = importlib.util.spec_from_file_location("g1_evaluation_stats", _PATH)
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)
EpisodeQuota = module.EpisodeQuota
assert_same_interface = module.assert_same_interface


class EpisodeQuotaTests(unittest.TestCase):
    def test_equal_complete_episodes_and_posture_metrics(self):
        quota = EpisodeQuota(2, 1, 0.02)
        quota.update([1, 2], [0.1, 0.2], [0.2, 0.4], [0.3, 0.6], [True, False], [True, False])
        self.assertFalse(quota.complete)
        # 第二帧env0已满配额，其100不应计分；env1累计两帧后完成。
        quota.update([100, 4], [100, 0.4], [100, 0.8], [100, 1.0], [True, True], [True, False])
        report = quota.summary()
        self.assertEqual(report["episodes_per_env"], [1, 1])
        self.assertAlmostEqual(report["mean_episode_linear_error_m_s"], 2.0)
        self.assertAlmostEqual(report["mean_episode_yaw_error_rad_s"], 0.2)
        self.assertAlmostEqual(report["mean_episode_posture_rms_rad"], 0.4)
        self.assertAlmostEqual(report["mean_episode_tilt_rad"], 0.55)
        self.assertAlmostEqual(report["mean_episode_duration_s"], 0.03)
        self.assertEqual(report["failure_fraction"], 0.5)

    def test_post_quota_steps_do_not_change_summary(self):
        quota = EpisodeQuota(1, 1, 0.02)
        quota.update([2], [0.2], [0.4], [0.6], [True], [False])
        first = quota.summary()
        # 配额已满，后续大数值不得改变统计。
        quota.update([1000], [1000], [1000], [1000], [True], [True])
        self.assertEqual(quota.summary(), first)

    def test_envs_complete_independently(self):
        quota = EpisodeQuota(2, 2, 0.02)
        # env0每帧都done，两帧完成2回合；env1一直未done。
        quota.update([1, 5], [0, 0], [0, 0], [0, 0], [True, False], [False, False])
        quota.update([3, 5], [0, 0], [0, 0], [0, 0], [True, False], [False, False])
        self.assertEqual([len(b) for b in quota.episodes], [2, 0])
        self.assertFalse(quota.complete)
        with self.assertRaises(ValueError):
            quota.summary()

    def test_incomplete_summary_raises(self):
        quota = EpisodeQuota(1, 1, 0.02)
        quota.update([0], [0], [0], [0], [False], [False])
        with self.assertRaises(ValueError):
            quota.summary()

    def test_invalid_constructor_raises(self):
        for args in ((0, 1, 0.02), (1, 0, 0.02), (1, 1, 0.0)):
            with self.assertRaises(ValueError):
                EpisodeQuota(*args)


class InterfaceComparisonTests(unittest.TestCase):
    def _interface(self):
        return {
            "observations": {"policy": {"a": {"func": "f1"}, "b": {"func": "f2"}}},
            "actions": {"x": {"scale": 1}, "y": {"scale": 2}},
        }

    def test_identical_interface_accepted(self):
        assert_same_interface(self._interface(), self._interface())

    def test_field_difference_rejected(self):
        with self.assertRaises(ValueError):
            assert_same_interface({"commands": "standing"}, {"commands": "velocity"})

    def test_observation_term_order_rejected(self):
        expected = self._interface()
        actual = self._interface()
        # 内容相同但声明顺序相反；观测拼接按声明顺序，必须拒绝。
        actual["observations"]["policy"] = {"b": {"func": "f2"}, "a": {"func": "f1"}}
        with self.assertRaises(ValueError) as ctx:
            assert_same_interface(expected, actual)
        self.assertIn("observations.policy.term_order", str(ctx.exception))

    def test_action_term_order_rejected(self):
        expected = self._interface()
        actual = self._interface()
        actual["actions"] = {"y": {"scale": 2}, "x": {"scale": 1}}
        with self.assertRaises(ValueError) as ctx:
            assert_same_interface(expected, actual)
        self.assertIn("actions.term_order", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
