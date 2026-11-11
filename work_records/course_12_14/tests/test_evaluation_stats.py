"""CPU检查：快失败副本不能占用慢副本配额，等维度的关节重排也应拒绝。"""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / 'topics/13_policy_playback/g1_policy_playback/scripts/evaluation_stats.py'
spec = importlib.util.spec_from_file_location('evaluation_stats', MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EvaluationStatsTests(unittest.TestCase):
    def test_fast_failures_do_not_replace_slow_episodes(self):
        stats = module.EpisodeQuota(2, 2, 0.02)
        for _ in range(3):
            stats.update([1., 3.], [0.1, 0.3], [True, False], [True, False])
        self.assertFalse(stats.complete)
        stats.update([100., 3.], [100., 0.3], [True, True], [True, False])
        stats.update([100., 5.], [100., 0.5], [True, True], [True, True])
        self.assertTrue(stats.complete)
        summary = stats.summary()
        self.assertEqual(summary['episodes_per_env'], [2, 2])
        self.assertAlmostEqual(summary['mean_episode_linear_error_m_s'], 2.5)
        self.assertAlmostEqual(summary['failure_fraction'], 0.75)
        self.assertAlmostEqual(summary['mean_episode_duration_s'], 0.035)

    def test_partial_episode_is_not_reported(self):
        stats = module.EpisodeQuota(1, 1, 0.02)
        stats.update([2.], [0.2], [False], [False])
        with self.assertRaises(ValueError):
            stats.summary()

    def test_same_dimensions_but_different_joint_order_rejected(self):
        expected = {'joints': ['hip', 'knee'], 'action_scale': 0.25}
        with self.assertRaisesRegex(ValueError, 'joints'):
            module.assert_same_interface(expected, {'joints': ['knee', 'hip'], 'action_scale': 0.25})
        module.assert_same_interface(expected, dict(expected))

    def test_observation_term_order_is_part_of_interface(self):
        expected = {'observations': {'policy': {'position': {'func': 'pos'}, 'velocity': {'func': 'vel'}}}}
        reordered = {'observations': {'policy': {'velocity': {'func': 'vel'}, 'position': {'func': 'pos'}}}}
        with self.assertRaisesRegex(ValueError, 'observations'):
            module.assert_same_interface(expected, reordered)

    def test_action_term_order_is_part_of_interface(self):
        expected = {'actions': {'legs': {'asset_name': 'robot'}, 'arms': {'asset_name': 'robot'}}}
        reordered = {'actions': {'arms': {'asset_name': 'robot'}, 'legs': {'asset_name': 'robot'}}}
        with self.assertRaisesRegex(ValueError, 'actions'):
            module.assert_same_interface(expected, reordered)


if __name__ == '__main__':
    unittest.main()
