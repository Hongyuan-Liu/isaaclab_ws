"""试验场重复试验：出生点、命令表与单次试验指标，不启动仿真。"""

import unittest

import numpy as np

from robot_learning.evaluation import Segment, command_at, fallen, spawn_points, trial_metrics

SEGMENTS = [Segment(1.0), Segment(1.0, vx=0.5), Segment(1.0, vy=0.2), Segment(1.0, wz=0.1)]


def rows_for(actual: list[tuple[float, float, float]], dt: float = 0.5, fall_at: int | None = None) -> np.ndarray:
    """按 SEGMENTS 生成日志行：time, cmd(3), actual(3), fallen。"""
    rows = []
    for k, vel in enumerate(actual):
        t = (k + 1) * dt
        rows.append([t, *command_at(SEGMENTS, k * dt), *vel, int(fall_at is not None and k >= fall_at)])
    return np.array(rows)


class EvaluationTests(unittest.TestCase):
    def test_command_at(self):
        np.testing.assert_allclose(command_at(SEGMENTS, 1.5), [0.5, 0, 0])
        np.testing.assert_allclose(command_at(SEGMENTS, 9.0), [0, 0, 0])

    def test_first_trial_is_nominal_spawn(self):
        centers = np.array([[0.0, 0.0], [0.0, 8.0]])
        spawns = spawn_points(centers, half=4.0, trials=5, seed=0)
        self.assertEqual(spawns.shape, (2, 5, 2))
        np.testing.assert_allclose(spawns[:, 0], [[-3.5, 0.0], [-3.5, 8.0]])

    def test_spawns_stay_near_edge_and_are_reproducible(self):
        centers = np.zeros((1, 2))
        spawns = spawn_points(centers, half=4.0, trials=200, seed=3)
        offset = spawns[0] - [-3.5, 0.0]
        self.assertTrue(np.all(np.abs(offset[:, 0]) <= 0.25) and np.all(np.abs(offset[:, 1]) <= 1.0))
        np.testing.assert_allclose(spawns, spawn_points(centers, half=4.0, trials=200, seed=3))

    def test_fallen_by_height_tilt_or_isaac_termination(self):
        # Isaac 在同一步里就把终止的机器人重置了，事后读到的是重置后的状态，所以终止本身也算摔倒。
        height = np.array([0.75, 0.3, 0.75, 0.75])
        tilt = np.array([0.1, 0.1, 0.9, 0.1])
        terminated = np.array([False, False, False, True])
        np.testing.assert_array_equal(fallen(height, tilt, terminated), [False, True, True, True])

    def test_metrics_by_command_type(self):
        # 每段两步：站立误差 0；前进实际 0.4（误差 0.1）；横移实际 0（误差 0.2）；转向实际 0.05（误差 0.05）。
        rows = rows_for([(0, 0, 0)] * 2 + [(0.4, 0, 0)] * 2 + [(0, 0, 0)] * 2 + [(0, 0, 0.05)] * 2)
        m = trial_metrics(SEGMENTS, rows)
        self.assertIsNone(m["fall_time"])
        self.assertAlmostEqual(m["err_walk"], 0.1)
        self.assertAlmostEqual(m["err_side"], 0.2)
        self.assertAlmostEqual(m["err_turn"], 0.05)

    def test_fall_records_time_and_segment_and_stops_metrics(self):
        rows = rows_for([(0, 0, 0)] * 2 + [(0.5, 0, 0)] * 2 + [(0, 0, 0)] * 4, fall_at=4)
        m = trial_metrics(SEGMENTS, rows)
        self.assertAlmostEqual(m["fall_time"], 2.5)
        self.assertEqual(m["fall_segment"], 2)
        self.assertAlmostEqual(m["err_walk"], 0.0)
        self.assertIsNone(m["err_side"])  # 摔倒后的步不计


if __name__ == "__main__":
    unittest.main()
