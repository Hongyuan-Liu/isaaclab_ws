"""重复试验：单次试验运行与指标，定义与 robot_learning 的 evaluate_course.py 相同。"""

import unittest

import numpy as np

from mujoco_sim2sim.commands import Segment, command_at
from mujoco_sim2sim.evaluate import run_trial, summarize, trial_metrics
from mujoco_sim2sim.policy import OnnxPolicy
from mujoco_sim2sim.scene import Flat, build_model
from mujoco_sim2sim.sim import Sim2Sim

from helpers import DATA, DEPLOY

SEGMENTS = [Segment(1.0), Segment(1.0, vx=0.5), Segment(1.0, vy=0.2), Segment(1.0, wz=0.1)]


def rows_for(actual, dt=0.5, fall_at=None):
    return np.array(
        [
            [(k + 1) * dt, *command_at(SEGMENTS, k * dt), *vel, int(fall_at is not None and k >= fall_at)]
            for k, vel in enumerate(actual)
        ]
    )


class EvaluateTests(unittest.TestCase):
    def test_metrics_by_command_type(self):
        rows = rows_for([(0, 0, 0)] * 2 + [(0.4, 0, 0)] * 2 + [(0, 0, 0)] * 2 + [(0, 0, 0.05)] * 2)
        m = trial_metrics(SEGMENTS, rows)
        self.assertIsNone(m["fall_time"])
        self.assertAlmostEqual(m["err_walk"], 0.1)
        self.assertAlmostEqual(m["err_side"], 0.2)
        self.assertAlmostEqual(m["err_turn"], 0.05)

    def test_fall_time_and_segment(self):
        m = trial_metrics(SEGMENTS, rows_for([(0, 0, 0)] * 2 + [(0.5, 0, 0)] * 2 + [(0, 0, 0)] * 4, fall_at=4))
        self.assertAlmostEqual(m["fall_time"], 2.5)
        self.assertEqual(m["fall_segment"], 2)
        self.assertIsNone(m["err_side"])

    def test_run_trial_stops_at_fall(self):
        # 随机小网络站不住：日志在第一次摔倒那一步结束，时间不超过命令表总长。
        policy = OnnxPolicy(DATA / "tiny_policy.onnx", DEPLOY.obs_dim)
        sim = Sim2Sim(DEPLOY, build_model(DEPLOY, Flat()), policy)
        rows = run_trial(sim, [Segment(20.0, vx=0.5)], 0.0, 0.0)
        self.assertEqual(rows.shape[1], 8)
        self.assertEqual(rows[-1, 7], 1)
        self.assertEqual(rows[:-1, 7].sum(), 0)
        self.assertLessEqual(rows[-1, 0], 20.0 + 1e-9)

    def test_summarize_fall_rate(self):
        trials = [
            {"tile": "a", "fall_time": None, "fall_segment": None, "err_walk": 0.1, "err_side": None, "err_turn": 0.1},
            {"tile": "a", "fall_time": 3.0, "fall_segment": 1, "err_walk": 0.3, "err_side": None, "err_turn": None},
        ]
        s = summarize(["a"], trials)["a"]
        self.assertEqual((s["trials"], s["falls"], s["fall_rate"]), (2, 1, 0.5))
        self.assertEqual(s["fall_segments"], {1: 1})
        self.assertAlmostEqual(s["err_walk"], 0.2)


if __name__ == "__main__":
    unittest.main()
