"""速度命令时间表：分段读取、按时间取命令、超出训练范围报错。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from mujoco_sim2sim.commands import DEFAULT_COMMANDS, command_at, load_commands

from helpers import DEPLOY

RANGES = DEPLOY.command_ranges


def write_yaml(segments) -> Path:
    path = Path(tempfile.mkdtemp()) / "commands.yaml"
    path.write_text(yaml.safe_dump(segments))
    return path


class CommandTests(unittest.TestCase):
    def test_command_timeline(self):
        segs = load_commands(write_yaml([{"duration": 2, "vx": 0}, {"duration": 3, "vx": 0.5}]), RANGES)
        np.testing.assert_allclose(command_at(segs, 1.0), [0, 0, 0])
        np.testing.assert_allclose(command_at(segs, 2.5), [0.5, 0, 0])
        np.testing.assert_allclose(command_at(segs, 9), 0)

    def test_out_of_range_rejected(self):
        with self.assertRaisesRegex(ValueError, "vx"):
            load_commands(write_yaml([{"duration": 1, "vx": 3.0}]), RANGES)

    def test_default_file_within_training_ranges(self):
        segs = load_commands(DEFAULT_COMMANDS, RANGES)
        self.assertEqual(sum(s.duration for s in segs), 120.0)  # 录像约 2 分钟
        np.testing.assert_allclose(command_at(segs, 5.0), [0.5, 0, 0])

    def test_default_file_stays_on_one_tile(self):
        # 出生在 8 m 地形块 −x 边缘内 0.5 m：按命令积分的前后位置不能越出这块地形。
        x, xs = -3.5, []
        for s in load_commands(DEFAULT_COMMANDS, RANGES):
            x += s.vx * s.duration
            xs.append(x)
        self.assertGreater(min(xs), -4.0)
        self.assertLess(max(xs), 4.0)


if __name__ == "__main__":
    unittest.main()
