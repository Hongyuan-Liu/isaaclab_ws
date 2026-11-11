"""验证检查脚本与Kit快速退出的交互，不启动GPU或仿真。"""

import argparse
import ast
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "topics/02_environment/environment_check/check_simulation.py"
)


class FastShutdown:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            raise SystemExit(0)
        return False


def run_check(stop_after, requested_steps):
    class Simulation:
        def __init__(self, cfg):
            self.completed = 0

        def reset(self):
            pass

        def is_running(self):
            return self.completed < stop_after

        def step(self):
            self.completed += 1

        def get_physics_dt(self):
            return 0.005

    # 运行原脚本的main，替换外部运行时，模拟Kit在正常退出上下文时终止进程。
    tree = ast.parse(SCRIPT.read_text())
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    namespace = {
        "__doc__": "exit check",
        "argparse": argparse,
        "add_launcher_args": lambda parser: parser.add_argument(
            "--device", default="cuda:0"
        ),
        "SimulationCfg": lambda **kwargs: SimpleNamespace(**kwargs),
        "PhysxCfg": SimpleNamespace,
        "SimulationContext": Simulation,
        "launch_simulation": lambda cfg, args: FastShutdown(),
    }
    exec(  # noqa: S102 — 只执行本地检查脚本的main，隔离外部仿真运行时。
        compile(ast.Module(body=[main], type_ignores=[]), str(SCRIPT), "exec"),
        namespace,
    )
    with (
        patch.object(sys, "argv", [str(SCRIPT), "--steps", str(requested_steps)]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        try:
            namespace["main"]()
        except SystemExit as exc:
            return exc.code
    raise AssertionError("模拟运行时没有完成退出")


class TestExitStatus(unittest.TestCase):
    def test_early_stop_is_failure(self):
        self.assertEqual(run_check(stop_after=3, requested_steps=10), 1)

    def test_completed_steps_succeed(self):
        self.assertEqual(run_check(stop_after=100, requested_steps=10), 0)

    def test_continuous_mode_may_close_normally(self):
        self.assertEqual(run_check(stop_after=3, requested_steps=0), 0)


if __name__ == "__main__":
    unittest.main()
