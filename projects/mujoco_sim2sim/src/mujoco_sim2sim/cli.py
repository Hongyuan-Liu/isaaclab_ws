"""命令行入口：mujoco-sim2sim check | run。"""

import argparse
import sys
from pathlib import Path

from mujoco_sim2sim.check import compare


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mujoco-sim2sim", description="在 MuJoCo 中验证 robot_learning 导出的策略。")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="逐项比较 Isaac 录制的扫描与观测")
    check.add_argument("--exported", type=Path, required=True, help="<run>/exported 目录")
    args = parser.parse_args(argv)

    if args.command == "check":
        report = compare(args.exported)
        print(report.table())
        sys.exit(0 if report.passed else 1)
