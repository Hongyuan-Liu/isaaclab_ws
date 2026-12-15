"""命令行入口：mujoco-sim2sim check | run | evaluate。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from mujoco_sim2sim.check import compare
from mujoco_sim2sim.commands import DEFAULT_COMMANDS, load_commands
from mujoco_sim2sim.deploy import load_deploy
from mujoco_sim2sim.evaluate import evaluate
from mujoco_sim2sim.modes.record import record
from mujoco_sim2sim.modes.viewer_app import view
from mujoco_sim2sim.modes.viser_app import serve
from mujoco_sim2sim.session import open_session


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mujoco-sim2sim", description="在 MuJoCo 中验证 robot_learning 导出的策略。")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="逐项比较 Isaac 录制的扫描与观测")
    check.add_argument("--exported", type=Path, required=True, help="<run>/exported 目录")
    run = sub.add_parser("run", help="在 MuJoCo 中运行策略")
    run.add_argument("--exported", type=Path, required=True, help="<run>/exported 目录（policy.onnx、deploy.yaml 等）")
    run.add_argument("--scene", choices=["course", "flat", "step"], default="course")
    run.add_argument("--tile", default="0", help="试验场地形块：名称或序号")
    run.add_argument("--mode", choices=["record", "viser", "viewer"], default="record")
    run.add_argument("--commands", type=Path, default=DEFAULT_COMMANDS, help="录制模式的速度命令时间表")
    run.add_argument("--output", type=Path, help="录制输出目录，默认 <run>/sim2sim/<scene>_<时间>")
    run.add_argument("--port", type=int, default=8090, help="viser 模式端口")
    ev = sub.add_parser("evaluate", help="重放 Isaac evaluate_course.py 的全部试验，统计摔倒率")
    ev.add_argument("--exported", type=Path, required=True, help="<run>/exported 目录")
    ev.add_argument("--isaac", type=Path, required=True, help="<run>/isaac_course/<时间> 目录")
    ev.add_argument("--commands", type=Path, default=DEFAULT_COMMANDS, help="须与 Isaac 侧用的命令表相同")
    ev.add_argument("--workers", type=int, help="并行进程数，默认 CPU 核数")
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        segments = load_commands(args.commands, load_deploy(args.exported / "deploy.yaml").command_ranges)
        print(f"wrote {evaluate(args.exported, args.isaac, segments, args.workers)}")
        return

    if args.command == "check":
        report = compare(args.exported)
        print(report.table())
        sys.exit(0 if report.passed else 1)

    session = open_session(args.exported, args.scene, args.tile)
    if args.mode == "record":
        segments = load_commands(args.commands, session.deploy.command_ranges)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output = args.output or args.exported.resolve().parent / "sim2sim" / f"{args.scene}_{stamp}"
        summary = record(session, segments, output)
        print(f"wrote {output}: fall_time={summary['fall_time']}")
    elif args.mode == "viser":
        serve(session, args.port)
    else:
        view(session)
