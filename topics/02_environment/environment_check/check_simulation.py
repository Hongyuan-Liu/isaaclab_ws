"""启动Isaac Sim PhysX空场景，完成限定步数后退出；不加载机器人。"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics import PhysxCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=10, help="物理步数，默认10；0表示持续运行。"
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps不能小于0")

    # 显式选择本课程使用的物理后端；命令行可选择同一流程的查看器。
    cfg = SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    completed = 0
    with launch_simulation(cfg, args):
        sim = SimulationContext(cfg)
        sim.reset()
        while sim.is_running() and (args.steps == 0 or completed < args.steps):
            sim.step()
            completed += 1
        target = str(args.steps) if args.steps else "持续运行"
        print(
            f"[CHECK] 后端={type(cfg.physics).__name__}，设备={cfg.device}，完成{completed}/{target}步"
        )
        print(
            f"[CHECK] 推进仿真时间={completed * sim.get_physics_dt():.3f}秒；不代表实际运行耗时"
        )
        # Kit可能在离开上下文时直接结束进程，失败退出码必须提前交给启动器。
        if args.steps > 0 and completed != args.steps:
            raise SystemExit(1)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[CHECK] 用户中断，结束物理检查。")
        raise SystemExit(130)
