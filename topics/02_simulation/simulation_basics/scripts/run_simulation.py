"""空场景的最小仿真：有限步运行或持续观察，共用同一条物理流程。"""

import argparse
import math
from time import perf_counter

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext

from isaaclab_physx.physics import PhysxCfg


def parse_args() -> argparse.Namespace:
    """处理运行选项；非法值在启动仿真前报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=None, help='物理步上限；省略则持续运行，Ctrl+C 停止')
    parser.add_argument('--dt', type=float, default=0.01, help='每个物理步推进的仿真时间，单位秒')
    parser.add_argument('--render-every', type=int, default=1, help='每隔多少个物理步请求一次显示刷新')
    add_launcher_args(parser)
    parser.set_defaults(visualizer=[])
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps 必须是正整数；持续运行请省略此选项')
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error('--dt 必须是有限的正数，单位秒')
    if args.render_every <= 0:
        parser.error('--render-every 必须是正整数')
    return args


def main() -> None:
    args = parse_args()

    # 1. 这里只描述仿真设置，尚未创建物理场景。
    sim_cfg = SimulationCfg(
        dt=args.dt,
        device=args.device,
        physics=PhysxCfg(),
        render_interval=args.render_every,
        # 空场景无需 Fabric 的高速状态同步；物理计算仍使用所选设备。
        use_fabric=False,
    )

    # 2. 配置需要 Isaac Sim/PhysX；先启动运行时，再创建仿真上下文。
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        try:
            # 3. 本节保留空场景；初始化物理后端和可选显示器后再步进。
            sim.reset()
            print('[READY] 空场景初始化完成：没有地面、机器人或其他物体。', flush=True)

            completed_steps = 0
            loop_start = perf_counter()
            try:
                # 4. 每次 step 推进 dt 秒；显示频率在同一循环中控制。
                while sim.is_running() and (args.steps is None or completed_steps < args.steps):
                    request_render = (completed_steps + 1) % args.render_every == 0
                    sim.step(render=request_render)
                    completed_steps += 1
            except KeyboardInterrupt:
                print('[INFO] 收到 Ctrl+C，结束步进并清理资源。', flush=True)

            # 只统计正式循环的现实耗时，不包含启动、建场景和退出。
            loop_wall_time = perf_counter() - loop_start
            physics_steps = sim.get_physics_step_count()
            print(
                f'[RESULT] steps={physics_steps} dt={sim.get_physics_dt():.6f} '
                f'simulated_seconds={physics_steps * sim.get_physics_dt():.6f} '
                f'loop_wall_seconds={loop_wall_time:.6f}',
                flush=True,
            )
        finally:
            # 5. 先释放物理、场景和显示资源，再由启动上下文关闭运行时。
            SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
