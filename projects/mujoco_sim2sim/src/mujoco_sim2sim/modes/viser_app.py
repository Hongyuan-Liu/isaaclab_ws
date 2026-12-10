"""浏览器交互：每个控制周期渲染一帧推到 Viser 网页，网页滑块设定速度命令。配合 SSH 隧道使用。"""

import time

import mujoco
import numpy as np
import viser

from mujoco_sim2sim.session import Session, follow_camera, render

FRAME_EVERY = 2  # 每 2 个控制周期推一帧（25 fps）


def serve(session: Session, port: int) -> None:
    server = viser.ViserServer(port=port)
    ranges = session.deploy.command_ranges
    sliders = [
        server.gui.add_slider(label, *ranges[key], step=0.05, initial_value=0.0)
        for label, key in (("vx (m/s)", "lin_vel_x"), ("vy (m/s)", "lin_vel_y"), ("wz (rad/s)", "ang_vel_z"))
    ]
    pending = {"reset": False, "tile": None}
    stop, reset = server.gui.add_button("停止"), server.gui.add_button("重置")
    names = [n for n, _ in session.spawns]
    tile = server.gui.add_dropdown("地形", names, initial_value=names[session.tile])

    @stop.on_click
    def _(_event) -> None:
        for s in sliders:
            s.value = 0.0

    @reset.on_click
    def _(_event) -> None:
        pending["reset"] = True

    @tile.on_update
    def _(_event) -> None:
        pending["tile"] = names.index(tile.value)

    renderer, camera = mujoco.Renderer(session.model, 480, 640), follow_camera(session)
    image = server.gui.add_image(render(renderer, session, camera), format="jpeg", jpeg_quality=80)
    print(f"Viser: http://localhost:{port}  （Ctrl+C 退出）")
    try:
        step = 0
        while True:
            start = time.perf_counter()
            if pending["tile"] is not None:  # 换地形块要重建模型，渲染器随之重建
                session.select(pending["tile"])
                pending["tile"] = None
                renderer.close()
                renderer, camera = mujoco.Renderer(session.model, 480, 640), follow_camera(session)
            elif pending["reset"] or session.sim.fallen:
                session.reset()
                pending["reset"] = False
            session.sim.step(np.array([s.value for s in sliders]))
            step += 1
            if step % FRAME_EVERY == 0:
                image.image = render(renderer, session, camera)
            time.sleep(max(0.0, session.control_dt - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        renderer.close()
        server.stop()
