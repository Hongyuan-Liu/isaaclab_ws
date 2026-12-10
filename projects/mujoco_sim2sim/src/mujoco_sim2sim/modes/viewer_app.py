"""桌面窗口：mujoco.viewer 被动模式加键盘控制。需要图形显示（本机桌面或远程桌面）。

↑/↓ 调 vx（步长 0.1 m/s），←/→ 调 wz（步长 0.1 rad/s，← 为左转），空格清零，R 重置。
"""

import os
import time

import mujoco.viewer
import numpy as np

from mujoco_sim2sim.session import Session

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_R = 265, 264, 263, 262, 32, 82
STEP = 0.1


def view(session: Session) -> None:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit("没有图形显示（DISPLAY 未设置）：SSH 下请改用 --mode record 或 --mode viser。")
    ranges = session.deploy.command_ranges
    command, pending = np.zeros(3), {"reset": False}

    def on_key(key: int) -> None:
        delta = {KEY_UP: (0, STEP), KEY_DOWN: (0, -STEP), KEY_LEFT: (2, STEP), KEY_RIGHT: (2, -STEP)}.get(key)
        if delta is not None:
            i, d = delta
            command[i] = np.clip(command[i] + d, *ranges[("lin_vel_x", "lin_vel_y", "ang_vel_z")[i]])
        elif key == KEY_SPACE:
            command[:] = 0.0
        elif key == KEY_R:
            pending["reset"] = True
        print(f"\rcommand vx={command[0]:+.1f} wz={command[2]:+.1f}", end="", flush=True)

    with mujoco.viewer.launch_passive(session.model, session.sim.data, key_callback=on_key) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                if pending["reset"] or session.sim.fallen:
                    session.reset()
                    pending["reset"] = False
                session.sim.step(command)
            viewer.sync()
            time.sleep(max(0.0, session.control_dt - (time.perf_counter() - start)))
