"""mujoco_sim2sim：在 MuJoCo 中运行并验证导出的策略。"""

import os

# MuJoCo 在 import 时按 MUJOCO_GL 选择 OpenGL 后端；没有图形显示（SSH 服务器）时用 EGL 离屏渲染。
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")
