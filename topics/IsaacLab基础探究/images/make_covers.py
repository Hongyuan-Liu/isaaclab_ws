"""生成第 2—19 章的封面，版式与配色沿用第 1 章的封面（make_ch1_figures.cover）。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_covers.py [--png 预览目录]

输出 SVG 到本脚本所在目录；文字转为路径嵌入，不依赖查看者的字体。
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

from make_ch1_figures import (  # noqa: E402
    GOLD, LEARN, NAVY, SIM, TASK, arrow, canvas, humanoid, rbox, save,
)
from make_ch1_figures import text as raw_text  # noqa: E402
from make_ch2_4_figures import MONO, text  # noqa: E402
import g1_render  # noqa: E402

PALE = "#dfe8f5"
SOFT = "#9fb4d4"
GRID = "#2c4a78"
CARD = "#22406b"
FOOT = "宇树 G1 · 29 自由度 · 平地速度跟踪"


def _em(s):
    """按字号 1 的近似宽度估算文字长度（中文 1 个字宽，ASCII 约半个）。"""
    return sum(1.0 if ord(ch) > 0x2E80 else 0.56 for ch in s)


def frame(num, title, subtitle, tags):
    """左半边：章号、标题、副标题、标签、页脚；返回画布，右半边留给各章插画。"""
    W, H = 16, 6
    fig, ax = canvas(W, H, NAVY)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, extent=(0, W, 0, H), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "bg", ["#0f1a30", "#1b3358"]), aspect="auto", zorder=0)
    text(ax, 0.9, 4.55, f"第 {num} 章", 18, SOFT, ha="left")
    size = min(46, 7.3 * 72 / _em(title))
    text(ax, 0.9, 3.65, title, size, "white", "bold", ha="left")
    text(ax, 0.9, 2.75, subtitle, 22, PALE, ha="left")
    x = 0.9
    for t, c in tags:
        w = sum(0.21 if ord(ch) > 0x2E80 else 0.115 for ch in t) + 0.55
        rbox(ax, x, 1.35, w, 0.6, c, r=0.3, z=3)
        text(ax, x + w / 2, 1.65, t, 14, "white", "bold")
        x += w + 0.25
    text(ax, 0.9, 0.7, FOOT, 14, SOFT, ha="left")
    return fig, ax


def check(ax, x, y, s=0.16, color=SIM):
    ax.plot([x - s, x - s * 0.3, x + s], [y, y - s * 0.7, y + s * 0.8], color=color, lw=3,
            solid_capstyle="round", zorder=8)


# ---------- 第 2 章：一层层装好、逐层检查 ----------

def cover2(png_dir):
    fig, ax = frame(2, "搭建与检查 Isaac Lab 环境", "安装一次，再确认它能用",
                    [("uv sync", SIM), ("Isaac Sim 6.2", TASK), ("三层检查", LEARN)])
    layers = [("Ubuntu · NVIDIA 驱动", "#2b4870"), ("uv", "#2f5a7d"),
              ("Python 3.12 · PyTorch · Isaac Sim", "#2a7d7a"), ("Isaac Lab 3.0", SIM)]
    x0, w, h, d = 9.4, 5.2, 0.78, 0.32
    for i, (s, c) in enumerate(layers):
        y = 0.75 + i * (h + 0.32)
        # 正面与顶面，画成一块块叠起来的板
        ax.add_patch(matplotlib.patches.Polygon(
            [(x0, y + h), (x0 + d, y + h + d * 0.7), (x0 + w + d, y + h + d * 0.7), (x0 + w, y + h)],
            fc=c, ec="none", alpha=0.55, zorder=3))
        rbox(ax, x0, y, w, h, c, r=0.06, z=4)
        text(ax, x0 + 0.3, y + h / 2, s, 15, "white", "bold", ha="left")
        ax.add_patch(matplotlib.patches.Circle((x0 + w - 0.45, y + h / 2), 0.25, fc="white", ec="none",
                                               zorder=6))
        check(ax, x0 + w - 0.45, y + h / 2 - 0.01, 0.12)
    save(fig, "2-00-封面", png_dir)


# ---------- 第 3 章：终端里的四个子命令 ----------

def cover3(png_dir):
    fig, ax = frame(3, "使用官方命令并认识任务工作流", "按任务 ID 运行环境，看清动作从哪来",
                    [("list_envs", SIM), ("zero_agent · random_agent", TASK), ("train · play", LEARN)])
    x0, y0, w, h = 8.9, 0.75, 6.7, 4.6
    rbox(ax, x0, y0, w, h, "#0b1424", "#3a5a88", lw=1.5, r=0.14, z=3)
    rbox(ax, x0, y0 + h - 0.5, w, 0.5, "#1e3354", r=0.14, z=4)
    for i, c in enumerate(("#e76f51", "#f4a261", "#2a9d8f")):
        ax.add_patch(matplotlib.patches.Circle((x0 + 0.35 + i * 0.3, y0 + h - 0.25), 0.08, fc=c, zorder=5))
    lines = [("$ isaaclab list_envs --keyword Cartpole", PALE),
             ("  Isaac-Cartpole  isaaclab.envs:ManagerBasedRLEnv", SOFT),
             ("$ isaaclab zero_agent --task Isaac-Cartpole", PALE),
             ("  动作：全 0", GOLD),
             ("$ isaaclab random_agent --task Isaac-Cartpole", PALE),
             ("  动作：[-1, 1] 均匀随机", GOLD),
             ("$ isaaclab train --task Isaac-Cartpole", PALE),
             ("$ isaaclab play  --task Isaac-Cartpole", PALE),
             ("  动作：策略网络输出", GOLD)]
    for i, (s, c) in enumerate(lines):
        text(ax, x0 + 0.3, y0 + h - 0.85 - i * 0.43, s, 12.5, c, ha="left", family=MONO, z=6)
    save(fig, "3-00-封面", png_dir)


# ---------- 第 4 章：工程目录登记成任务 ID ----------

def cover4(png_dir):
    fig, ax = frame(4, "创建外部工程并接入 G1 任务", "任务放在哪里，怎样按 ID 运行",
                    [("外部工程", SIM), ("插件入口", TASK), ("配置组合", LEARN)])
    x0, y0, w, h = 8.8, 1.0, 4.3, 4.2
    rbox(ax, x0, y0, w, h, CARD, "#3a5a88", lw=1.5, r=0.14, z=3)
    rbox(ax, x0, y0 + h - 0.05, 1.5, 0.32, CARD, "#3a5a88", lw=1.5, r=0.1, z=2)
    tree = ["projects/g1_locomotion/", "├─ pyproject.toml", "├─ scripts/", "└─ src/g1_locomotion/",
            "   ├─ assets/g1.py", "   └─ tasks/velocity/", "      └─ config/g1/", "         ├─ __init__.py",
            "         └─ env_cfg.py"]
    for i, s in enumerate(tree):
        c = GOLD if s.strip("├└─ ") in ("pyproject.toml", "__init__.py") else PALE
        raw_text(ax, x0 + 0.25, y0 + h - 0.4 - i * 0.42, s, 12, c, ha="left", family=MONO, z=6)
    arrow(ax, (x0 + w + 0.1, 3.1), (x0 + w + 0.85, 3.1), color=GOLD, lw=2.5, ms=20)
    rbox(ax, 13.95, 2.6, 1.85, 1.0, "#0b1424", GOLD, lw=1.5, r=0.12, z=4)
    text(ax, 14.875, 3.27, "任务 ID", 11, SOFT, z=6)
    text(ax, 14.875, 2.93, "G1Locomotion-", 10.5, "white", "bold", family=MONO, z=6)
    text(ax, 14.875, 2.72, "Velocity-Flat-G1", 10.5, "white", "bold", family=MONO, z=6)
    g1_render.place(ax, 14.875, 3.75, 1.75, g1_render.walk(0.8), azim=-55)
    text(ax, 14.875, 1.9, "isaaclab list_envs", 11, SOFT, family=MONO)
    text(ax, 14.875, 1.55, "按 ID 找到它", 11, SOFT)
    save(fig, "4-00-封面", png_dir)


# ---------- 第 5 章：关节与驱动参数 ----------

def cover5(png_dir):
    fig, ax = frame(5, "接入与配置 G1 资产", "模型、资产配置与驱动怎样决定仿真参数",
                    [("USD 模型", SIM), ("G1_CFG", TASK), ("隐式执行器", LEARN)])
    pos = g1_render.place(ax, 10.6, 0.35, 5.3, azim=-35, marks=("left_knee_link",))
    kx, ky = pos["left_knee_link"]
    ax.add_patch(matplotlib.patches.Circle((kx, ky), 0.3, fc="none", ec=GOLD, lw=2.5, zorder=8))
    arrow(ax, (kx + 0.28, ky + 0.05), (12.75, 2.55), color=GOLD, lw=1.8, ms=1, style="-")
    rbox(ax, 12.75, 1.55, 2.9, 1.75, "#0b1424", GOLD, lw=1.5, r=0.12, z=4)
    text(ax, 12.95, 3.0, "左膝", 14, GOLD, "bold", ha="left", z=6)
    for i, s_ in enumerate(["Kp 150  Kd 4", "限位 -0.087 ~ 2.880", "力矩上限 139"]):
        text(ax, 12.95, 2.55 - i * 0.36, s_, 12, PALE, ha="left", z=6)
    text(ax, 13.0, 4.9, "30 个刚体 · 29 个转动关节", 13, SOFT, ha="left")
    save(fig, "5-00-封面", png_dir)


# ---------- 第 6 章：配置变成对象，每个物理步四件事 ----------

def cover6(png_dir):
    fig, ax = frame(6, "运行 G1：资产对象与实验", "配置怎样变成机器人对象，关节实际转到哪里",
                    [("Articulation", SIM), ("物理步循环", TASK), ("固定 / 浮动基座", LEARN)])
    g1_render.place(ax, 10.2, 0.45, 5.1, azim=-30)
    pos = {"设目标": (12.5, 3.85), "写入仿真": (14.9, 3.85), "推进一步": (14.9, 2.15), "读回状态": (12.5, 2.15)}
    for n, (x, y) in pos.items():
        rbox(ax, x - 0.75, y - 0.28, 1.5, 0.56, TASK, r=0.26, z=4)
        text(ax, x, y, n, 13, "white", "bold")
    for p0, p1 in (((13.3, 3.85), (14.1, 3.85)), ((14.9, 3.52), (14.9, 2.48)),
                   ((14.1, 2.15), (13.3, 2.15)), ((12.5, 2.48), (12.5, 3.52))):
        arrow(ax, p0, p1, color=SOFT, lw=1.6)
    cx, cy = 13.7, 3.0
    raw_text(ax, cx, cy + 0.12, 'scene["robot"]', 11, GOLD, "bold", family=MONO, z=7)
    text(ax, cx, cy - 0.25, "每 0.005 s 一轮", 11, SOFT, z=7)
    save(fig, "6-00-封面", png_dir)


# ---------- 第 7 章：一份环境配置组合八个配置 ----------

def cover7(png_dir):
    fig, ax = frame(7, "组合环境配置", "八个配置怎样组合成一个训练任务",
                    [("G1VelocityEnvCfg", SIM), ("__post_init__", TASK), ("play_mode", LEARN)])
    cx, cy = 12.3, 3.0
    names = ["scene", "commands", "actions", "observations", "rewards", "terminations", "events", "curriculum"]
    for i, n in enumerate(names):
        col, row = i % 2, i // 2
        x, y = cx - 2.6 + col * 5.2, cy + 1.5 - row * 1.0
        ax.plot([cx + (-1.2 if col == 0 else 1.2), x + (0.95 if col == 0 else -0.95)], [cy, y], color=GRID, lw=1.3, zorder=2)
        rbox(ax, x - 0.95, y - 0.27, 1.9, 0.54, TASK if i else SIM, r=0.24, z=4)
        raw_text(ax, x, y, n, 11, "white", "bold", family=MONO, z=6)
    rbox(ax, cx - 1.2, cy - 0.55, 2.4, 1.1, "#0b1424", GOLD, lw=1.8, r=0.14, z=5)
    raw_text(ax, cx, cy + 0.17, "env_cfg.py", 13, "white", "bold", family=MONO, z=7)
    text(ax, cx, cy - 0.22, "0.005 s × 4 = 0.02 s", 11, SOFT, z=7)
    save(fig, "7-00-封面", png_dir)


# ---------- 第 9 章：地形块、重叠的环境原点、扫描射线 ----------

def cover9(png_dir):
    fig, ax = frame(9, "组织场景：地图、多台 G1 与传感器", "多台 G1 放在哪里，地图和传感器从哪来",
                    [("场景路径", SIM), ("地形与环境原点", TASK), ("传感器", LEARN)])
    # 透视地面：远处窄、近处宽，划成一块块地形
    top, bot, ytop = (9.6, 15.4), (8.6, 16.0), 3.2

    def proj(u, v):  # u: 0..1 横向，v: 0（近）..1（远）
        t = v ** 0.8
        xl = bot[0] + (top[0] - bot[0]) * t
        xr = bot[1] + (top[1] - bot[1]) * t
        return xl + (xr - xl) * u, 0.35 + (ytop - 0.35) * t

    nu, nv = 6, 4
    for i in range(nu):
        for j in range(nv):
            q = [proj(i / nu, j / nv), proj((i + 1) / nu, j / nv), proj((i + 1) / nu, (j + 1) / nv),
                 proj(i / nu, (j + 1) / nv)]
            fc = "#22406b" if (i + j) % 2 else "#1d375d"
            ax.add_patch(matplotlib.patches.Polygon(q, fc=fc, ec=GRID, lw=1.0, zorder=1))
    # 每块地形中心是一个原点，多台 G1 重叠站在上面
    rng = np.random.default_rng(3)
    spots = [(1, 2), (4, 3), (2, 0), (4, 1), (0, 1), (5, 0), (3, 2)]
    for i, j in sorted(spots, key=lambda p: -p[1]):
        ox, oy = proj((i + 0.5) / nu, (j + 0.5) / nv)
        sc = 0.9 - 0.13 * j
        ax.add_patch(matplotlib.patches.Ellipse((ox, oy), 0.35 * sc, 0.1 * sc, fc=GOLD, alpha=0.7, zorder=2))
        for k in range(3):
            g1_render.place(ax, ox + 0.07 * (k - 1) * sc, oy - 0.02, 1.15 * sc,
                            g1_render.walk(float(rng.choice([-1.2, -0.4, 0.4, 1.2]))), azim=-40,
                            px=int(330 * sc), alpha=0.45 + 0.275 * k, z=5 + 4 * (nv - j))
    # 一台的高度扫描：骨盆上方一圈射线打到地面
    ox, oy = proj(2.5 / nu, 0.5 / nv)
    for dx in np.linspace(-0.55, 0.55, 7):
        ax.plot([ox + dx * 0.3, ox + dx], [oy + 1.6, oy - 0.05], color=SIM, lw=0.9, alpha=0.8, zorder=3)
        ax.add_patch(matplotlib.patches.Circle((ox + dx, oy - 0.05), 0.035, fc=SIM, zorder=4))
    save(fig, "9-00-封面", png_dir)


# ---------- 第 8 章：环境对象与它的管理器 ----------

def cover8(png_dir):
    fig, ax = frame(8, "Manager-based 环境怎样运转", "从任务 ID 到每个环境步，框架按什么顺序执行",
                    [("构造顺序", SIM), ("step()", TASK), ("回合重置", LEARN)])
    cx, cy, r = 12.3, 3.0, 2.3
    names = ["命令", "动作", "观测", "奖励", "终止", "事件", "课程"]
    cols = [TASK, TASK, TASK, TASK, TASK, LEARN, LEARN]
    for i, (n, c) in enumerate(zip(names, cols)):
        a = np.pi / 2 - i * 2 * np.pi / len(names)
        x, y = cx + r * np.cos(a), cy + r * np.sin(a)
        ax.plot([cx, x], [cy, y], color=GRID, lw=1.5, zorder=2)
        rbox(ax, x - 0.62, y - 0.3, 1.24, 0.6, c, r=0.28, z=4)
        text(ax, x, y, n, 14, "white", "bold")
    rbox(ax, cx - 1.35, cy - 0.5, 2.7, 1.0, "#0b1424", GOLD, lw=1.8, r=0.14, z=5)
    raw_text(ax, cx, cy + 0.17, "ManagerBasedRLEnv", 12, "white", "bold", family=MONO, z=7)
    text(ax, cx, cy - 0.22, "按顺序调用各管理器", 11, SOFT, z=7)
    save(fig, "8-00-封面", png_dir)


# ---------- 第 8—13 章 ----------

def cover10(png_dir):
    fig, ax = frame(10, "命令：速度目标怎样产生", "策略要跟踪的速度目标从哪来，什么时候换",
                    [("机体坐标系", SIM), ("每 10 s 重采样", TASK), ("ranges · limit_ranges", LEARN)])
    cx, cy = 12.0, 2.6
    g1_render.place(ax, cx, cy - 1.05, 3.3, g1_render.walk(0.9), azim=-62)
    arrow(ax, (cx, cy - 1.1), (cx + 2.6, cy - 1.1), color=TASK, lw=4, ms=26)
    text(ax, cx + 2.7, cy - 0.75, "前后 0.5 m/s", 13, TASK, "bold", ha="left")
    arrow(ax, (cx, cy - 1.1), (cx - 1.4, cy - 0.45), color=SIM, lw=4, ms=26)
    text(ax, cx - 1.5, cy - 0.15, "侧向", 13, SIM, "bold", ha="right")
    arrow(ax, (cx + 0.9, cy + 2.35), (cx - 0.9, cy + 2.35), color=GOLD, lw=3.5, ms=24, rad=0.5)
    text(ax, cx, cy + 2.95, "转向 rad/s", 13, GOLD, "bold")
    save(fig, "10-00-封面", png_dir)


def cover11(png_dir):
    fig, ax = frame(11, "动作：从网络输出到关节目标", "29 个数怎样变成关节目标和力矩",
                    [("scale 0.25", SIM), ("默认角偏置", TASK), ("隐式 PD", LEARN)])
    rng = np.random.default_rng(5)
    vals = rng.normal(0, 0.6, 29)
    x0, y0, bw = 9.0, 3.0, 0.2
    for i, v in enumerate(vals):
        c = GOLD if i == 9 else "#4d6f9e"
        h = float(np.clip(v, -1.6, 1.6))
        ax.add_patch(matplotlib.patches.Rectangle((x0 + i * (bw + 0.03), y0), bw, h, fc=c, ec="none", zorder=3))
    ax.plot([x0 - 0.1, x0 + 29 * (bw + 0.03)], [y0, y0], color=SOFT, lw=1)
    text(ax, x0, 5.2, "策略输出：29 个数", 13, SOFT, ha="left")
    kx = x0 + 9 * (bw + 0.03) + bw / 2
    arrow(ax, (kx, y0 - 0.2), (kx, 1.6), color=GOLD, lw=2, ms=16)
    rbox(ax, kx - 1.6, 0.55, 3.6, 1.0, "#0b1424", GOLD, lw=1.5, r=0.12, z=4)
    text(ax, kx + 0.2, 1.2, "第 9 列：左膝", 12, GOLD, "bold", z=6)
    text(ax, kx + 0.2, 0.85, "0.3 + 0.25 × a  rad", 12, PALE, z=6)
    save(fig, "11-00-封面", png_dir)


def cover12(png_dir):
    fig, ax = frame(12, "观测：策略和价值网络看到什么", "480 维与 495 维是怎样算出来的",
                    [("policy 480", SIM), ("critic 495", TASK), ("5 帧历史", LEARN)])
    blocks = [(3, TASK), (3, SIM), (3, GOLD), (29, LEARN), (29, "#e07a5f"), (29, "#2a9d8f")]
    x0, y0, cw, ch = 9.0, 0.8, 0.064, 0.82
    for f in range(5):
        x = x0
        y = y0 + (4 - f) * (ch + 0.12)
        for d, c in blocks:
            ax.add_patch(matplotlib.patches.Rectangle((x, y), d * cw - 0.02, ch, fc=c, ec="none",
                                                      alpha=0.45 + 0.13 * f, zorder=3))
            x += d * cw
        text(ax, x + 0.15, y + ch / 2, ["t−4", "t−3", "t−2", "t−1", "当前"][f], 11, SOFT, ha="left")
    text(ax, x0, 5.6, "每帧 96 维 × 5 帧", 13, SOFT, ha="left")
    save(fig, "12-00-封面", png_dir)


def cover13(png_dir):
    fig, ax = frame(13, "奖励：怎样评价一步", "19 项奖励各怎样计算",
                    [("跟踪与存活", SIM), ("惩罚项", TASK), ("步态与抬脚", LEARN)])
    w = [1.0, 0.5, 0.15, -2.0, -0.05, -0.001, -2.5e-7, -0.05, -5.0, -2e-5, -0.1, -1.0, -1.0, -5.0, -10.0,
         0.5, -0.2, 1.0, -1.0]
    x0, y0, bw = 9.0, 3.0, 0.3
    for i, v in enumerate(w):
        h = float(np.sign(v) * np.log10(1 + abs(v) * 100) * 0.55)
        c = SIM if v > 0 else TASK
        ax.add_patch(matplotlib.patches.Rectangle((x0 + i * (bw + 0.05), y0), bw, h, fc=c, ec="none", zorder=3))
    ax.plot([x0 - 0.1, x0 + 19 * (bw + 0.05)], [y0, y0], color=SOFT, lw=1)
    text(ax, x0, 5.3, "19 项权重（对数刻度示意）：正为奖励，负为惩罚", 12, SOFT, ha="left")
    text(ax, x0, 0.55, "一步奖励 = Σ 原始值 × 权重 × 0.02 s", 13, PALE, ha="left")
    save(fig, "13-00-封面", png_dir)


def cover14(png_dir):
    fig, ax = frame(14, "终止与事件", "回合何时结束，什么时候改动机器人",
                    [("超时 · 失败", SIM), ("startup · reset", TASK), ("推扰", LEARN)])
    x0, x1, y = 9.0, 15.4, 2.6
    rbox(ax, x0, y - 0.3, x1 - x0, 0.6, CARD, "#3a5a88", lw=1.2, r=0.1, z=2)
    ax.add_patch(matplotlib.patches.Circle((x0, y), 0.22, fc=SIM, ec="none", zorder=4))
    ax.add_patch(matplotlib.patches.Circle((x1, y), 0.22, fc=PALE, ec="none", zorder=4))
    for k in (1, 2, 3):
        xx = x0 + (x1 - x0) * k / 4
        arrow(ax, (xx, y + 1.5), (xx, y + 0.4), color=TASK, lw=3, ms=22)
        text(ax, xx, y + 1.85, f"{5 * k} s", 13, TASK, "bold")
    text(ax, x0, y - 0.75, "重置：初态", 12, SIM, ha="left")
    text(ax, x1, y - 0.75, "20 s 超时", 12, PALE, ha="right")
    text(ax, (x0 + x1) / 2, 0.9, "倒下（根部 < 0.2 m）或倾斜 > 0.8 rad：提前结束", 12, SOFT)
    save(fig, "14-00-封面", png_dir)


def cover15(png_dir):
    fig, ax = frame(15, "课程：难度怎样随表现变化", "训练难度什么时候变、按什么规则变",
                    [("地形等级", SIM), ("速度范围", TASK), ("limit_ranges", LEARN)])
    x0, y0, sw, sh = 9.2, 0.8, 0.62, 0.42
    for k in range(10):
        rbox(ax, x0 + k * sw, y0, sw - 0.06, 0.4 + k * sh, TASK if k < 9 else GOLD, r=0.04, z=3)
    text(ax, x0 + 9 * sw + sw / 2, y0 + 0.4 + 9 * sh + 0.3, "1.0 m/s", 13, GOLD, "bold")
    text(ax, x0, y0 + 0.4 + 0.35, "0.1", 12, PALE, ha="left")
    text(ax, x0, 5.6, "成绩 > 0.8 时，前后上界 +0.1 m/s", 13, SOFT, ha="left")
    save(fig, "15-00-封面", png_dir)


# ---------- 第 14—17 章 ----------

def cover16(png_dir):
    fig, ax = frame(16, "PPO 与 RSL-RL 配置", "一次训练迭代里谁采数据、怎样更新网络",
                    [("24 步 × 4096", SIM), ("512-256-128", TASK), ("clip 0.2", LEARN)])
    layers = [6, 9, 7, 5, 4]
    xs = np.linspace(9.3, 15.0, len(layers))
    pts = []
    for x, n in zip(xs, layers):
        ys = np.linspace(3.0 - 0.42 * (n - 1) / 2, 3.0 + 0.42 * (n - 1) / 2, n)
        pts.append([(x, y) for y in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=GRID, lw=0.6, zorder=1)
    for i, col in enumerate(pts):
        c = SIM if i == 0 else (GOLD if i == len(pts) - 1 else PALE)
        for p in col:
            ax.add_patch(matplotlib.patches.Circle(p, 0.12, fc=c, ec="none", zorder=3))
    text(ax, xs[0], 0.9, "观测 480", 12, SIM, "bold")
    text(ax, xs[-1], 0.9, "动作 29", 12, GOLD, "bold")
    save(fig, "16-00-封面", png_dir)


def cover17(png_dir):
    fig, ax = frame(17, "训练链路：从命令到 learn", "一条训练命令之后，每一步由谁执行",
                    [("train.sh", SIM), ("run_train_cli", TASK), ("OnPolicyRunner", LEARN)])
    names = ["train.sh", "train.py", "run_train_cli", "RSL-RL 后端", "runner.learn"]
    for i, n in enumerate(names):
        y = 5.0 - i * 1.0
        x = 9.3 + i * 0.55
        rbox(ax, x, y - 0.32, 4.0, 0.64, CARD, GOLD if i == 4 else "#3a5a88", lw=1.4, r=0.12, z=3)
        raw_text(ax, x + 2.0, y, n, 13, "white", "bold", family=MONO if i < 3 or i == 4 else None, z=5)
        if i < 4:
            arrow(ax, (x + 0.4, y - 0.34), (x + 0.95, y - 0.66), color=GOLD, lw=1.8, ms=14)
    save(fig, "17-00-封面", png_dir)


def cover18(png_dir):
    fig, ax = frame(18, "策略演示与导出", "加载检查点运行，导出可在仿真外使用的网络",
                    [("play", SIM), ("TorchScript", TASK), ("ONNX", LEARN)])
    rbox(ax, 9.2, 2.0, 2.6, 2.0, CARD, "#3a5a88", lw=1.4, r=0.14, z=3)
    raw_text(ax, 10.5, 3.25, "model_9998.pt", 12, "white", "bold", family=MONO, z=5)
    text(ax, 10.5, 2.65, "检查点", 12, SOFT, z=5)
    arrow(ax, (11.95, 3.0), (12.75, 3.0), color=GOLD, lw=2.5, ms=20)
    for i, (n, c) in enumerate([("policy.pt", TASK), ("policy.onnx", LEARN)]):
        y = 3.75 - i * 1.5
        rbox(ax, 12.9, y - 0.45, 2.7, 0.9, c, r=0.14, z=3)
        raw_text(ax, 14.25, y, n, 13, "white", "bold", family=MONO, z=5)
    text(ax, 12.4, 0.8, "输入 480 维观测 → 输出 29 维动作", 12, SOFT)
    save(fig, "18-00-封面", png_dir)


def cover19(png_dir):
    fig, ax = frame(19, "评估：怎样判断 G1 策略好不好用", "定量压测、跨引擎 Sim2Sim 与真机验证",
                    [("定量评测", SIM), ("Sim2Sim", TASK), ("Sim2Real", LEARN)])
    vals = [(0.50, "2999 轮"), (0.50, "4000 轮"), (0.10, "4500 轮"), (0.06, "9998 轮")]
    for i, (v, n) in enumerate(vals):
        x = 9.4 + i * 1.5
        c = SIM if v <= 0.10 else "#4d6f9e"
        h = max(0.32, v * 7.2)
        rbox(ax, x, 0.9, 1.05, h, c, r=0.06, z=3)
        text(ax, x + 0.525, 0.9 + h + 0.25, f"{v:.2f}", 13, PALE, "bold")
        text(ax, x + 0.525, 0.55, n, 12, SOFT)
    ax.plot([9.2, 15.3], [0.9, 0.9], color=SOFT, lw=1)
    text(ax, 9.2, 5.45, "水平速度误差 (m/s)：命令前进 0.5 m/s，越低越好", 12, SOFT, ha="left")
    save(fig, "19-00-封面", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (cover2, cover3, cover4, cover5, cover6, cover7, cover8, cover9, cover10, cover11, cover12, cover13, cover14, cover15, cover16, cover17, cover18, cover19):
        f(args.png)


if __name__ == "__main__":
    main()
