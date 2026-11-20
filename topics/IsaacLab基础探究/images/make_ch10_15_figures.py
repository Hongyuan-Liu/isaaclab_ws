"""生成第 10—15 章的示意图，绘图工具与配色沿用第 1 章的脚本。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch8_13_figures.py [--png 预览目录]

图中数值取自本例配置（commands/actions/observations/rewards/events/curriculum_cfg.py）。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from matplotlib.patches import Circle, Rectangle  # noqa: E402

from make_ch1_figures import (  # noqa: E402
    BG, GOLD, INK, LEARN, LEARN_L, LINE, MUTED, PANEL, SIM, SIM_L, TASK, TASK_L,
    arrow, canvas, rbox, save, text,
)


def axis_ticks(ax, x0, x1, t0, t1, y, step, unit="s"):
    ax.plot([x0, x1], [y, y], color=MUTED, lw=1.2, zorder=1)
    t = t0
    while t <= t1 + 1e-9:
        x = x0 + (x1 - x0) * (t - t0) / (t1 - t0)
        ax.plot([x, x], [y - 0.06, y + 0.06], color=MUTED, lw=1.2)
        text(ax, x, y - 0.28, f"{t:g}", 10, MUTED)
        t += step
    text(ax, x1 + 0.25, y - 0.28, unit, 10, MUTED, ha="left")


# ---------- 第 10 章：命令时间线 ----------

def command_timeline(png_dir):
    W, H = 15, 4.8
    fig, ax = canvas(W, H)
    x0, x1, T = 2.4, 14.2, 30.0
    X = lambda t: x0 + (x1 - x0) * t / T  # noqa: E731
    rows = [
        ("环境 A", 3.7, [(0, 20, "回合 1"), (20, 30, "回合 2")], [0, 10, 20], []),
        ("环境 B", 2.6, [(0, 7, "回合 1"), (7, 27, "回合 2"), (27, 30, "")], [0, 7, 17, 27], [7]),
        ("环境 C", 1.5, [(0, 20, "回合 1"), (20, 30, "回合 2")], [0, 10, 20], []),
    ]
    for name, y, eps, res, fails in rows:
        text(ax, x0 - 0.3, y, name, 12.5, INK, ha="right")
        for a, b, lab in eps:
            rbox(ax, X(a) + 0.02, y - 0.22, X(b) - X(a) - 0.04, 0.44, PANEL, LINE, lw=1, r=0.08, z=1)
            if lab:
                text(ax, (X(a) + X(b)) / 2, y + 0.38, lab, 9.5, MUTED)
        for t in res:
            ax.add_patch(Circle((X(t), y), 0.13, fc=TASK, ec="white", lw=1.2, zorder=4))
        for t in fails:
            text(ax, X(t) - 0.05, y - 0.48, "倒下", 9.5, LEARN)
    # C 在 10 s 那次被抽中为站立
    rbox(ax, X(10), 1.5 - 0.22, X(20) - X(10), 0.44, LEARN_L, LEARN, lw=1, r=0.08, z=2)
    text(ax, (X(10) + X(20)) / 2, 1.5, "站立命令（全 0）", 10, LEARN)
    axis_ticks(ax, x0, x1, 0, 30, 0.75, 5)
    ax.add_patch(Circle((2.6, H - 0.4), 0.13, fc=TASK, ec="white", zorder=4))
    text(ax, 2.85, H - 0.4, "重采样：重置时立即一次，此后每隔 10 s 一次；各环境独立计时", 11.5, INK, ha="left")
    save(fig, "10-01-命令时间线", png_dir)


# ---------- 第 11 章：动作链路 ----------

def action_chain(png_dir):
    W, H = 15.5, 4.6
    fig, ax = canvas(W, H)
    steps = [
        ("原始动作", "策略输出\n不限范围", "1", TASK_L, TASK),
        ("换算目标", "0.25 × a + 默认角\n每环境步一次", "0.55 rad", TASK_L, TASK),
        ("写入目标", "每物理步一次\n4 步同一目标", "0.55 rad", SIM_L, SIM),
        ("PhysX 求解 PD", "150 × (目标 − 角)\n+ 4 × (0 − 角速度)", "≤ 139 N·m", SIM_L, SIM),
        ("实际角度", "受负载、硬限位\n−0.087～2.880 rad", "不一定 0.55", SIM_L, SIM),
    ]
    w, h, gap, x = 2.6, 2.1, 0.42, 0.35
    y = 1.0
    for i, (t, sub, val, fc, ec) in enumerate(steps):
        rbox(ax, x, y, w, h, fc, ec, lw=1.6, r=0.1, z=3)
        text(ax, x + w / 2, y + h - 0.35, t, 13, INK, "bold")
        text(ax, x + w / 2, y + h / 2 - 0.12, sub, 10.5, MUTED, linespacing=1.5)
        rbox(ax, x + 0.35, y + 0.12, w - 0.7, 0.42, BG, ec, lw=1.1, r=0.1, z=4)
        text(ax, x + w / 2, y + 0.33, val, 11, ec, "bold")
        if i < len(steps) - 1:
            arrow(ax, (x + w + 0.04, y + h / 2), (x + w + gap - 0.04, y + h / 2), INK, lw=1.5, ms=12)
        x += w + gap
    rbox(ax, 0.3, y - 0.2, 2 * w + gap + 0.1, h + 1.05, "none", TASK, lw=1.2, r=0.12, z=1, ls="--")
    rbox(ax, 0.35 + 2 * (w + gap) - 0.05, y - 0.2, 3 * w + 2 * gap + 0.1, h + 1.05, "none", SIM, lw=1.2, r=0.12, z=1,
         ls="--")
    text(ax, 0.3 + (2 * w + gap) / 2, y + h + 0.6, "动作项（Isaac Lab），每 0.02 s", 11.5, TASK, "bold")
    text(ax, 0.35 + 2 * (w + gap) + (3 * w + 2 * gap) / 2, y + h + 0.6, "执行器与物理（PhysX），每 0.005 s",
         11.5, SIM, "bold")
    text(ax, W / 2, 0.35, "左膝，动作为 1 时；本例不裁剪动作，目标可以超出关节限位，由硬限位挡住", 11, MUTED)
    save(fig, "11-01-动作链路", png_dir)


# ---------- 第 12 章：观测排布 ----------

def obs_layout(png_dir):
    W, H = 15.5, 4.8
    fig, ax = canvas(W, H)
    items = [("角速度", 15, TASK), ("重力方向", 15, SIM), ("目标速度", 15, GOLD),
             ("关节角差", 145, LEARN), ("关节角速度差", 145, TASK), ("上一步动作", 145, SIM)]
    x0, x1 = 0.5, 15.0
    scale = (x1 - x0) / 480
    y, h = 2.0, 0.9
    x = x0
    start = 1
    for name, d, c in items:
        w = d * scale
        rbox(ax, x, y, w, h, c, "white", lw=1.5, r=0.04, z=3, alpha=0.9)
        if d > 20:
            text(ax, x + w / 2, y + h / 2, f"{name}  {d} 维", 12, "white", "bold")
        else:
            k = [n for n, _, _ in items].index(name)
            ly = y + h + 0.25 + 0.42 * (2 - k)
            ax.plot([x + w / 2, x + w / 2], [y + h, ly - 0.15], color=c, lw=0.8)
            text(ax, x + w / 2 - 0.05, ly, f"{name} {d}", 10.5, c, "bold", ha="left")
        text(ax, x, y - 0.3, f"{start}", 9.5, MUTED)
        start += d
        x += w
    text(ax, x1, y - 0.3, "480", 9.5, MUTED)
    # 放大角速度的 15 维
    zx0, zw = 0.5, 15 * scale
    zy = 0.45
    seg = 5.0 / 5
    for k in range(5):
        rbox(ax, 4.2 + k * (seg + 0.08), zy, seg, 0.55, TASK_L, TASK, lw=1, r=0.05, z=3)
        text(ax, 4.2 + k * (seg + 0.08) + seg / 2, zy + 0.27, ["t−4", "t−3", "t−2", "t−1", "当前"][k], 10, TASK)
    ax.plot([zx0, 4.2], [y, zy + 0.55], color=TASK, lw=0.9, ls=":")
    ax.plot([zx0 + zw, 4.2 + 5 * (seg + 0.08) - 0.08], [y, zy + 0.55], color=TASK, lw=0.9, ls=":")
    text(ax, 9.9, zy + 0.27, "每项内部 5 帧从旧到新，每帧 3 维", 11, MUTED, ha="left")
    text(ax, W / 2, H - 0.35, "policy 组：6 项 × 5 帧 = 96 × 5 = 480 维（history_order = \"term\"）", 14, INK, "bold")
    save(fig, "12-01-观测排布", png_dir)


# ---------- 第 13 章：步态相位 ----------

def gait_phase(png_dir):
    W, H = 15, 4.3
    fig, ax = canvas(W, H)
    x0, x1, T = 2.0, 14.2, 1.6
    X = lambda t: x0 + (x1 - x0) * t / T  # noqa: E731

    def stance(t0):
        """返回 [0, T) 内期望着地的区间，相位偏移 t0（秒）。"""
        out = []
        k = -1
        while True:
            a = k * 0.8 - t0
            b = a + 0.44
            if a >= T:
                break
            a2, b2 = max(a, 0), min(b, T)
            if b2 > a2:
                out.append((a2, b2))
            k += 1
        return out

    for name, y, off, c, cl in [("左脚", 2.9, 0.0, TASK, TASK_L), ("右脚", 1.85, 0.4, LEARN, LEARN_L)]:
        text(ax, x0 - 0.3, y, name, 12.5, INK, ha="right")
        ax.add_patch(Rectangle((X(0), y - 0.25), X(T) - X(0), 0.5, fc=PANEL, ec=LINE, lw=1, zorder=1))
        for a, b in stance(off):
            ax.add_patch(Rectangle((X(a), y - 0.25), X(b) - X(a), 0.5, fc=c, ec="white", lw=1, zorder=2))
            text(ax, (X(a) + X(b)) / 2, y, "着地", 10.5, "white", "bold", z=6)
    for a in (0.0, 0.4, 0.8, 1.2):
        ax.add_patch(Rectangle((X(a), 1.55), X(a + 0.04) - X(a), 1.65, fc=GOLD, alpha=0.35, ec="none", zorder=3))
    axis_ticks(ax, x0, x1, 0, 1.6, 1.0, 0.2)
    text(ax, W / 2, H - 0.35, "期望接触：周期 0.8 s，每只脚着地 0.44 s（55%），右脚晚半个周期", 13.5, INK, "bold")
    text(ax, X(0.42), 3.45, "双脚支撑 0.04 s", 10, GOLD)
    save(fig, "13-01-步态相位", png_dir)


# ---------- 第 14 章：事件时机 ----------

def event_timing(png_dir):
    W, H = 15, 4.0
    fig, ax = canvas(W, H)
    x0, x1, T = 3.2, 14.3, 20.0
    X = lambda t: x0 + (x1 - x0) * t / T  # noqa: E731
    rbox(ax, 0.3, 1.25, 2.4, 1.5, LEARN_L, LEARN, lw=1.5, r=0.1)
    text(ax, 1.5, 2.25, "构造时一次", 12, LEARN, "bold")
    text(ax, 1.5, 1.75, "material\ntorso_mass", 10, MUTED, linespacing=1.4)
    ax.add_patch(Rectangle((X(0), 1.75), X(T) - X(0), 0.5, fc=PANEL, ec=LINE, lw=1, zorder=1))
    text(ax, (X(0) + X(T)) / 2, 2.0, "一个完整回合 20 s", 11, MUTED)
    ax.add_patch(Circle((X(0), 2.0), 0.16, fc=SIM, ec="white", zorder=4))
    text(ax, X(0), 2.75, "重置事件", 10.5, SIM, "bold")
    text(ax, X(0), 2.45, "初态", 9.5, SIM)
    for t in (5, 10, 15):
        arrow(ax, (X(t), 3.0), (X(t), 2.3), TASK, lw=2, ms=14)
        text(ax, X(t), 3.25, "推扰", 10.5, TASK, "bold")
    ax.add_patch(Circle((X(20), 2.0), 0.16, fc=INK, ec="white", zorder=4))
    text(ax, X(20), 2.75, "超时 → 重置", 10.5, INK, "bold")
    text(ax, X(20), 2.45, "不推", 9.5, MUTED)
    axis_ticks(ax, x0, x1, 0, 20, 1.2, 5)
    save(fig, "14-01-事件时机", png_dir)


# ---------- 第 15 章：速度课程 ----------

def velocity_curriculum(png_dir):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 4.6))
    ax = fig.add_axes([0.08, 0.15, 0.62, 0.72])
    n = list(range(0, 10))
    m = n + [10]
    hx = [min(0.1 + 0.1 * k, 1.0) for k in m]
    lx = [max(-0.1 - 0.1 * k, -0.5) for k in m]
    hy = [min(0.1 + 0.1 * k, 0.3) for k in m]
    ax.step(m, hx, where="post", color=TASK, lw=2.4, label="前后上界")
    ax.step(m, lx, where="post", color=TASK, lw=2.4, ls="--", label="前后下界")
    ax.step(m, hy, where="post", color=SIM, lw=2.4, label="侧向上界（下界对称）")
    ax.axhline(0.1, color=LEARN, lw=1.6, ls=":", label="转向 ±0.1 rad/s，不变")
    ax.set_xlabel("达标并扩大的次数（每次至少相隔 1000 个环境步）", fontsize=11, color=INK)
    ax.set_ylabel("范围边界 (m/s)", fontsize=11, color=INK)
    ax.set_xticks(n)
    ax.set_xlim(-0.3, 9.7)
    ax.grid(color=LINE, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=11)
    fig.text(0.72, 0.32, "条件：成绩 > 0.8，且全局步数\n是 1000 的整数倍\n每次两端各 ±0.1 m/s，\n截到 limit_ranges",
             fontsize=11, color=MUTED, linespacing=1.5)
    save(fig, "15-01-速度课程", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (command_timeline, action_chain, obs_layout, gait_phase, event_timing, velocity_curriculum):
        f(args.png)


if __name__ == "__main__":
    main()
