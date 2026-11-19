"""生成第 7 章的示意图，绘图工具与配色沿用第 1 章的脚本。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch7_figures.py [--png 预览目录]

顺序按本地 Isaac Lab v3.0.0 的 ManagerBasedEnv / ManagerBasedRLEnv 源码。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_ch1_figures import (  # noqa: E402
    BG, GOLD, INK, LEARN, LEARN_L, LINE, MUTED, PANEL, SIM, SIM_L, TASK, TASK_L,
    arrow, canvas, rbox, save, text,
)


def step_box(ax, x, y, w, h, title, sub, fc, ec, num=None):
    rbox(ax, x, y, w, h, fc, ec, lw=1.6, r=0.1, z=3)
    text(ax, x + w / 2, y + h * 0.63, title, 12.5, INK, "bold")
    if sub:
        text(ax, x + w / 2, y + h * 0.3, sub, 10.5, MUTED)
    if num is not None:
        ax.add_patch(__import__("matplotlib").patches.Circle((x + 0.05, y + h - 0.05), 0.2, fc=ec, ec="none",
                                                             zorder=5))
        text(ax, x + 0.05, y + h - 0.05, str(num), 10.5, "white", "bold", z=6)


# ---------- 构造顺序 ----------

def construction(png_dir):
    """编号与正文第 2 节的表一致（第 1 步建计数缓冲，图中省略）。"""
    W, H = 15.5, 4.9
    fig, ax = canvas(W, H)
    w, h, gap = 1.95, 1.15, 0.28
    y1, y2 = 2.85, 0.75
    x = 0.3
    for n, (t, s_) in enumerate([("仿真上下文", "sim"), ("场景", "scene"), ("事件管理器", "prestartup")], start=2):
        step_box(ax, x, y1, w, h, t, s_, PANEL, MUTED, n)
        x += w
        if n < 4:
            arrow(ax, (x + 0.03, y1 + h / 2), (x + gap - 0.03, y1 + h / 2), MUTED, lw=1.5, ms=12)
            x += gap
    # sim.reset 分隔线
    xr = x + 0.6
    ax.plot([xr, xr], [0.35, 4.3], color=TASK, lw=2.2, ls="--", zorder=1)
    rbox(ax, xr - 0.8, 4.15, 1.6, 0.5, TASK, r=0.12, z=4)
    text(ax, xr, 4.4, "5  sim.reset()", 11.5, "white", "bold")
    text(ax, xr, 0.15, "物理开始运行，句柄可用", 10.5, TASK)
    arrow(ax, (x + 0.03, y1 + h / 2), (xr + 0.55, y1 + h / 2), MUTED, lw=1.5, ms=12)
    x = xr + 0.6
    after1 = [("命令管理器", "commands"), ("录制 · 动作 · 观测", "三个管理器"), ("终止 · 奖励 · 课程", "三个管理器")]
    for n, (t, s_) in enumerate(after1, start=6):
        step_box(ax, x, y1, w, h, t, s_, SIM_L, SIM, n)
        x += w
        if n < 8:
            arrow(ax, (x + 0.03, y1 + h / 2), (x + gap - 0.03, y1 + h / 2), SIM, lw=1.5, ms=12)
            x += gap
    xa = x - w
    arrow(ax, (xa + w / 2, y1 - 0.03), (xa + w / 2, y2 + h + 0.03), SIM, lw=1.5, ms=12)
    step_box(ax, xa, y2, w, h, "观测、动作空间", "按维度生成", SIM_L, SIM, 9)
    xb = xa - gap - w
    arrow(ax, (xa - 0.03, y2 + h / 2), (xb + w + 0.03, y2 + h / 2), SIM, lw=1.5, ms=12)
    step_box(ax, xb, y2, w, h, "startup 事件", "只执行一次", LEARN_L, LEARN, 10)
    text(ax, 0.3, 1.75, "构造前：配置对象已解析，命令行覆盖已写入", 11, MUTED, ha="left")
    text(ax, 0.3, 1.2, "构造后：调用一次 env.reset()，所有环境开始第一个回合", 11, MUTED, ha="left")
    save(fig, "7-01-构造顺序", png_dir)


# ---------- 一个环境步 ----------

def env_step(png_dir):
    W, H = 15.5, 4.7
    fig, ax = canvas(W, H)
    y, h = 1.85, 1.2
    step_box(ax, 0.3, y, 1.5, h, "处理动作", "每步一次", TASK_L, TASK, 1)
    # 2 物理步
    px, pw = 2.05, 3.6
    rbox(ax, px, y - 0.35, pw, h + 0.7, PANEL, SIM, lw=1.6, r=0.12, z=2)
    text(ax, px + pw / 2, y + h + 0.17, "4 个物理步，同一组目标", 11, SIM, "bold")
    for k in range(4):
        rbox(ax, px + 0.2 + k * 0.82, y + 0.12, 0.72, 0.82, SIM_L, SIM, lw=1.2, r=0.08, z=3)
        text(ax, px + 0.56 + k * 0.82, y + 0.53, "0.005 s", 9, SIM)
    text(ax, px + pw / 2, y - 0.15, "写入目标 → 推进 → 读回状态", 9.5, MUTED)
    ax.add_patch(__import__("matplotlib").patches.Circle((px + 0.05, y + h + 0.3), 0.2, fc=SIM, ec="none", zorder=5))
    text(ax, px + 0.05, y + h + 0.3, "2", 10.5, "white", "bold", z=6)
    arrow(ax, (1.83, y + h / 2), (px - 0.03, y + h / 2), INK, lw=1.4, ms=11)
    seq = [("终止", "失败 / 超时", TASK_L, TASK), ("奖励", "加权求和", TASK_L, TASK),
           ("重置", "仅结束的环境", LEARN_L, LEARN), ("命令", "到时重采样", TASK_L, TASK),
           ("定时事件", "到时推扰", LEARN_L, LEARN), ("观测", "加入历史", TASK_L, TASK)]
    x0, w, gap = 5.95, 1.15, 0.28
    x = x0
    for i, (t, s_, fc, ec) in enumerate(seq):
        arrow(ax, (x - gap + 0.02, y + h / 2), (x - 0.03, y + h / 2), INK, lw=1.4, ms=11)
        step_box(ax, x, y, w, h, t, s_, fc, ec, i + 4)
        x += w + gap
    text(ax, x0, y + h + 0.55, "3  计数：回合步数 +1", 10.5, MUTED, ha="left")
    ax.plot([x0, x0 + 2 * w + gap], [y - 0.25, y - 0.25], color=TASK, lw=2)
    text(ax, x0 + w + gap / 2, y - 0.55, "同一份状态，重置之前", 10.5, TASK)
    xc = x0 + 3 * (w + gap)
    text(ax, xc + w / 2, y - 0.55, "本步奖励用旧命令", 10.5, MUTED)
    xo = x0 + 5 * (w + gap)
    arrow(ax, (xo + w / 2, y - 0.05), (xo + w / 2, 0.45), TASK, lw=1.6, ms=12)
    text(ax, xo + w / 2 - 0.15, 0.4, "返回，供下一次动作使用", 10.5, TASK, ha="right")
    text(ax, W / 2, H - 0.35, "step(action) 内部的顺序（一个环境步 0.02 s）", 15, INK, "bold")
    save(fig, "7-02-一个环境步", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (construction, env_step):
        f(args.png)


if __name__ == "__main__":
    main()
