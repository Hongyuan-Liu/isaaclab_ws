"""生成第 5、6、9 章的示意图，绘图工具与配色沿用第 1 章的脚本。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch5_6_figures.py [--png 预览目录]

第 6 章的左膝曲线数据取自 inspect_robot.py 在本机的实测输出（固定 / 浮动基座各一次）。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from make_ch1_figures import (  # noqa: E402
    BG, GOLD, INK, LEARN, LEARN_L, LINE, MUTED, PANEL, SIM, SIM_L, TASK, TASK_L,
    arrow, canvas, rbox, save, text,
)


# ---------- 第 5 章 ----------

def knee_sources(png_dir):
    W, H = 15, 5.4
    fig, ax = canvas(W, H)
    cols = [
        ("模型自带（USD）", MUTED, PANEL, ["限位 −5° ～ 165°", "刚度 230.09、阻尼 0.092", "力矩上限 139 N·m", "速度上限 20 rad/s"]),
        ("资产配置（g1.py）", TASK, TASK_L, ["限位：未写", "刚度 150、阻尼 4", "力矩上限 139 N·m", "速度上限 20 rad/s", "armature 0.01"]),
        ("仿真采用", SIM, SIM_L, ["限位 −0.087 ～ 2.880 rad", "刚度 150、阻尼 4", "力矩上限 139 N·m", "速度上限 20 rad/s", "armature 0.01"]),
    ]
    bw = 4.3
    for i, (t, c, cl, items) in enumerate(cols):
        x = 0.4 + i * (bw + 0.6)
        rbox(ax, x, 0.4, bw, 4.25, cl, c if c != MUTED else LINE, lw=2)
        text(ax, x + bw / 2, 4.2, t, 15, c if c != MUTED else INK, "bold")
        for k, s in enumerate(items):
            text(ax, x + bw / 2, 3.45 - k * 0.6, s, 12.5, INK)
        if i < 2:
            arrow(ax, (x + bw + 0.05, 2.5), (x + bw + 0.55, 2.5), INK, 1.8, ms=13)
    text(ax, W / 2, H - 0.3, "左膝：资产配置写了的覆盖模型，没写的沿用模型", 13, MUTED)
    save(fig, "5-01-左膝参数来源", png_dir)


def knee_response(png_dir):
    t = [0.0, 0.2, 0.205, 0.4, 0.6, 0.8, 1.0, 1.2]
    fixed = [0.3, 0.2968, 0.3043, 0.4940, 0.4915, 0.4864, 0.4933, 0.4897]
    floating = [0.3, 0.3574, 0.3629, 0.5374, 0.5422, 0.5529, 0.5430, 0.5060]
    fig = plt.figure(figsize=(12, 5.2))
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.08, 0.13, 0.62, 0.78])
    ax.step([0, 0.2, 1.2], [0.3, 0.5, 0.5], where="post", color=INK, lw=2, ls="--", label="目标角")
    ax.plot(t, fixed, color=SIM, lw=2.4, marker="o", ms=6, label="固定基座：实际角")
    ax.plot(t, floating, color=TASK, lw=2.4, marker="s", ms=6, label="浮动基座：实际角")
    ax.axvline(0.2, color=LINE, lw=1.2)
    ax.set_xlim(-0.03, 1.23)
    ax.set_ylim(0.25, 0.6)
    ax.set_xlabel("仿真时间（s）", fontsize=12, color=INK)
    ax.set_ylabel("左膝角（rad）", fontsize=12, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(axis="y", color=LINE, lw=0.8, alpha=0.6)
    ax.legend(frameon=False, fontsize=11.5, loc="lower right")
    ax.text(0.205, 0.585, "0.2 s：目标 0.3 → 0.5", fontsize=11, color=MUTED, va="top")
    # 右侧说明
    nx = fig.add_axes([0.73, 0.13, 0.25, 0.78])
    nx.axis("off")
    notes = [(SIM, "固定基座", "负载只有小腿自重：\n略低于目标，误差约 0.01 rad"),
             (TASK, "浮动基座", "体重压在腿上：改目标前\n已弯到 0.357 rad；之后\n在目标上下来回变化")]
    y = 0.95
    for c, title, body in notes:
        nx.text(0.0, y, title, fontsize=13, color=c, fontweight="bold", va="top")
        nx.text(0.0, y - 0.08, body, fontsize=11.5, color=INK, va="top", linespacing=1.5)
        y -= 0.42
    nx.text(0.0, 0.05, "折线只连接脚本打印的采样时刻\n两次都不能说明 G1 能站稳", fontsize=11, color=MUTED, va="bottom", linespacing=1.5)
    save(fig, "6-01-左膝实测响应", png_dir)


# ---------- 第 9 章 ----------

def terrain_origins(png_dir):
    W, H = 15, 7.0
    fig, ax = canvas(W, H)
    rows, cols = 9, 21
    cell = 0.42
    x0, y0 = 1.45, 1.35
    bw = 0.5
    rbox(ax, x0 - bw, y0 - bw, cols * cell + 2 * bw, rows * cell + 2 * bw, PANEL, LINE, lw=1.2, r=0.05)
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x0 + c * cell, y0 + r * cell), cell, cell, fc=BG, ec=LINE, lw=0.6, zorder=3))
            ax.add_patch(Circle((x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell), 0.035, fc=MUTED, ec="none", zorder=4))
    # 高亮一个原点
    hx, hy = x0 + 3.5 * cell, y0 + 6.5 * cell
    ax.add_patch(Circle((hx, hy), 0.11, fc=TASK, ec="none", zorder=5))
    text(ax, x0 + cols * cell / 2, y0 - bw - 0.3, "21 列：地形类型（按环境序号均分）", 11.5, INK)
    text(ax, x0 - bw - 0.35, y0 + rows * cell / 2, "9 行：难度等级", 11.5, INK, rotation=90)
    text(ax, x0 + cols * cell / 2, y0 + rows * cell + bw + 0.25, "每块 8 m × 8 m 平地，外围 20 m 边界", 11.5, MUTED)
    # 右侧放大
    px = 11.0
    rbox(ax, px, 1.35, 3.6, 4.6, TASK_L, TASK, lw=1.8)
    text(ax, px + 1.8, 5.45, "同一个原点上", 14, TASK, "bold")
    for k in range(5):
        ax.add_patch(Circle((px + 1.85 + (k - 2) * 0.12, 3.9 - k * 0.05), 0.32, fc="none", ec=TASK, lw=1.4, alpha=0.75, zorder=4))
    text(ax, px + 1.85, 2.6, "平均二十多台 G1 重叠", 11.5, INK)
    text(ax, px + 1.85, 1.7, "不同环境之间不碰撞", 11.5, SIM, "bold")
    arrow(ax, (hx + 0.12, hy), (px - 0.05, 3.9), TASK, 1.4, ms=11, rad=-0.15)
    text(ax, W / 2, 0.3, "环境原点取自地形块原点，所以 env_spacing 不决定实际间距", 12, MUTED)
    save(fig, "9-01-地图与环境原点", png_dir)


def timing(png_dir):
    W, H = 15, 4.6
    fig, ax = canvas(W, H)
    x0, x1 = 2.6, 14.4
    steps = 8  # 两个环境步
    dx = (x1 - x0) / steps
    rows = [("物理步 0.005 s", 3.6, SIM, 1), ("接触传感器", 2.75, SIM, 1),
            ("环境步 0.02 s", 1.9, TASK, 4), ("高度扫描 · 画面", 1.05, LEARN, 4)]
    for name, y, c, every in rows:
        text(ax, x0 - 0.35, y, name, 12, INK, ha="right")
        ax.plot([x0, x1], [y, y], color=LINE, lw=1.2, zorder=1)
        for k in range(steps + 1):
            if k % every == 0:
                ax.add_patch(Circle((x0 + k * dx, y), 0.12 if every == 1 else 0.18, fc=c, ec="none", zorder=3))
    for k in range(0, steps + 1, 4):
        ax.plot([x0 + k * dx, x0 + k * dx], [0.7, 4.0], color=TASK, lw=1.0, ls=":", zorder=0)
    text(ax, x0 + 2 * dx, 4.25, "1 个环境步 = 4 个物理步（decimation = 4）", 12.5, TASK, "bold")
    text(ax, W / 2 + 0.6, 0.35, "回合最长 20 s = 1000 个环境步", 12, MUTED)
    save(fig, "9-02-仿真节奏", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (knee_sources, knee_response, terrain_origins, timing):
        f(args.png)


if __name__ == "__main__":
    main()
