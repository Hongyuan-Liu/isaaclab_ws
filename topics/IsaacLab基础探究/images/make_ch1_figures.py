"""生成第 1 章《认识 Isaac Lab》的封面和示意图。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch1_figures.py [--png 预览目录]

输出 SVG 到本脚本所在目录；文字转为路径嵌入，不依赖查看者的字体。
"""

import argparse
import atexit
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTCollection
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import g1_render  # noqa: E402  本目录的 G1 模型渲染

# 系统的 Noto Sans CJK 是字体集（.ttc），matplotlib 只会取第一款（日文字形）。
# 这里把简体中文那一款单独提取出来再注册。
_FONT_DIR = Path(tempfile.mkdtemp(prefix="ch1_fonts_"))
atexit.register(shutil.rmtree, _FONT_DIR, ignore_errors=True)  # 进程结束时删掉临时字体
for _style in ("Regular", "Bold"):
    for _face in TTCollection(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{_style}.ttc").fonts:
        if _face["name"].getDebugName(1) == "Noto Sans CJK SC":
            _path = _FONT_DIR / f"NotoSansCJKsc-{_style}.otf"
            _face.save(_path)
            font_manager.fontManager.addfont(str(_path))

plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent

# 正文插图用深色底，文字用浅色，在深色阅读主题下不刺眼；封面另有自己的深蓝配色。
INK = "#e3e8ef"
MUTED = "#97a3b4"
LINE = "#3f4a5a"
BG = "#1c222b"
PANEL = "#262e3a"
SIM, SIM_L = "#2a9d8f", "#1d3836"
TASK, TASK_L = "#e76f51", "#3d2820"
LEARN, LEARN_L = "#8c6bbf", "#2e2740"
NAVY = "#14213d"
GOLD, GOLD_L = "#f4a261", "#3a2f1f"
FALL_L = "#40241d"  # 摔倒格子的底色

# 坐标图的绘图区、图例、刻度和文字也跟深色底统一。
for _k in ("axes.facecolor", "legend.facecolor", "savefig.facecolor", "figure.facecolor"):
    plt.rcParams[_k] = BG
for _k in ("text.color", "axes.labelcolor", "legend.labelcolor"):
    plt.rcParams[_k] = INK
for _k in ("xtick.color", "ytick.color"):
    plt.rcParams[_k] = MUTED
plt.rcParams["axes.edgecolor"] = LINE


# ---------- 绘图工具 ----------

def canvas(w, h, bg=BG):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc, ec=None, lw=1.5, r=0.12, z=2, alpha=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or fc, lw=lw, zorder=z, alpha=alpha, ls=ls))


def text(ax, x, y, s, size=12, color=INK, weight="normal", ha="center", va="center", z=6, **kw):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, **kw)


def arrow(ax, p, q, color=INK, lw=2.0, rad=0.0, ms=16, z=4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0,
                                 linestyle=ls))


def label(ax, x, y, s, color, size=10.5, fc=BG):
    ax.text(x, y, s, fontsize=size, color=color, ha="center", va="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec=color, lw=1.0))


def humanoid(ax, x, y, s=1.0, color=INK, joint=GOLD, lw=2.2, phase=0.0, tilt=0.0, z=5, alpha=1.0):
    """简化的人形示意（不是 G1 的真实几何），(x, y) 为骨盆位置，s 为身高比例。"""
    sw = 0.10 * math.sin(phase)
    pts = {
        "pelvis": (0, 0), "neck": (0, 0.46), "head": (0, 0.58),
        "ls": (-0.11, 0.42), "rs": (0.11, 0.42),
        "le": (-0.17 - 0.3 * sw, 0.25), "re": (0.17 + 0.3 * sw, 0.25),
        "lh": (-0.15 - 0.5 * sw, 0.10), "rh": (0.15 + 0.5 * sw, 0.10),
        "lhip": (-0.07, 0), "rhip": (0.07, 0),
        "lk": (-0.08 + sw, -0.24), "rk": (0.08 - sw, -0.24),
        "lf": (-0.08 + 1.6 * sw, -0.50), "rf": (0.08 - 1.6 * sw, -0.50),
    }
    c, si = math.cos(tilt), math.sin(tilt)
    P = {k: (x + s * (px * c - py * si), y + s * (px * si + py * c)) for k, (px, py) in pts.items()}
    segs = [("pelvis", "neck"), ("ls", "rs"), ("ls", "le"), ("le", "lh"), ("rs", "re"), ("re", "rh"),
            ("lhip", "rhip"), ("lhip", "lk"), ("lk", "lf"), ("rhip", "rk"), ("rk", "rf")]
    for a, b in segs:
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], color=color, lw=lw * s, solid_capstyle="round",
                zorder=z, alpha=alpha)
    ax.add_patch(Circle(P["head"], 0.075 * s, fc=color, ec=color, zorder=z, alpha=alpha))
    for k in ("lk", "rk", "le", "re", "lhip", "rhip"):
        ax.add_patch(Circle(P[k], 0.022 * s, fc=joint, ec="none", zorder=z + 1, alpha=alpha))


def save(fig, name, png_dir):
    fig.savefig(OUT / f"{name}.svg", facecolor=fig.get_facecolor())
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------- 封面 ----------

def cover(png_dir):
    W, H = 16, 6
    fig, ax = canvas(W, H, NAVY)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, extent=(0, W, 0, H), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "bg", ["#0f1a30", "#1b3358"]), aspect="auto", zorder=0)
    # 透视网格地面
    gx0 = 8.6
    for i in range(0, 24):
        xt = gx0 + i * 0.32
        xb = gx0 - 2.0 + i * 0.75
        ax.plot([xt, xb], [2.6, 0.0], color="#2c4a78", lw=0.8, zorder=1)
    for yy in np.geomspace(0.05, 2.6, 9):
        y = 2.65 - yy
        ax.plot([gx0 - 2.0 * (1 - y / 2.6), W], [y, y], color="#2c4a78", lw=0.8, zorder=1)
    ax.add_patch(plt.Rectangle((0, 0), gx0 - 0.4, H, fc="none", ec="none"))
    # 一排排并行的人形：远处小而淡，近处大而亮
    rows = [(2.95, 0.42, 0.35, 13), (2.35, 0.62, 0.55, 10), (1.55, 0.95, 0.8, 7), (0.55, 1.35, 1.0, 5)]
    rng = np.random.default_rng(7)
    for ry, s, a, n in rows:
        x0, x1 = 9.0, 15.7
        for k in range(n):
            xx = x0 + (x1 - x0) * (k + 0.5) / n
            g1_render.place(ax, xx, ry, 1.12 * s, g1_render.walk(float(rng.choice([-1.2, -0.6, 0.0, 0.6, 1.2]))),
                            azim=-40, px=int(330 * s), alpha=a)
    # 文字
    text(ax, 0.9, 4.55, "第 1 章", 18, "#9fb4d4", ha="left")
    text(ax, 0.9, 3.65, "认识 Isaac Lab", 46, "white", "bold", ha="left")
    text(ax, 0.9, 2.75, "仿真、任务与学习怎样分工", 22, "#dfe8f5", ha="left")
    tags = [("仿真  PhysX", SIM), ("任务  Manager-based", TASK), ("学习  RSL-RL PPO", LEARN)]
    x = 0.9
    for t, c in tags:
        w = sum(0.21 if ord(ch) > 0x2E80 else 0.115 for ch in t) + 0.55
        rbox(ax, x, 1.35, w, 0.6, c, r=0.3, z=3)
        text(ax, x + w / 2, 1.65, t, 14, "white", "bold")
        x += w + 0.25
    text(ax, 0.9, 0.7, "宇树 G1 · 29 自由度 · 平地速度跟踪", 14, "#9fb4d4", ha="left")
    save(fig, "1-00-封面", png_dir)


# ---------- 图 1：三方分工 ----------

def three_parties(png_dir):
    W, H = 15.4, 5.4
    fig, ax = canvas(W, H)
    cols = [
        (0.4, "仿真", "Isaac Sim · PhysX（GPU）", SIM, SIM_L,
         ["推进物理：重力、摩擦、接触", "执行器按目标出力", "算出每个刚体的新状态"], "不知道任务是什么"),
        (5.8, "任务", "Isaac Lab 框架 + 本例配置", TASK, TASK_L,
         ["生成命令、换算动作", "组织观测、计算奖励", "判断结束、重置环境", "组织 4096 个并行环境"], "不更新网络"),
        (11.2, "学习", "RSL-RL PPO · PyTorch", LEARN, LEARN_L,
         ["用观测、奖励、结束信息", "更新策略网络的参数", "输出动作"], "不知道 G1 有几条腿"),
    ]
    bw, by, bh = 3.8, 0.4, 4.3
    for x, title, sub, c, cl, items, neg in cols:
        rbox(ax, x, by, bw, bh, cl, c, lw=2)
        rbox(ax, x, by + bh - 1.05, bw, 1.05, c, r=0.12, z=3)
        ax.add_patch(plt.Rectangle((x, by + bh - 1.05), bw, 0.3, fc=c, ec="none", zorder=3))
        text(ax, x + bw / 2, by + bh - 0.42, title, 22, "white", "bold")
        text(ax, x + bw / 2, by + bh - 0.85, sub, 11.5, "white")
        for i, it in enumerate(items):
            yy = by + bh - 1.55 - i * 0.55
            ax.add_patch(Circle((x + 0.42, yy), 0.07, fc=c, ec="none", zorder=5))
            text(ax, x + 0.65, yy, it, 12.5, INK, ha="left")
        text(ax, x + bw / 2, by + 0.45, "× " + neg, 11.5, MUTED)
    # 接口箭头
    y1, y2 = 2.95, 1.75
    for gx, top, bot, ctop, cbot, d in ((4.2, "关节目标\n推进物理", "机器人状态", TASK, SIM, -1),
                                         (9.6, "观测、奖励\n结束信息", "动作", TASK, LEARN, 1)):
        a, b = gx + 0.1, gx + 1.5
        if d < 0:
            arrow(ax, (b, y1), (a, y1), ctop, 2.2)
            arrow(ax, (a, y2), (b, y2), cbot, 2.2)
        else:
            arrow(ax, (a, y1), (b, y1), ctop, 2.2)
            arrow(ax, (b, y2), (a, y2), cbot, 2.2)
        text(ax, gx + 0.8, y1 + 0.42, top, 11, ctop, linespacing=1.3)
        text(ax, gx + 0.8, y2 - 0.3, bot, 11, cbot)
    text(ax, W / 2, H - 0.32, "三方各做一件事，只通过窄接口交换数据", 13, MUTED)
    save(fig, "1-01-三方分工", png_dir)


# ---------- 图 2：两种写法 ----------

def workflows(png_dir):
    W, H = 15, 7.4
    fig, ax = canvas(W, H)
    # 共用底座
    rbox(ax, 0.4, 0.35, W - 0.8, 0.9, PANEL, LINE, lw=1.5)
    text(ax, W / 2, 0.8, "两种写法共用：仿真 · 场景 · 资产 · 传感器；仿真循环都由框架掌握", 14, INK, "bold")

    # Direct
    x0, w = 0.4, 6.7
    text(ax, x0 + w / 2, H - 0.45, "Direct：任务逻辑写成方法", 18, INK, "bold")
    rbox(ax, x0, 1.6, w, 5.0, BG, MUTED, lw=1.8)
    text(ax, x0 + 0.3, 6.25, "环境类  class MyEnv(DirectRLEnv)", 13.5, INK, "bold", ha="left")
    methods = [("_pre_physics_step / _apply_action", "处理动作"), ("_get_observations", "计算观测"),
               ("_get_rewards", "计算奖励"), ("_get_dones", "判断结束"), ("_reset_idx", "重置环境")]
    for i, (m, d) in enumerate(methods):
        yy = 5.55 - i * 0.62
        rbox(ax, x0 + 0.3, yy - 0.24, w - 0.6, 0.48, PANEL, LINE, lw=1)
        text(ax, x0 + 0.5, yy, m, 12, INK, ha="left", family="DejaVu Sans Mono")
        text(ax, x0 + w - 0.5, yy, d, 12, MUTED, ha="right")
    rbox(ax, x0 + 0.3, 1.8, w - 0.6, 0.62, GOLD_L, GOLD, lw=1.2)
    text(ax, x0 + w / 2, 2.11, "DirectRLEnvCfg：仿真、场景，以及方法里用到的参数", 11.5, INK)

    # Manager-based
    x1, w1 = 7.9, 6.7
    text(ax, x1 + w1 / 2, H - 0.45, "Manager-based：任务逻辑写成配置项", 18, INK, "bold")
    rbox(ax, x1, 1.6, w1, 5.0, BG, TASK, lw=1.8)
    rbox(ax, x1 + w1 - 1.75, 6.05, 1.5, 0.4, TASK, r=0.2, z=4)
    text(ax, x1 + w1 - 1.0, 6.25, "本教程主线", 11, "white", "bold")
    text(ax, x1 + 0.3, 6.25, "环境配置  ManagerBasedRLEnvCfg", 13.5, INK, "bold", ha="left")
    terms = [("actions", "动作"), ("observations", "观测"), ("rewards", "奖励"),
             ("terminations", "终止"), ("events", "事件")]
    mgr_x = x1 + 4.25
    for i, (t, d) in enumerate(terms):
        yy = 5.55 - i * 0.62
        rbox(ax, x1 + 0.3, yy - 0.24, 3.2, 0.48, TASK_L, TASK, lw=1)
        text(ax, x1 + 0.5, yy, f"{t} = …", 12, INK, ha="left", family="DejaVu Sans Mono")
        arrow(ax, (x1 + 3.55, yy), (mgr_x - 0.05, yy), TASK, 1.4, ms=11)
        rbox(ax, mgr_x, yy - 0.24, 2.15, 0.48, TASK, r=0.1)
        text(ax, mgr_x + 1.075, yy, f"{d}管理器", 12, "white", "bold")
    text(ax, x1 + w1 / 2, 2.15, "另有命令、课程管理器；每项 = 一个函数 + 参数", 11.5, MUTED)
    save(fig, "1-02-两种写法", png_dir)


# ---------- 图 3：一个环境步 ----------

def env_step(png_dir):
    """观测、动作、关节目标都在时刻 t 完成；只有物理推进让仿真时间前进 0.02 s。"""
    W, H = 15, 5.0
    fig, ax = canvas(W, H)
    nodes = [
        ("观测", "任务 → 学习", TASK, TASK_L, 1.9),
        ("动作", "学习 → 任务", LEARN, LEARN_L, 1.9),
        ("关节目标", "任务 → 仿真", TASK, TASK_L, 1.9),
        ("物理推进", "仿真内部", SIM, SIM_L, 2.4),
        ("奖励 · 结束 · 新观测", "任务 → 学习", TASK, TASK_L, 3.1),
    ]
    x0, x1, y, h = 0.6, W - 0.6, 2.0, 1.5
    gap = (x1 - x0 - sum(n[4] for n in nodes)) / (len(nodes) - 1)
    xs, x = [], x0
    for t, s_, c, cl, w in nodes:
        rbox(ax, x, y, w, h, cl, c, lw=2)
        text(ax, x + w / 2, y + 1.05, t, 16, c, "bold")
        text(ax, x + w / 2, y + 0.62, s_, 11.5, MUTED)
        xs.append((x, x + w))
        x += w + gap
    for (_, ra), (lb, _) in zip(xs, xs[1:]):
        arrow(ax, (ra + 0.05, y + h / 2), (lb - 0.05, y + h / 2), INK, 1.8, ms=13)
    # 物理步细分
    px0, px1 = xs[3]
    for k in range(4):
        ax.add_patch(Circle((px0 + 0.55 + k * 0.43, y + 0.25), 0.1, fc=SIM, ec="none", zorder=3))
    # 时刻标注
    yb = 1.6

    def bracket(xa, xb, s_, color):
        ax.plot([xa, xa, xb, xb], [yb + 0.15, yb, yb, yb + 0.15], color=color, lw=1.4, zorder=2)
        text(ax, (xa + xb) / 2, yb - 0.35, s_, 12, color)

    bracket(xs[0][0], xs[2][1], "时刻 t：这三步不推进仿真时间", MUTED)
    arrow(ax, (px0, yb), (px1, yb), SIM, 1.8, ms=12, style="<|-|>")
    text(ax, px0, yb - 0.35, "t", 12, SIM)
    text(ax, px1, yb - 0.35, "t + 0.02 s", 12, SIM)
    text(ax, (px0 + px1) / 2, yb + 0.18, "若干个物理步", 10.5, SIM)
    bracket(xs[4][0], xs[4][1], "时刻 t + 0.02 s", MUTED)
    text(ax, W / 2, 0.55, "以上是一个环境步：策略决策一次，仿真时间只在物理推进时前进", 12.5, INK)
    # 命令
    rbox(ax, 0.6, 3.95, W - 1.2, 0.7, PANEL, LINE, lw=1.2)
    text(ax, W / 2, 4.3, "命令（目标速度）由任务定时重新生成：写进观测，奖励拿它和实际速度比较，策略改变不了它", 13.5, INK)
    save(fig, "1-03-一个环境步", png_dir)


# ---------- 图 4：左膝 ----------

def knee(png_dir):
    W, H = 15, 3.9
    fig, ax = canvas(W, H)
    ax.set_ylim(0.15, H + 0.15)
    boxes = [
        (0.4, 2.3, "策略输出", "左膝动作 = 1", LEARN, LEARN_L),
        (3.25, 2.3, "动作换算", "× 0.25 + 默认角 0.3", TASK, TASK_L),
        (6.1, 2.3, "目标角", "0.55 rad", TASK, TASK_L),
        (8.95, 2.3, "PD 执行器", "朝目标出力，有上限", SIM, SIM_L),
        (11.8, 2.3, "实际角", "由 PhysX 求解后读回", SIM, SIM_L),
    ]
    bw, bh = 2.8, 1.45
    for x, y, t, s, c, cl in boxes:
        rbox(ax, x, y - bh / 2 + 0.4, bw - 0.25, bh, cl, c, lw=2)
        text(ax, x + (bw - 0.25) / 2, y + 0.75, t, 15, c, "bold")
        text(ax, x + (bw - 0.25) / 2, y + 0.25, s, 12, INK)
    for i in range(4):
        xa = boxes[i][0] + bw - 0.25
        xb = boxes[i + 1][0]
        arrow(ax, (xa + 0.03, 2.7), (xb - 0.03, 2.7), INK, 1.8, ms=13)
    # 括号说明
    def brace(x0, x1, y, s, c):
        ax.plot([x0, x0, x1, x1], [y + 0.18, y, y, y + 0.18], color=c, lw=2, zorder=3)
        text(ax, (x0 + x1) / 2, y - 0.38, s, 15, c, "bold")
    brace(0.4, 8.65, 1.25, "配置决定目标", TASK)
    brace(8.95, 14.35, 1.25, "物理决定响应", SIM)
    text(ax, 11.6, 0.35, "实际角还受负载、力矩上限等物理因素影响", 11, MUTED)
    save(fig, "1-04-左膝目标与响应", png_dir)


# ---------- 图 5：并行环境 ----------

def parallel(png_dir):
    W, H = 15, 5.9
    fig, ax = canvas(W, H)
    rbox(ax, 0.4, H - 1.15, W - 0.8, 0.8, TASK_L, TASK, lw=1.5)
    text(ax, W / 2, H - 0.75, "相同：同一个 G1 模型 · 同一套资产配置 · 同一份环境配置（命令、动作、奖励、结束规则）",
         13.5, INK, "bold")
    cells = [(0, "0.5 m/s", "3.2 s", False), (1, "0.0 m/s", "11.6 s", False), (2, "−0.3 m/s", "0.8 s", False),
             (16, "0.8 m/s", "摔倒：只重置这一个", True), (4095, "0.2 m/s", "19.9 s", False)]
    cw, ch, gap = 2.0, 3.0, 0.3
    x = 0.55
    for idx, (i, cmd, t, fallen) in enumerate(cells):
        if idx == 4:
            text(ax, x + 0.15, 2.55, "…", 26, MUTED)
            x += 0.65
        c = TASK if fallen else LINE
        rbox(ax, x, 1.0, cw, ch, PANEL if not fallen else FALL_L, c, lw=1.8 if fallen else 1.2)
        text(ax, x + cw / 2, 3.7, f"环境 {i}", 12.5, INK, "bold")
        ax.plot([x + 0.25, x + cw - 0.25], [1.95, 1.95], color=LINE, lw=1.2, zorder=3)
        if fallen:
            humanoid(ax, x + cw / 2 + 0.1, 2.15, s=0.95, color=TASK, tilt=-1.35)
        else:
            humanoid(ax, x + cw / 2, 2.55, s=1.1, color=INK, phase=0.9 * (idx - 1.5))
        text(ax, x + cw / 2, 1.6, f"命令 {cmd}", 10.5, MUTED)
        text(ax, x + cw / 2, 1.25, t if fallen else f"回合已过 {t}", 10.5, TASK if fallen else MUTED)
        x += cw + gap
    # 张量示意
    tx = 13.0
    text(ax, tx + 0.8, 4.3, "动作 (4096, 29)", 12, LEARN, "bold")
    for r in range(8):
        yy = 3.85 - r * 0.33
        rbox(ax, tx, yy - 0.12, 1.6, 0.24, LEARN_L, LEARN, lw=0.8, r=0.04)
    text(ax, tx + 0.8, 1.15, "第 i 行只作用于环境 i", 10.5, MUTED)
    text(ax, 0.55, 0.45, "各自独立：位置与姿态 · 关节角与速度 · 当前命令 · 回合计时 · 何时重置", 13, INK, ha="left")
    save(fig, "1-05-并行环境", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (cover, three_parties, workflows, env_step, knee, parallel):
        f(args.png)


if __name__ == "__main__":
    main()
