"""生成第 16—19 章的示意图，绘图工具与配色沿用第 1 章的脚本。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch16_19_figures.py [--png 预览目录]

第 17 章的训练曲线取自本机 logs/train_*_20261120.console.log（两次训练的终端输出）；
第 19 章的柱状图数据取自本机 logs/eval_ch19_*.json（evaluate.py 的输出）。
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

from make_ch1_figures import (  # noqa: E402
    BG, GOLD, INK, LEARN, LEARN_L, LINE, MUTED, PANEL, SIM, SIM_L, TASK, TASK_L,
    arrow, canvas, rbox, save, text,
)

ROOT = Path(__file__).resolve().parents[3]


def box(ax, x, y, w, h, title, sub, fc, ec, size=13):
    rbox(ax, x, y, w, h, fc, ec, lw=1.6, r=0.1, z=3)
    text(ax, x + w / 2, y + h * 0.66, title, size, INK, "bold")
    text(ax, x + w / 2, y + h * 0.3, sub, 10.5, MUTED, linespacing=1.4)


# ---------- 第 16 章：一次训练迭代 ----------

def iteration(png_dir):
    W, H = 15, 4.8
    fig, ax = canvas(W, H)
    y, h = 1.4, 2.0
    box(ax, 0.4, y, 4.4, h, "1 采样", "4096 个环境 × 24 步 = 98304 条\n动作从 N(μ, σ²) 采样", SIM_L, SIM)
    box(ax, 5.3, y, 4.0, h, "2 计算回报与优势", "GAE：γ = 0.99，λ = 0.95\n优势按整批归一化", TASK_L, TASK)
    box(ax, 9.8, y, 4.8, h, "3 更新", "5 遍 × 4 批 = 20 次梯度下降\n裁剪 0.2、熵 0.01、自适应学习率", LEARN_L, LEARN)
    arrow(ax, (4.85, y + h / 2), (5.25, y + h / 2), INK, lw=1.6, ms=13)
    arrow(ax, (9.35, y + h / 2), (9.75, y + h / 2), INK, lw=1.6, ms=13)
    arrow(ax, (12.2, y - 0.05), (2.6, y - 0.05), MUTED, lw=1.4, ms=12, rad=-0.18)
    text(ax, 7.4, 0.35, "下一次迭代用更新后的策略重新采样（共 max_iterations = 50000 次）", 11, MUTED)
    text(ax, W / 2, H - 0.4, "OnPolicyRunner.learn 的一次迭代", 15, INK, "bold")
    save(fig, "16-01-一次训练迭代", png_dir)


# ---------- 第 17 章：调用链 ----------

def call_chain(png_dir):
    W, H = 15.5, 4.4
    fig, ax = canvas(W, H)
    items = [("train.sh", "选 GPU · 接受许可\n用工程 .venv 的 Python", PANEL, MUTED),
             ("train.py", "切到工程根目录\n调用官方入口", PANEL, MUTED),
             ("run_train_cli", "加载外部任务\n按 --rl_library 分派", SIM_L, SIM),
             ("RSL-RL 训练后端", "解析配置 · 覆盖 · 日志目录\n环境 · 包装器 · 运行器", SIM_L, SIM),
             ("runner.learn", "采样 · 计算回报 · 更新\n保存检查点", LEARN_L, LEARN)]
    w, gap, x, y, h = 2.7, 0.33, 0.3, 1.2, 2.0
    for i, (t, s_, fc, ec) in enumerate(items):
        box(ax, x, y, w, h, t, s_, fc, ec, size=12.5)
        if i < len(items) - 1:
            arrow(ax, (x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2), INK, lw=1.5, ms=12)
        x += w + gap
    text(ax, 0.3 + (2 * w + gap) / 2, 0.75, "本工程", 11.5, MUTED, "bold")
    text(ax, 0.3 + 2 * (w + gap) + (3 * w + 2 * gap) / 2, 0.75, "Isaac Lab 与 RSL-RL", 11.5, SIM, "bold")
    text(ax, W / 2, H - 0.4, "一条训练命令的调用顺序", 15, INK, "bold")
    save(fig, "17-01-训练调用链", png_dir)


# ---------- 第 18 章：导出网络的边界 ----------

def export_boundary(png_dir):
    W, H = 15.5, 4.4
    fig, ax = canvas(W, H)
    y, h = 1.2, 2.0
    box(ax, 0.3, y, 4.3, h, "观测处理", "各项读取、缩放\n5 帧历史按项拼接 → 480 维", TASK_L, TASK)
    box(ax, 5.6, y, 4.3, h, "导出的网络", "policy.pt / policy.onnx\n(1, 480) → (1, 29) 均值", SIM_L, SIM)
    box(ax, 10.9, y, 4.3, h, "动作换算", "默认角 + 0.25 × 动作\n交给 PD，每 0.02 s 一次", TASK_L, TASK)
    arrow(ax, (4.65, y + h / 2), (5.55, y + h / 2), INK, lw=1.6, ms=13)
    arrow(ax, (9.95, y + h / 2), (10.85, y + h / 2), INK, lw=1.6, ms=13)
    rbox(ax, 5.45, y - 0.3, 4.6, h + 0.6, "none", SIM, lw=1.3, r=0.12, z=1, ls="--")
    text(ax, 7.75, 0.6, "文件里只有这一段", 11.5, SIM, "bold")
    text(ax, 2.45, 0.6, "使用者自己实现", 11.5, TASK, "bold")
    text(ax, 13.05, 0.6, "使用者自己实现", 11.5, TASK, "bold")
    text(ax, W / 2, H - 0.4, "导出的只是策略网络本身", 15, INK, "bold")
    save(fig, "18-01-导出边界", png_dir)


# ---------- 第 17 章：两次训练的日志曲线 ----------

TRAIN_LOGS = ("logs/train_ch17_20261120.console.log", "logs/train_resume_20261120.console.log")
CURVE_KEYS = {"Mean episode length": "len", "Curriculum/velocity": "cur",
              "Metrics/base_velocity/error_vel_xy": "err"}


def read_train_log(path):
    """按迭代读出终端日志里的几项；返回 [{"it": 迭代号, 项: 值}, …]。"""
    rows, cur = [], None
    for line in (ROOT / path).read_text(errors="ignore").splitlines():
        m = re.search(r"Learning iteration (\d+)/", line)
        if m:
            cur = {"it": int(m.group(1))}
            rows.append(cur)
            continue
        if cur is not None:
            name, _, val = line.strip().rpartition(":")
            if name in CURVE_KEYS:
                cur[CURVE_KEYS[name]] = float(val)
    return rows


def train_curves(png_dir):
    runs = [read_train_log(p) for p in TRAIN_LOGS]
    panels = [("len", "Mean episode length（环境步，上限 1000）", 1100),
              ("cur", "Curriculum/velocity（前进速度上界，m/s）", 1.15),
              ("err", "Metrics/base_velocity/error_vel_xy（m/s）", 0.36)]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)
    fig.patch.set_facecolor(BG)
    for ax, (k, title, top) in zip(axes, panels):
        for rows, c in zip(runs, (SIM, LEARN)):
            ax.plot([r["it"] for r in rows], [r[k] for r in rows], color=c, lw=1.6)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.axvline(2999, color=MUTED, lw=1, ls="--")
        ax.axvline(4291, color=GOLD, lw=1, ls=":")
        ax.tick_params(labelsize=9.5, colors=MUTED)
        ax.grid(axis="y", color=LINE, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].text(1500, 120, "第一次训练：0—2999", fontsize=11, color=SIM, ha="center")
    axes[0].text(6500, 120, "续训：2999—9998", fontsize=11, color=LEARN, ha="center")
    axes[1].text(2940, 0.62, "续训开始，范围回到 0.1", fontsize=10, color=MUTED, ha="right")
    axes[1].text(4350, 0.55, "第 4291 次扩到上限 1.0", fontsize=10, color=INK, ha="left")
    axes[2].set_xlabel("迭代次数", fontsize=11, color=INK)
    axes[2].set_xlim(0, 10000)
    fig.tight_layout()
    save(fig, "17-02-训练曲线", png_dir)


# ---------- 第 19 章：四组对比 ----------

def eval_compare(png_dir):
    modes = [("pd", "默认姿态 PD"), ("untrained", "初始网络"),
             ("trained", "第 2999 次迭代"), ("trained_9998", "第 9998 次迭代")]
    data = {}
    for key, _ in modes:
        data[key] = json.loads((ROOT / f"logs/eval_ch19_{key}.json").read_text())
    metrics = [("mean_episode_duration_s", "平均回合时长 (s)"), ("failure_fraction", "失败比例"),
               ("mean_episode_linear_error_m_s", "水平速度误差 (m/s)"), ("mean_episode_tilt_rad", "机体倾角 (rad)")]
    colors = [LINE, MUTED, GOLD, SIM]
    n = len(modes)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    fig.patch.set_facecolor(BG)
    for ax, (k, title) in zip(axes, metrics):
        vals = [data[m][k] for m, _ in modes]
        bars = ax.bar(range(n), vals, color=colors, width=0.66)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks(range(n))
        ax.set_xticklabels([name.replace("次迭代", "次\n迭代") for _, name in modes], fontsize=9.5, color=INK)
        ax.tick_params(axis="y", labelsize=9, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
    fig.suptitle("命令前进 0.5 m/s，每组 4 个环境 × 5 个完整回合", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "19-01-四组对比", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (iteration, call_chain, train_curves, export_boundary, eval_compare):
        f(args.png)


if __name__ == "__main__":
    main()
