"""生成第 2—4 章的示意图，绘图工具与配色沿用第 1 章的脚本。

用法（工作区根目录）：
    source projects/g1_locomotion/.venv/bin/activate
    python topics/IsaacLab基础探究/images/make_ch2_4_figures.py [--png 预览目录]

输出 SVG 到本脚本所在目录；文字转为路径嵌入，不依赖查看者的字体。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_ch1_figures import (  # noqa: E402
    GOLD, INK, LEARN, LEARN_L, LINE, MUTED, PANEL, SIM, SIM_L, TASK, TASK_L, BG,
    arrow, canvas, rbox, save,
)
from make_ch1_figures import text as _text  # noqa: E402

MONO = "DejaVu Sans Mono"


def text(ax, x, y, s, *args, family=None, **kw):
    """等宽字体只用于纯 ASCII 文字；含中文时改用默认的中文字体。"""
    if family == MONO and any(ord(ch) > 127 for ch in s):
        family = None
    if family:
        kw["family"] = family
    _text(ax, x, y, s, *args, **kw)


def chip(ax, x, y, s, fc, ec, color=INK, size=11.5, w=None, mono=True, h=0.46):
    w = w or (0.13 * len(s) + 0.45)
    rbox(ax, x, y - h / 2, w, h, fc, ec, lw=1.1, r=0.1, z=4)
    text(ax, x + w / 2, y, s, size, color, family=MONO if mono else None, z=6)
    return w


# ---------- 第 2 章 ----------

def deps(png_dir):
    W, H = 15, 6.6
    fig, ax = canvas(W, H)
    text(ax, W / 2, H - 0.4, "IsaacLab/pyproject.toml 的两类依赖", 17, INK, "bold")
    # 默认依赖
    rbox(ax, 0.4, 1.35, 4.2, 4.3, SIM_L, SIM, lw=2)
    text(ax, 2.5, 5.25, "默认依赖", 16, SIM, "bold")
    text(ax, 2.5, 4.82, "不写任何选项也会装", 11.5, MUTED)
    for i, s in enumerate(["Isaac Lab 核心包", "PyTorch · Warp · Newton", "Gymnasium · TensorBoard", "RSL-RL"]):
        rbox(ax, 0.75, 4.05 - i * 0.66 - 0.24, 3.5, 0.48, BG, SIM, lw=1, r=0.1)
        text(ax, 2.5, 4.05 - i * 0.66, s, 12, INK)
    # 可选依赖
    rbox(ax, 4.95, 1.35, 9.65, 4.3, PANEL, LINE, lw=1.5)
    text(ax, 9.8, 5.25, "可选依赖", 16, INK, "bold")
    text(ax, 9.8, 4.82, "每项都要用 --extra 名字 点名才装", 11.5, MUTED)
    # all 组合
    rbox(ax, 5.3, 2.55, 5.6, 1.95, TASK_L, TASK, lw=1.8)
    text(ax, 5.5, 4.2, "all：常用组合", 12.5, TASK, "bold", ha="left")
    xs = 5.55
    for s in ["skrl", "sb3", "rl-games"]:
        xs += chip(ax, xs, 3.6, s, BG, TASK) + 0.15
    xs = 5.55
    for s in ["rsl-rl", "viser", "rerun", "ov"]:
        xs += chip(ax, xs, 2.95, s, BG, TASK) + 0.15
    # 本例另外点名
    text(ax, 11.25, 4.2, "all 不含，要另写", 12.5, LEARN, "bold", ha="left")
    chip(ax, 11.3, 3.6, "isaacsim", LEARN_L, LEARN, w=1.75)
    chip(ax, 11.3, 2.95, "video", LEARN_L, LEARN, w=1.75)
    text(ax, 13.15, 3.6, "Isaac Sim", 11, MUTED, ha="left")
    text(ax, 13.15, 2.95, "moviepy", 11, MUTED, ha="left")
    # 其余
    text(ax, 5.3, 2.05, "其余（本例不装）：", 11.5, MUTED, ha="left")
    xs = 7.35
    for s in ["wandb", "torchrl", "mimic", "teleop", "importers"]:
        xs += chip(ax, xs, 2.05, s, BG, LINE, MUTED, size=10.5, h=0.4) + 0.12
    # 命令
    rbox(ax, 0.4, 0.3, W - 0.8, 0.75, "#fff8e8", GOLD, lw=1.2)
    text(ax, W / 2, 0.67, "uv sync --locked --extra all --extra isaacsim --extra video", 14, INK, family=MONO)
    save(fig, "2-01-依赖分类", png_dir)


def checks(png_dir):
    W, H = 15, 4.6
    fig, ax = canvas(W, H)
    steps = [
        ("1", "Isaac Sim 是否装上", "uv pip list | grep isaacsim", "包已装入（有桌面时可再运行 isaacsim）", SIM, SIM_L),
        ("2", "Isaac Lab 是否识别到任务", "isaaclab list_envs", "各包已装好，任务注册正常；不启动仿真", TASK, TASK_L),
        ("3", "能否训练", "isaaclab train … --max_iterations 3", "启动仿真、构造环境、采样和更新都能运行", LEARN, LEARN_L),
    ]
    bw, gap = 4.55, 0.25
    for i, (n, t, cmd, ok, c, cl) in enumerate(steps):
        x = 0.4 + i * (bw + gap)
        y = 0.55 + i * 0.55
        rbox(ax, x, y, bw, 2.9, cl, c, lw=2)
        rbox(ax, x + 0.25, y + 2.2, 0.5, 0.5, c, r=0.25, z=4)
        text(ax, x + 0.5, y + 2.45, n, 14, "white", "bold")
        text(ax, x + 0.95, y + 2.45, t, 14.5, c, "bold", ha="left")
        rbox(ax, x + 0.25, y + 1.3, bw - 0.5, 0.55, BG, c, lw=1, r=0.08)
        text(ax, x + bw / 2, y + 1.575, cmd, 11, INK, family=MONO)
        text(ax, x + bw / 2, y + 0.65, ok, 11, INK)
        if i < 2:
            arrow(ax, (x + bw + 0.02, y + 1.6), (x + bw + gap - 0.02, y + 2.15), MUTED, 1.6, ms=12)
    text(ax, 14.6, 0.3, "由浅到深：前一项不通过，就不用往下做", 11.5, MUTED, ha="right")
    save(fig, "2-02-三层检查", png_dir)


# ---------- 第 3 章 ----------

def list_row(png_dir):
    W, H = 15, 5.0
    fig, ax = canvas(W, H)
    text(ax, W / 2, H - 0.4, "list_envs 的一行：Isaac-Cartpole", 16, INK, "bold")
    cols = [
        ("S. No.", "5", "序号，只用于阅读", 1.1, MUTED, PANEL),
        ("Task Name", "Isaac-Cartpole", "任务 ID，写在 --task 后面", 2.6, TASK, TASK_L),
        ("Entry Point", "isaaclab.envs:\nManagerBasedRLEnv", "环境类：构造环境时导入", 3.2, SIM, SIM_L),
        ("Config", "…cartpole_manager_env_cfg:\nCartpoleEnvCfg", "环境配置类：传给环境类", 3.8, SIM, SIM_L),
        ("RL Libraries", "rl_games, rsl_rl,\nsb3, skrl, torchrl", "登记了算法配置的学习库", 3.0, LEARN, LEARN_L),
    ]
    x = 0.4
    for name, val, mean, w, c, cl in cols:
        rbox(ax, x, 3.25, w - 0.1, 0.6, c if c != MUTED else LINE, r=0.06, z=3)
        text(ax, x + (w - 0.1) / 2, 3.55, name, 12, "white" if c != MUTED else INK, "bold", family=MONO)
        rbox(ax, x, 2.05, w - 0.1, 1.1, cl, c if c != MUTED else LINE, lw=1.2, r=0.06)
        text(ax, x + (w - 0.1) / 2, 2.6, val, 10.5, INK, family=MONO, linespacing=1.35)
        arrow(ax, (x + (w - 0.1) / 2, 1.98), (x + (w - 0.1) / 2, 1.45), c, 1.5, ms=11)
        text(ax, x + (w - 0.1) / 2, 1.15, mean, 11, INK)
        x += w
    text(ax, W / 2, 0.4, "Entry Point 和 Config 只是字符串：list_envs 不导入它们，也不构造环境", 12, MUTED)
    save(fig, "3-01-任务列表的一行", png_dir)


def action_sources(png_dir):
    W, H = 15, 5.8
    fig, ax = canvas(W, H)
    srcs = [
        ("zero_agent", "全零动作", "不读观测", MUTED, PANEL),
        ("random_agent", "[−1, 1] 均匀随机", "不读观测", MUTED, PANEL),
        ("train", "训练中的策略网络", "读观测 · 采样带噪声 · 参数持续更新", LEARN, LEARN_L),
        ("play", "训练好的策略网络", "读观测 · 加载权重 · 参数不再更新", LEARN, LEARN_L),
    ]
    for i, (cmd, src, note, c, cl) in enumerate(srcs):
        y = 4.75 - i * 1.25
        rbox(ax, 0.4, y - 0.5, 6.4, 1.0, cl, c if c != MUTED else LINE, lw=1.6)
        text(ax, 0.65, y + 0.17, cmd, 14, INK, "bold", ha="left", family=MONO)
        text(ax, 3.0, y + 0.17, src, 13, c if c != MUTED else INK, "bold", ha="left")
        text(ax, 0.65, y - 0.25, note, 11, MUTED, ha="left")
        arrow(ax, (6.85, y), (8.55, 2.9 + (1.5 - i) * 0.35), c if c != MUTED else MUTED, 1.6, ms=12)
    text(ax, 7.75, 4.15, "动作", 13, INK, "bold")
    rbox(ax, 8.6, 1.4, 6.0, 3.1, TASK_L, TASK, lw=2)
    text(ax, 11.6, 3.85, "同一个环境（按 --task 构造）", 15, TASK, "bold")
    for k, s in enumerate(["换算动作 → 推进物理", "计算奖励、判断结束、按需重置", "计算新观测"]):
        text(ax, 11.6, 3.2 - k * 0.5, s, 12.5, INK)
    text(ax, 11.6, 0.85, "四个子命令只差在：每一步的动作从哪里来", 12, MUTED)
    save(fig, "3-02-动作来源", png_dir)


# ---------- 第 4 章 ----------

def tree(ax, x, y, lines, size=11.5, dy=0.46, note_x=3.55):
    for i, (indent, path, note, c) in enumerate(lines):
        yy = y - i * dy
        text(ax, x + indent * 0.38, yy, path, size, c if note else INK, ha="left", family=MONO)
        if note:
            text(ax, x + note_x, yy, "← " + note, size - 0.5, c, ha="left")


def internal_external(png_dir):
    W, H = 15, 6.4
    fig, ax = canvas(W, H)
    for x0, title, c, cl, lines, notes in (
        (0.4, "内部任务", MUTED, PANEL, [
            (0, "isaaclab_ws/", "", INK), (1, "IsaacLab/", "", INK), (2, ".venv/", "用这个环境", SIM),
            (2, "pyproject.toml", "依赖记在这里", TASK), (2, "source/isaaclab_tasks/", "", INK),
            (3, "isaaclab_tasks/", "", INK), (4, "my_task/", "代码写进源码", TASK)],
         ["子包被自动导入，任务随之注册", "适合贡献回 Isaac Lab"]),
        (7.7, "外部工程（本例）", TASK, TASK_L, [
            (0, "isaaclab_ws/", "", INK), (1, "IsaacLab/", "保持官方原样", MUTED),
            (1, "projects/g1_locomotion/", "", INK), (2, ".venv/", "自己的环境", SIM),
            (2, "pyproject.toml", "自己的依赖", TASK), (2, "src/g1_locomotion/", "自己的代码", TASK)],
         ["插件入口登记，Isaac Lab 按入口导入", "官方推荐：自己的应用和实验"]),
    ):
        rbox(ax, x0, 0.35, 6.9, 5.5, cl, c if c != MUTED else LINE, lw=2)
        text(ax, x0 + 3.45, 5.45, title, 17, c if c != MUTED else INK, "bold")
        tree(ax, x0 + 0.35, 4.75, lines, note_x=3.75)
        for k, s in enumerate(notes):
            text(ax, x0 + 3.45, 1.35 - k * 0.48, s, 12, INK)
    save(fig, "4-01-内部任务与外部工程", png_dir)


def hardlink(png_dir):
    W, H = 15, 5.2
    fig, ax = canvas(W, H)
    rbox(ax, 5.2, 3.3, 4.6, 1.4, GOLD + "33", GOLD, lw=2)
    text(ax, 7.5, 4.25, "uv 全局缓存", 15, INK, "bold")
    text(ax, 7.5, 3.7, "~/.cache/uv", 12, MUTED, family=MONO)
    for x0, name, sub in ((0.4, "IsaacLab/.venv", "第 2 章的源码环境"), (9.9, "projects/g1_locomotion/.venv", "工程自己的环境")):
        rbox(ax, x0, 0.4, 4.7, 2.0, SIM_L, SIM, lw=2)
        text(ax, x0 + 2.35, 2.0, name, 12.5, INK, "bold", family=MONO)
        text(ax, x0 + 2.35, 1.55, sub, 11, MUTED)
        rbox(ax, x0 + 0.35, 0.65, 4.0, 0.55, BG, SIM, lw=1, r=0.08)
        text(ax, x0 + 2.35, 0.925, "torch/lib/libtorch_cuda.so", 10.5, INK, family=MONO)
    arrow(ax, (5.2, 3.7), (2.75, 2.45), SIM, 2.0, ms=14, rad=0.2)
    arrow(ax, (9.8, 3.7), (12.25, 2.45), SIM, 2.0, ms=14, rad=-0.2)
    text(ax, 7.5, 2.05, "硬链接：磁盘上是同一份数据", 13.5, SIM, "bold")
    text(ax, 7.5, 1.55, "前提：缓存和工程在同一个文件系统上", 11.5, MUTED)
    text(ax, 7.5, 0.6, "这是 uv 的机制，与 Isaac Lab 无关", 11.5, MUTED)
    save(fig, "4-02-环境共享缓存", png_dir)


def registration(png_dir):
    W, H = 15, 5.6
    fig, ax = canvas(W, H)
    steps = [
        ("pyproject.toml", "插件入口\nisaaclab.tasks 组", TASK, TASK_L),
        ("导入 g1_locomotion.tasks", "执行各任务目录的\n注册代码", TASK, TASK_L),
        ("gym.register(…)", "往注册表\n加一条记录", SIM, SIM_L),
    ]
    bw = 3.6
    for i, (t, s, c, cl) in enumerate(steps):
        x = 0.4 + i * (bw + 0.55)
        rbox(ax, x, 3.3, bw, 1.75, cl, c, lw=2)
        text(ax, x + bw / 2, 4.6, t, 12, INK, "bold", family=MONO)
        text(ax, x + bw / 2, 3.85, s, 11.5, MUTED, linespacing=1.35)
        if i < 2:
            arrow(ax, (x + bw + 0.03, 4.18), (x + bw + 0.52, 4.18), INK, 1.8, ms=13)
    # 注册表
    rx = 13.0
    rbox(ax, rx - 0.15, 3.3, 2.0, 1.75, PANEL, LINE, lw=1.5)
    text(ax, rx + 0.85, 4.6, "注册表", 13, INK, "bold")
    text(ax, rx + 0.85, 3.9, "按任务 ID\n查找", 11, MUTED, linespacing=1.35)
    arrow(ax, (12.43, 4.18), (rx - 0.18, 4.18), INK, 1.8, ms=13)
    # 一条记录
    rbox(ax, 0.4, 0.35, W - 0.8, 2.35, BG, SIM, lw=1.5, ls="--")
    text(ax, 0.7, 2.35, "一条记录：G1Locomotion-Velocity-Flat-G1", 12.5, SIM, "bold", ha="left", family=MONO)
    rows = [("entry_point", "isaaclab.envs:ManagerBasedRLEnv", "环境类（框架提供）", SIM),
            ("env_cfg_entry_point", "…config.g1.env_cfg:G1VelocityEnvCfg", "环境配置", TASK),
            ("rsl_rl_cfg_entry_point", "…agents.rsl_rl_ppo_cfg:G1PPORunnerCfg", "算法配置", LEARN)]
    for k, (key, val, mean, c) in enumerate(rows):
        yy = 1.8 - k * 0.5
        text(ax, 0.75, yy, key, 11.5, c, "bold", ha="left", family=MONO)
        text(ax, 4.4, yy, val, 11, INK, ha="left", family=MONO)
        text(ax, 14.3, yy, mean, 11.5, MUTED, ha="right")
    save(fig, "4-03-任务注册", png_dir)


def composition(png_dir):
    W, H = 15, 6.6
    fig, ax = canvas(W, H)
    rbox(ax, 0.4, 0.4, 9.4, 5.75, TASK_L, TASK, lw=2)
    text(ax, 5.1, 5.75, "G1VelocityEnvCfg（env_cfg.py，只做组合）", 14, TASK, "bold")
    fields = [("scene", "scene_cfg.py"), ("commands", "commands_cfg.py"), ("actions", "actions_cfg.py"),
              ("observations", "observations_cfg.py"), ("rewards", "rewards_cfg.py"),
              ("terminations", "terminations_cfg.py"), ("events", "events_cfg.py"), ("curriculum", "curriculum_cfg.py")]
    for k, (f, fn) in enumerate(fields):
        col, row = k % 2, k // 2
        x = 0.75 + col * 4.55
        y = 4.9 - row * 0.95
        rbox(ax, x, y - 0.3, 1.95, 0.6, TASK, r=0.08, z=3)
        text(ax, x + 0.975, y, f, 11.5, "white", "bold", family=MONO)
        arrow(ax, (x + 2.0, y), (x + 2.3, y), TASK, 1.2, ms=9)
        text(ax, x + 2.35, y, fn, 10.5, INK, ha="left", family=MONO)
    text(ax, 5.1, 0.9, "__post_init__：仿真节奏（0.005 s × 4 = 0.02 s）、PhysX、默认查看器", 11, MUTED)
    # agents
    rbox(ax, 10.3, 3.2, 4.3, 2.0, LEARN_L, LEARN, lw=2)
    text(ax, 12.45, 4.75, "G1PPORunnerCfg", 13, LEARN, "bold", family=MONO)
    text(ax, 12.45, 4.25, "agents/rsl_rl_ppo_cfg.py", 10.5, INK, family=MONO)
    text(ax, 12.45, 3.65, "采样、网络、PPO 参数", 11, MUTED)
    rbox(ax, 10.3, 0.4, 4.3, 2.2, PANEL, LINE, lw=1.5)
    text(ax, 12.45, 2.15, "两份配置互不导入", 12.5, INK, "bold")
    text(ax, 12.45, 1.6, "只靠注册代码里的\n两个字符串配成一对", 11, MUTED, linespacing=1.35)
    text(ax, 12.45, 0.75, "唯一按名字的衔接：obs_groups", 10.5, LEARN)
    save(fig, "4-04-配置组合", png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="", help="同时导出 PNG 预览到此目录")
    args = ap.parse_args()
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
    for f in (deps, checks, list_row, action_sources, internal_external, hardlink, registration, composition):
        f(args.png)


if __name__ == "__main__":
    main()
