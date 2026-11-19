# 环境机制篇（第 7 章）实施计划

日期：2026-11-19。依据：`docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md` 第 7 节，`topics/专题编写规范.md`。用户要求后续各篇连续完成后一起审阅。

## 共同约定（沿用前两篇）

- 第 4 章起使用 `projects/g1_locomotion/.venv`，命令从工作区根目录执行。
- 只写读者理解主线所需的内容；字段和步骤说明用表格；不写本机耗时等冗余数字。
- 不写向后预告；回头引用前确认被引用的章节确实讲过。
- 执行顺序逐行核对本地 v3.0.0 源码：`isaaclab/envs/manager_based_env.py`、`manager_based_rl_env.py`，`isaaclab/managers/*`，`isaaclab_rl/entrypoints/simple_agents.py`，`isaaclab_tasks/utils/{parse_cfg,hydra}.py`。
- 每章配封面（`images/make_covers.py`）和 1—2 张示意图（`images/make_ch7_figures.py`）。

## 第 7 章 Manager-based 环境怎样运转

核心问题：从任务 ID 到每个环境步，框架按什么顺序执行什么？

1. 从任务 ID 到环境对象：以第 3 章用过的 `zero_agent` 为调用者，四步：解析配置（注册表 → `env_cfg_entry_point` → 导入并实例化，`__post_init__` 随之执行）→ 命令行覆盖（`--num_envs` 等具名选项；`env.<字段>=值`）→ 启动仿真 → `gym.make` 按 Entry Point 构造 `ManagerBasedRLEnv(cfg=...)`。
   - 小实验（本章唯一一处）：`env.decimation=2` 后环境步变为 0.01 s，渲染步仍为 0.02 s，说明覆盖发生在 `__post_init__` 之后，由它推导的值不会跟着变。已实测（GPU 6，物理卡 7 当前不可见）。
2. 构造顺序：仿真上下文 → 场景 → 事件管理器（prestartup）→ `sim.reset()` → 命令、录制、动作、观测、终止、奖励、课程管理器 → 观测与动作空间 → startup 事件。管理器要在物理开始运行后才能创建的原因；日志顺序对照。
3. 一个环境步：`step()` 的九个阶段，各阶段的执行者、数据和本例对应；三个容易误解的结论（返回的观测供下一次动作用；奖励与终止在重置前按同一状态计算；本步奖励用旧命令）。
4. 回合重置 `_reset_idx`：课程 → 场景缓冲 → reset 事件 → 各管理器 reset（命令立即重采样、推扰计时重新开始、回合奖励累计写入日志）→ 回合步数清零；首次 `env.reset()` 走同一流程。
5. 总图：八个配置字段各由哪个管理器、在什么时候执行，任务篇各章回到这张表定位。

## 完成后

- 通读；README 第 7 章加链接和“用什么判断理解了”。
