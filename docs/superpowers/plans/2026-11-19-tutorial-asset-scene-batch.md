# 资产与场景篇（第 5、6 章）实施计划

日期：2026-11-19。依据：`docs/superpowers/specs/2026-11-14-g1-locomotion-tutorial-design.md` 第 7 节，`topics/专题编写规范.md`。

## 共同约定（来自 1—4 章审阅）

- 第 4 章起使用 `projects/g1_locomotion/.venv`，命令从工作区根目录执行。
- 只写读者照着做、判断结果所需的内容；不写本机耗时、包数等冗余数字；字段说明用表格。
- 不写向后预告；回头引用前确认被引用的章节确实讲过。
- 运行结果以本机实测为准；每章配 1—2 张插图，脚本 `images/make_ch5_6_figures.py`，沿用第 1 章的绘图工具。

## 第 5 章 接入与配置 G1 资产

核心问题：模型自带的属性、资产配置和驱动怎样共同决定关节响应？

1. 模型文件：来源、入口 USD 与三个依赖层；`inspect_usd.py` 实测 30 个刚体、29 个转动关节，左膝连接 `left_hip_yaw_link` 与 `left_knee_link`。
2. 模型自带的属性：以左膝为例，USD 中的限位（度）、驱动刚度与阻尼、力矩与速度上限、连杆质量。
3. 资产配置 `G1_CFG`：`spawn`、`init_state`、`soft_joint_pos_limit_factor`、`actuators`；`JOINT_NAMES` 只用于核对，数据列按 `robot.joint_names` 查（左膝第 9 列）。
4. 执行器：四组 `ImplicitActuatorCfg`；PD 力矩由 PhysX 在求解中计算；仿真实际采用的值（运行日志的关节信息表）与 USD 自带值对照：哪些被覆盖、哪些一致。
5. 实验：`inspect_robot.py` 固定基座，左膝目标 0.3 → 0.5 rad；读输出，稳态略低于目标的原因（小腿重力，PD 只在偏离时出力）。
6. 浮动基座对照：同样的命令加 `--no-fixed-base`，改目标前左膝已被体重压弯到 0.357 rad；说明负载的影响，固定基座结果不能代表站立，本实验也不证明能站稳。

已实测：`inspect_usd` 与 `inspect_robot`（固定 / 浮动基座各一次），输出见 `/tmp` 日志，写进正文的数值以此为准。

## 第 6 章 组织场景与仿真节奏

核心问题：多台 G1 放在哪里，地面和传感器信息从哪来，仿真按什么节奏推进？

1. 场景配置 `FlatSceneCfg` 的五个字段与 `num_envs`、`env_spacing`。
2. 场景路径：`{ENV_REGEX_NS}` 展开为 `/World/envs/env_<i>`；地图和灯光是全局对象；不同环境之间默认不碰撞（`filter_collisions=True`）。
3. 地形与环境原点：9 × 21 块 8 m 平地；环境原点取自地形块原点（行随机 0—8，列按环境序号均分），多台 G1 可能落在同一原点，互不碰撞；所以 `env_spacing` 不决定实际间距。
4. 高度扫描 `RayCasterCfg`：起点、对齐方式、17 × 11 = 187 条射线、只测地图、更新周期。
5. 接触传感器 `ContactSensorCfg`：作用的刚体、历史 3 帧、离地时间、每个物理步更新。
6. 仿真节奏与物理参数：0.005 s × 4 = 0.02 s，20 s 回合 = 1000 个环境步；`render_interval`；`PhysxCfg` 接触缓冲；默认材质取自地形。
- 运行：不另跑；引用第 4 章 `zero_agent` 日志中场景信息（全局对象 `/World/ground`、源环境 `/World/envs/env_0`）。

## 完成后

- 每章从头通读一遍；更新 README 的链接与“用什么判断理解了”；设计文档如有偏离同步修改。
- 交用户审阅后再进入环境机制篇。
