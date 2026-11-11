# Isaac Lab 3.0 Manager-based 学习专题

目标：从机器人模型建立学习任务，理解assets/tasks下的配置与执行机制，完成训练、分析和演示，并能独立接入新机器人、增加新任务。

课程按目标重新设计，不沿用现有专题的顺序、数量或实现方式。以G1平地运动控制为主线，采用本地Isaac Lab v3.0.0、Conda isaaclab-3.0和Isaac Sim 6.2/PhysX。Direct用于理解工作流差异，完整实践放附录。

## 学习路线

14个专题均已提供教程，需要实现的章节各有独立工程。专题04—11已完成有限仿真检查；专题12—14已完成短训练，续训、评估及显示验证的具体范围见[统一验收](../work_records/course_completion/VALIDATION.md)。短运行通过不等于策略已经学会站立或行走，读者理解通过章末练习自查。章节细则与工程覆盖清单见[专题规划](../work_records/topic_projects/专题规划.md)。

| 专题 | 学习目标 |
| --- | --- |
| [01 认识Isaac Lab 3.0](01_isaaclab_overview/docs/认识IsaacLab3.0.md) | 框架定位、生态、与2.x的区别及当前选用组合 |
| [02 环境搭建与检查](02_environment/docs/搭建与检查IsaacLab环境.md) | 理解组件职责，完成Conda、Isaac Sim与Isaac Lab安装及基本命令检查 |
| [03 官方命令与工作流](03_cli_workflows/docs/使用官方命令并认识任务工作流.md) | 会读帮助、发现任务、理解命令选项，区分Direct与Manager-based |
| [04 创建Manager-based工程](04_project_basics/docs/创建ManagerBased工程.md) | 生成、安装、目录职责、任务注册和配置加载 |
| [05 机器人资产](05_robot_assets/docs/接入与配置G1资产.md) | 获取模型，配置初态、执行器、PD、限制及物理属性 |
| [06 场景与传感器](06_scene_sensors/docs/组织场景与读取传感器.md) | 地形、并行原点、材质、接触/高度数据与仿真周期 |
| [07 命令、动作与控制](07_commands_actions/docs/速度命令与关节位置动作.md) | 目标采样、动作缩放/偏置/裁剪、关节顺序和实际控制 |
| [08 观测与历史](08_observations/docs/观测缩放噪声与历史.md) | actor/critic输入、量级、噪声、归一化及历史排列 |
| [09 奖励与终止](09_rewards_terminations/docs/奖励终止与MDP函数.md) | 从目标选择MDP函数，解释公式、权重、失败和超时 |
| [10 事件、随机化与推扰](10_events_randomization/docs/事件随机化重置与推扰.md) | 采样对象/分布/时机、初态、物理随机化与扰动 |
| [11 课程与难度](11_curriculum/docs/课程与难度调整.md) | 评分、触发、统计窗口、范围更新和上限 |
| [12 训练与指标分析](12_training/docs/训练PPO与分析指标.md) | run_train_cli执行链、PPO、TensorBoard、检查点与续训 |
| [13 策略演示与评估](13_policy_playback/docs/策略演示评估与可视化.md) | run_play_cli、评估、Kit/Viser、录制和导出 |
| [14 独立扩展实践](14_task_extension/docs/接入新机器人与新增站立任务.md) | 新机器人接入与新增任务的实现、训练和验证 |

附录：[查看器、SSH浏览器与录制](appendix/01_visualization/docs/选择查看器与录制方式.md)、[Direct与Manager-based运行对照](appendix/02_direct_workflow/docs/对照运行Direct与ManagerBased.md)。

## 每章怎样学习

先说明目标、概念、职责和实现思路，再讲接口与代码，最后运行并验证。参数讲清作用对象、来源、数值、单位、坐标系、形状和生效时机；随机量还要讲清分布、采样粒度及重采样规则。

每章完成一次有明确问题的小修改或对照检查，说明观察到什么、能证明什么、尚未验证什么。运行成功、策略行为达标和读者掌握原理分别验收。

## 教程与工程组织

概念和环境章节以文档为主。需要代码的专题在topics/NN_主题/下并列放docs/与按用途命名的独立工程；不提前建立空工程。各章包名和任务ID唯一，不跨专题导入运行代码。

工程使用官方External和src布局，模型与资产配置归assets/，任务及算法配置归tasks/；主线使用官方训练/策略演示入口。基础接口实验要说明它如何进入Manager-based任务。

[独立G1工程](../projects/g1_locomotion/README.md)作为最终功能参照，讲解仍围绕当前学习目标。完整要求见[专题编写规范](专题编写规范.md)，环境和仓库使用见[工作区README](../README.md)。
