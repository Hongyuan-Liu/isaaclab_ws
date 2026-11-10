# 工作记录

这里保留当前专题与工程的计划、验收证据和必要维护工具。学习与运行请先看工作区README、topics/README.md和工程README；历史日志中的旧路径、旧目录组织不代表当前用法。

## 当前记录导航

| 内容 | 入口 |
| --- | --- |
| 学习路线规划 | [topic_projects/专题规划.md](topic_projects/专题规划.md) |
| 专题01创建工程 | [01_project/AUDIT.md](01_project/AUDIT.md) |
| 专题02仿真 | [02_simulation/VALIDATION.md](02_simulation/VALIDATION.md) |
| 专题03资产 | [03_robot_asset/VALIDATION.md](03_robot_asset/VALIDATION.md) |
| 专题04关节控制 | [04_robot_control/VALIDATION.md](04_robot_control/VALIDATION.md) |
| 专题05并行场景 | [05_parallel_scene/VALIDATION.md](05_parallel_scene/VALIDATION.md) |
| 专题06强化学习环境 | [06_rl_environment/VALIDATION.md](06_rl_environment/VALIDATION.md) |
| 专题07训练与续训 | [07_ppo_training/VALIDATION.md](07_ppo_training/VALIDATION.md) |
| 专题08评估与回放 | [08_evaluation/VALIDATION.md](08_evaluation/VALIDATION.md) |
| 专题09速度跟踪 | [09_locomotion/VALIDATION.md](09_locomotion/VALIDATION.md) |
| 专题10目标高度任务 | [10_task_development/VALIDATION.md](10_task_development/VALIDATION.md) |
| 官方训练入口迁移验收 | [official_training_cli/VALIDATION.md](official_training_cli/VALIDATION.md) |
| 工作区Git同步准备 | [repository_sync/VALIDATION.md](repository_sync/VALIDATION.md) |
| 独立G1工程当前状态 | [g1_locomotion/STATE.md](g1_locomotion/STATE.md) |
| 远程桌面部署与维护 | [novnc_remote_desktop/README.md](novnc_remote_desktop/README.md)、[管理脚本说明](novnc_remote_desktop/tools/README.md) |

## 清理与保留原则

2026-11-10按用户授权清理过时内容：

- 删除已废弃专题及旧目录方案的记录、代码备份、isaaclab_demo归档与Python缓存。
- 删除旧G1任务验证权重、导出模型、已废弃模块的工具和初版验收记录；当前工程中的模型与权重保留。
- 合并重复文档修改记录，保留最新README验收摘要；删除可再生成的帮助文本。
- 保留现行专题的日志、图表与验收结论，以及G1功能对照、配置拆分、路径迁移和远程桌面维护记录。

清理前1180个文件、约195.5MiB；删除729个文件、约187.1MiB，清理后452个文件、约8.45MiB。没有修改框架、专题工程、训练工程、Conda环境或远程桌面部署。

清理后核对：当前教程与工程的256个本地链接仍有效，保留记录的152个链接无断链；当前G1工程8个.pt文件的SHA-256与清理前一致。

后续只为有实质变化的工作保留必要记录，优先更新现有摘要，不长期累积可再生成的输出和整份源码备份。
