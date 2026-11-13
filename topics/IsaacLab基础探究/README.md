# Isaac Lab 3.0 学习文档

以G1机器人和Manager-based工作流为主线，学习模型接入、任务配置与机器人学习。接口以本地Isaac Lab v3.0.0为准，运行沿用Conda `isaaclab-3.0`和Isaac Sim 6.2/PhysX。

## 当前文档

| 顺序 | 文档 | 内容 |
| --- | --- | --- |
| 1 | [认识Isaac Lab 3.0](1-认识IsaacLab3.0.md) | 框架定位、生态与版本变化 |
| 2 | [搭建与检查环境](2-搭建与检查IsaacLab环境.md) | 组件职责、安装与检查 |
| 3 | [官方命令与任务工作流](3-使用官方命令并认识任务工作流.md) | 命令用法、Direct与Manager-based |
| 4 | [创建Manager-based工程](4-创建ManagerBased工程.md) | 官方生成器、工程结构、配置与任务运行 |
| 5 | [接入与配置G1资产](5-接入与配置G1资产.md) | 模型、初态、物理属性、PD与关节检查 |
| 6 | [组织场景与配置传感器](6-组织场景与配置传感器.md) | 地形、并行环境、接触与高度传感器 |

附录：[查看器与录制](A1-选择查看器与录制方式.md)、[Direct与Manager-based对照](A2-对照运行Direct与ManagerBased.md)。

## 文档与代码

本文档组集中放在`topics/IsaacLab基础探究/`，组内保留编号文件，不为每篇文章创建子目录。可运行工程统一放在`projects/`：

- [g1_locomotion](../../projects/g1_locomotion/README.md)：G1资产检查、速度任务、训练和策略演示。

编写与维护遵循[专题编写规范](../专题编写规范.md)。当前保留01—06，07—14已删除，后续内容另行规划。
