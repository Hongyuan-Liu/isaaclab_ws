# 专题 02 实施计划

依据用户已确认的 [专题规划](../topic_projects/专题规划.md)，本次只实现仿真启动、初始化、物理步、显示刷新与退出。

## 设计

专题目录 `topics/02_simulation/` 下并列放 `docs/` 和官方 Blank 工程 `simulation_basics/`。在工程 `scripts/run_simulation.py` 写一份完整物理主流程，全部导入放头部；复用官方默认 Viser，不增加显示模块或第二套循环。

最终场景为空，不放地面、灯光或动态物体。SimulationCfg 显式选 `PhysxCfg()`（Isaac Sim/PhysX）、dt 默认 0.01 秒、显示间隔默认 1，并设 use_fabric=False。命令行增加 `--dt`、`--steps`、`--render-every`；steps 省略则持续运行，设置正整数则自动退出，延续专题 01 的交互观察习惯。设备/显示选项由官方 add_launcher_args 注册，默认不显示。

直接脚本的物理循环在第 N 个已完成物理步传入 `render=(N % render_every == 0)`；SimulationCfg.render_interval 提供同一显示间隔，两者一致。本地 v3.0.0 的 SimulationContext.step 不自动按 render_interval 取模，必须在调用者中明确请求刷新。

只在循环结束打印一行实际物理步计数、累计仿真时间和循环现实耗时。后者使用标准库 perf_counter，排除启动、场景创建及清理，不堆叠计时实验。

先启动运行时，再创建 SimulationContext 和场景；reset 完成初始化后步进；finally 中 clear_instance 释放仿真，再退出 launch_simulation 上下文关闭运行时。结果在上下文内输出，因为 Kit 关闭可能结束进程。

Blank 工程没有注册任务。实验脚本仅导入已安装的 Isaac Lab 及后端接口，当前不需要安装本工程包或执行任务注册；说明与专题 01 发现新任务包的区别。不更改现有运行依赖。

## 步骤

- [x] 使用官方生成器生成 Blank 工程，保存实际命令和来源记录。
- [x] 先写端到端检查工具，确认尚无脚本时失败，再实现完整脚本与注释。
- [x] 完成中文教程：目标→概念→职责/顺序→重要接口→代码→运行/结果→少量练习；说明本例新添了什么、模块为何不需要都填。
- [x] 验证帮助、非法参数不会启动运行时；GPU 7 上运行 120 步无显示检查；Viser 使用显示间隔 2，验证空场景初始化、持续运行及 Ctrl+C 清理。
- [x] 核对 PhysicsCfg 后端、步计数、刷新行为、资源释放、依赖未变、源码/链接/语法。将结果与具体局限补入教程。
- [x] 独立复核教程的前置概念、调用语义和物理时间解释，修正明确问题；同步目录与前后章链接。

## 约束

不改框架源码、旧 unitree_rl、机器人模型，不安装/升级运行依赖，不提前实现后续专题。详细日志与验证脚本放本目录。教程命令统一 GPU 7。当前无动态物体，初始化和步进检查不能证明机器人控制正确。

## 实施中的范围调整

初版直接调用 GroundPlaneCfg.func 向 USD 添加地面。无显示运行成功，但 Viser 协议没有模型节点，且 Fabric 每步产生 GPU 变换更新回退警告。检查本地 create_newton_builder、NewtonBackend 和 ViserVisualizer.initialize：PhysX 场景下的 Newton 可视表示来自共享 builder，直接添加 USD Prim 不会自动登记显示模型。协议诊断也只有 WorldAxes、ambient_light、GUI 和相机消息，没有模型形状。

本章目标为最小生命周期，决定保留空场景，把资产声明与显示模型登记留给后续资产专题，不在此章引入 Cloner/InteractiveScene。关闭空场景无需的 Fabric 状态同步；这不改变 GPU 设备选择。最终无显示和 Viser 两种模式重新验证成功，未再出现重复 Fabric 警告。教程只呈现最终实现，原始失败日志和诊断保留于本目录。

## 完成状态

最终检查通过：6 个 Python 文件语法、15 个官方本地源码引用、52 个文档文件链接、文档 Bash 语法；293 个已安装包名称与版本保持不变。框架工作树干净且标签为 v3.0.0，.runtime 保留，setup 不存在。独立复核无阻断问题。测试结束 GPU 恢复空闲，8080 释放，未遗留本次仿真服务。
