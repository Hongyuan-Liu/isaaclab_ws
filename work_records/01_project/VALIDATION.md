# 专题 01 验证记录

## 交付内容

正式专题目录 `topics/01_project/` 下仅有并列的 `docs/` 与独立工程 `cartpole_basics/`。工程由本地官方 v3.0.0 生成，包名为 `cartpole_basics`，任务 ID 为 `CartpoleBasics-Balance-Cartpole`。未修改生成的任务/算法实现或框架源码，工程 README 改为指向同级教程的简短入口。

实际生成命令：

```bash
isaaclab --new --non_interactive --task_type external \
  --project_path /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/topics/01_project \
  --name cartpole_basics --author liuhongyuan \
  --initial_content cartpole --task_name balance --robot_name cartpole \
  --workflow manager-based:single-agent --rl_library rsl_rl --rl_algorithm ppo
```

输出见 `generation.log`。教程先介绍开发目标、概念和职责，再介绍生成、接入环境、任务发现和有限步运行；没有引入完整 MDP/训练实现。

## 包接入和临时内容清理

- `packages_before.json` 和 `packages_after.json` 对比：移除 `topic01_project 0.1.0`，加入 `cartpole_basics 0.1.0`，既有包版本全部保持。
- 安装命令 `python -m pip install --no-deps -e ./topics/01_project/cartpole_basics`，退出码 0，见 `install.log`。现有 `isaaclab-dev` 和框架子包没有重装。
- 原临时专题先归档为 `previous_topic01.tar.gz`，删除前两次核对文件哈希一致；原目录及其可编辑包入口均已清理。根目录 demo 仍保持已删除状态。
- 任务入口解析到正式工程 `src/cartpole_basics/tasks/__init__.py`；没有手动设置本专题 PYTHONPATH。生成的 `tests/test_registration.py` 通过 `runpy` 加载并直接调用其中的测试函数，断言通过，没有另装 pytest。
- 官方 `isaaclab list_envs --keyword CartpoleBasics --show_presets` 正常列出新任务及物理预设，见 `list_envs.log`。

## 物理与可视化

运行前所有 GPU 空闲，本次用宿主机 GPU 6，进程内 `cuda:0`，Isaac Sim/PhysX。

| 模式 | 配置与结果 | 日志 |
| --- | --- | --- |
| none | 4 副本、120 环境步、退出码 0；观测 `(4, 4)`，动作 `(4, 1)` | `cartpole_none.log` |
| viser | 同一任务和物理后端，4 副本、3600 环境步、退出码 0；HTTP 200，WebSocket 接收批量网格、GLB 和位姿消息；8080 释放 | `cartpole_viser.log`、`viser_checks.log` |

Viser 验收用 `check_viser.py`，只在工作记录中；没有额外的生产代码或第二套仿真循环。启动时无 X 显示检测和批量透明度更新提示未阻止检查完成。未人工验证用户本机浏览器的实际画面和控件，也没有进行训练。

## 静态和复核

`check_project.py` 检查当前教程、入口说明和约定共 6 份文档、22 个相对链接、6 个代码块、13 个工程 Python 文件，以及 15 个本地框架源码路径，均通过。还检查真实安装入口、注册、依赖版本、专题目录分层、`.runtime` 和 `setup` 状态，结果见 `project_checks.log`。

独立只读复核指出 `list_envs --show_presets` 也会解析和验证配置。已对照本地列表命令与 Hydra 实现修正教程，明确配置解析与创建物理环境的区别，并说明 `random_agent` 中实际的配置、`gym.make`、reset 和 step 调用。其余生成器参数、包/任务名、物理和可视化选项核对通过。

最终检查只重复文档、安装及服务释放验证，不重复物理实验；框架仍为干净的 v3.0.0。G1 模型、既有训练产物与旧 unitree_rl 未修改。


## 教学顺序修订

按用户反馈，先介绍官方生成器的用途、生成内容与使用入口，再依本地向导顺序解释工程位置、名称与初始内容、工作流、算法配置。External/Internal 与 Manager-based/Direct 已移至所属步骤首次介绍。专题编写规范与 AGENTS 同步补充“先工具、后选项”的要求。仅调整文档，链接及命令语法通过，未重复安装或运行物理仿真。


## 命令入口入门补充

按首次接触 Isaac Lab 的读者补充框架基本作用、isaaclab 命令来源、Conda 激活后的可用性、功能选项与子命令、帮助查询方式；说明 pip、运行命令换行与 SSH 转发的本例含义。总帮助、生成器帮助、list_envs 帮助、random_agent 帮助均在现有 Conda 实际执行并返回 0，日志分别保存为 cli_help.log、generator_help.log、list_envs_help.log、random_agent_help.log。本次只改文档，没有重装环境或启动物理仿真。


## 整体教学审核后的交付

详细问题、修订与未定位日志见 [AUDIT.md](AUDIT.md)。正文已集中重写并独立复核，补齐基础概念与操作路径。持续观察不再设置步数上限，已实际验证串流、保持运行、SIGINT 停止及服务释放。最终检查为 6 文档、28 链接、9 代码块、13 Python 文件和 15 框架路径通过。环境中观察到的插件启动报错如实保留，不将流程成功扩大为全部插件无错误。


## 工程职责概览补充

第 6 节补充本工程实际目录、模块职责、模板已提供内容、开发自己的任务时应增加的位置，以及后续专题的实施安排；通过现有 RewardsCfg.pole_pos 与 mdp.joint_pos_target_l2 的引用示例说明配置和计算函数的关系。目录与职责对照本地官方生成器文档和实际文件核验，后续专题仍标记为逐章实施，没有新增代码或重跑物理实验。命令保留用户指定 GPU 7，历史验证设备仍为实际 GPU 6。
