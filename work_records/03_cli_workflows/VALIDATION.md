# 专题03验证记录

日期：2026-11-10（UTC）。使用现有Conda `isaaclab-3.0`，本地官方v3.0.0，提交`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`。

## 执行范围

检查本章帮助命令、任务发现、工程范围过滤和参数边界。通过现有环境的`bin/`选择官方`isaaclab`，未执行安装、生成、仿真或训练；没有启动可视化服务。文档中的物理GPU7只出现在带`--help`的阅读示例，未据此运行GPU计算。

除专门检查工程范围过滤的三条命令外，均从工作区根目录运行。工程范围检查在现有`projects/g1_locomotion/`执行相同的官方查询，不导入其他专题工程。

## 命令结果

| 命令 | 退出码 | 观察与结论 |
| --- | --- | --- |
| `isaaclab --help` | 0 | 顶层帮助末尾包含子命令列表 |
| `isaaclab list_envs --help` | 0 | 包含关键字与全部任务选项 |
| `isaaclab list_envs --keyword Isaac-Cartpole` | 0 | 4项：普通/相机观测各有Manager-based与Direct实现 |
| `isaaclab list_envs` | 0 | 根目录返回140项，与下一条输出一致 |
| `isaaclab list_envs --all` | 0 | 当前环境可发现140项；不是正在运行的副本数 |
| `isaaclab list_envs --keyword NoSuchTopic03Task` | 0 | 空表，未匹配不是异常 |
| `isaaclab list_envs --keyword Isaac-Cartpole --all` | 2 | 按预期拒绝互斥选项 |
| `isaaclab zero_agent --help` | 0 | 帮助后退出 |
| `isaaclab random_agent --help` | 0 | 帮助后退出 |
| `isaaclab train --rl_library rsl_rl --help` | 0 | RSL-RL训练入口帮助 |
| `isaaclab play --rl_library rsl_rl --help` | 0 | RSL-RL回放入口帮助 |
| `isaaclab --new --help` | 0 | 生成器帮助，未创建工程 |
| 本章带任务、副本数、迭代数、设备和查看器选项的完整帮助示例 | 0 | 所列选项可解析，不执行训练 |
| G1工程目录内：`isaaclab list_envs` | 0 | 仅`G1Locomotion-Velocity-Flat-G1` |
| G1工程目录内：`isaaclab list_envs --all` | 0 | 140项，与根目录全部列表一致 |
| G1工程目录内：`isaaclab list_envs --keyword Isaac-Cartpole` | 0 | 4项，与根目录关键字列表一致 |

共16次命令执行，退出码均符合预期，8项结果断言通过。命令数组、工作目录、任务ID和耗时见[verification.json](verification.json)；原始输出为本目录被Git忽略的`.log`文件。包元数据检查前后均为293项，名称及版本列表一致。

## 源码核对

- 核心包`project.scripts`声明`isaaclab.cli:cli`，CLI将`--new`传给官方模板脚本。
- `list_envs.py`读取最近上级工程声明，加载`isaaclab.tasks`入口，并按显式关键字或项目范围筛选注册信息。
- Cartpole注册明确引用`ManagerBasedRLEnv`或Direct环境子类；配置分别继承`ManagerBasedRLEnvCfg`、`DirectRLEnvCfg`。
- Cartpole两种动作实现均采用100 N缩放：Manager-based在动作项配置中声明，Direct在环境方法中处理。
- `apply_env_overrides`消费`--num_envs`，RSL-RL训练入口消费`--max_iterations`；学习库选择由`dispatch.py`处理。

文档检查覆盖工作区35份Markdown、99个本地链接、67段Bash代码，未发现失效链接或Shell语法错误；结果见[document_checks.json](document_checks.json)。`git diff --check`通过，框架子模块工作树干净。

独立只读审阅已核对教学顺序、CLI/配置行为、源码示例、链接及验证数据，未发现有实质影响的问题。最后补充了代码摘录、`mdp`来源及`RewTerm`别名的说明。

本章只改教程、导航和工作记录，框架与现有G1实现不在修改范围。帮助与任务发现通过不代表仿真、训练或机器人行为通过。
