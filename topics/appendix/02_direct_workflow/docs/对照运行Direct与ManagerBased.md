# 对照运行Direct与Manager-based

## 1. 对照的问题

主线各章用管理器配置组织G1任务。本附录用官方Cartpole运行两种工作流，回答：任务职责不变时，动作、观测、奖励和重置分别写在哪里，框架由谁调用？

这里使用官方已有实现，不把主线G1工程改成另一种工作流。手动`sim.step()`的场景脚本只是仿真接口实验，不等于Direct强化学习环境。

## 2. 先找到两项任务

`isaaclab`是已安装的官方入口，`list_envs`查询任务注册表，不启动仿真。先激活已有环境：

```bash
conda activate isaaclab-3.0
isaaclab list_envs --keyword Isaac-Cartpole
```

本地注册中，`Isaac-Cartpole`引用`ManagerBasedRLEnv`，`Isaac-Cartpole-Direct`引用继承`DirectRLEnv`的`CartpoleEnv`。选择任务ID就选择了各自的环境与配置，不需要另加一个“Direct模式”开关。

## 3. 运行同样步数的零动作检查

官方`zero_agent`不加载训练权重，向环境提供零或保持动作。先确认本地选项：

```bash
isaaclab zero_agent --help
```

然后分别运行。两条命令均使用物理GPU7、2个副本、120个环境步，无查看器，并显式选择本课程的Isaac Sim/PhysX：

```bash
CUDA_VISIBLE_DEVICES=7 OMNI_KIT_ACCEPT_EULA=yes isaaclab zero_agent \
  --task Isaac-Cartpole --num_envs 2 --max_steps 120 \
  --device cuda:0 --viz none physics=isaacsim_physx
```

```bash
CUDA_VISIBLE_DEVICES=7 OMNI_KIT_ACCEPT_EULA=yes isaaclab zero_agent \
  --task Isaac-Cartpole-Direct --num_envs 2 --max_steps 120 \
  --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`physics=isaacsim_physx`是官方预设选择语法，使用`键=值`，没有前导`--`；它选择物理后端。默认预设可能选Newton，因此本附录显式指定PhysX。`--viz`仍只选择查看器。

这两个任务都将小车动作1映射为100 N目标力，零动作在本例就是0 N。任务会按终止条件自动重置；120步不保证正好跑完一个回合。两者`dt=1/120 s`、`decimation=2`，120个环境步推进2 s仿真时间。

本检查的验收是：两项任务都能创建、接受动作并完成步数。零动作不负责平衡杆，杆倒下不代表框架有错误。两种实现的观测排列和奖励细节应对照源码，不能直接互换训练权重，也不能用一次运行耗时宣称哪种工作流更快。

## 4. 沿代码找到执行者

| 职责 | Manager-based | Direct |
| --- | --- | --- |
| 组织配置 | `CartpoleEnvCfg(ManagerBasedRLEnvCfg)`组合各管理项 | `CartpoleEnvCfg(DirectRLEnvCfg)`提供场景、动作维度、缩放等参数 |
| 处理与施加动作 | `JointEffortActionCfg`及动作管理器 | `_pre_physics_step`与`_apply_action` |
| 组织观测 | 观测项函数及ObservationManager | `_get_observations` |
| 评分 | 奖励项函数及RewardManager | `_get_rewards` |
| 结束条件 | TerminationManager区分失败/超时 | `_get_dones`返回失败和超时 |
| 重置 | EventManager执行配置的reset事件 | `_reset_idx`写入所选副本状态 |
| 物理步与循环 | 框架环境基类执行 | 框架环境基类执行 |

Manager-based中的配置会引用函数或动作类，管理器实例在运行时调用它们。Direct则由基类在生命周期阶段调用任务环境方法。两种方式都不是在`train.py`里手写所有机器人逻辑。

源码从[注册](../../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/__init__.py)开始，分别看[Manager配置](../../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py)、[Direct配置](../../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env_cfg.py)和[Direct环境](../../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py)。

## 5. 怎样接入相同的学习库

两项任务都注册了RSL-RL算法配置。官方训练入口选择RSL-RL后，仍根据`--task`加载对应环境，之后统一连接wrapper和runner。查看它们的任务帮助：

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --help
isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --help
```

完整训练、续训与指标分析按[专题12](../../../12_training/docs/训练PPO与分析指标.md)进行；这里的两条帮助命令不执行训练。选择相同学习库不意味着两种任务的配置和网络权重自动兼容。

## 6. 练习

把小车动作的缩放从100改成50，先指出两种实现各要改哪里的配置、实际由谁消费，再说明动作1的新单位和值。不必为了比较工作流去改官方子模块；在自建工程中复制任务并用新ID注册后再改。

若只想新增一个可复用奖励，Manager-based通常新增函数并配置`RewardTermCfg`；Direct通常在奖励方法中显式组织计算。应按任务复杂度、已有组件和维护需求选择，不能仅凭文件数量判断优劣。

本附录的实际运行状态见[统一验收](../../../../work_records/course_completion/VALIDATION.md)，不以源码存在替代仿真验证。
