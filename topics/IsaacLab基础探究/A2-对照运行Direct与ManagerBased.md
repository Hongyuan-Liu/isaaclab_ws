# 对照运行Direct与Manager-based

## 1. 对照的问题

主线各章用管理器配置组织G1任务。本附录用官方Cartpole运行两种工作流，回答：任务职责不变时，动作、观测、奖励和重置分别写在哪里，框架由谁调用？

这里使用官方已有实现，不把主线G1工程改成另一种工作流。手动`sim.step()`的场景脚本只是仿真接口实验，不等于Direct强化学习环境。

## 2. 先找到两项任务

`isaaclab`是已安装的官方入口，`list_envs`查询任务注册表，不启动仿真。先激活已有环境：

```bash
uv run isaaclab list_envs --keyword Isaac-Cartpole
```

本地注册中，`Isaac-Cartpole`引用`ManagerBasedRLEnv`，`Isaac-Cartpole-Direct`引用继承`DirectRLEnv`的`CartpoleEnv`。选择任务ID就选择了各自的环境与配置，不需要另加一个“Direct模式”开关。

## 3. 运行同样步数的零动作检查

官方`zero_agent`不加载训练权重，向环境提供零或保持动作。先确认本地选项：

```bash
uv run isaaclab zero_agent --help
```

然后分别运行。两条命令均使用物理GPU7、2个环境、120个环境步，无查看器，并显式选择本课程的Isaac Sim/PhysX：

```bash
CUDA_VISIBLE_DEVICES=7 OMNI_KIT_ACCEPT_EULA=yes uv run isaaclab zero_agent \
  --task Isaac-Cartpole --num_envs 2 --max_steps 120 \
  --device cuda:0 --viz none physics=isaacsim_physx
```

```bash
CUDA_VISIBLE_DEVICES=7 OMNI_KIT_ACCEPT_EULA=yes uv run isaaclab zero_agent \
  --task Isaac-Cartpole-Direct --num_envs 2 --max_steps 120 \
  --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`physics=isaacsim_physx`是官方预设选择语法，使用`键=值`，没有前导`--`；它选择物理后端。默认预设可能选Newton，因此本附录显式指定PhysX。`--viz`仍只选择查看器。

这两个任务都将小车动作1映射为100 N目标力，零动作在本例就是0 N。任务会按终止条件自动重置；120步不保证正好跑完一个回合。两者`dt=1/120 s`、`decimation=2`，120个环境步推进2 s仿真时间。

本检查的验收是：两项任务都能创建、接受动作并完成步数。零动作不负责平衡杆，杆倒下不代表框架有错误。两种实现的观测排列和奖励细节应对照源码，不能直接互换训练权重，也不能用一次运行耗时宣称哪种工作流更快。

## 4. 沿代码找到执行者

两项任务都要完成动作、观测、评分、结束判断和重置。先按职责对照，再看缩放动作时具体由谁执行。

| 职责 | Manager-based | Direct |
| --- | --- | --- |
| 组织配置 | `CartpoleEnvCfg(ManagerBasedRLEnvCfg)` 组合各管理项 | `CartpoleEnvCfg(DirectRLEnvCfg)` 提供场景、动作维度、缩放等参数 |
| 处理与施加动作 | `JointEffortActionCfg` 及动作管理器 | `_pre_physics_step` 与 `_apply_action` |
| 组织观测 | 观测项函数及观测管理器（ObservationManager） | `_get_observations` |
| 评分 | 奖励项函数及奖励管理器（RewardManager） | `_get_rewards` |
| 结束条件 | 终止管理器（TerminationManager）区分失败和超时 | `_get_dones` 返回失败和超时 |
| 重置 | 事件管理器（EventManager）执行配置的 reset 事件 | `_reset_idx` 写入所选环境状态 |
| 物理步与循环 | 框架环境基类组织执行 | 框架环境基类组织执行 |

Manager-based 的配置引用函数或动作类，管理器实例在运行时调用它们。Direct 由基类在对应阶段调用任务环境方法，两者都不需要在训练入口中重写全部任务逻辑。

以下对照采用固定的 v3.0.0 官方 Cartpole。其代码位于框架包的 `isaaclab_tasks/core/cartpole/`：`__init__.py` 关联任务 ID，`cartpole_manager_env_cfg.py` 定义管理器工作流配置，`cartpole_direct_env_cfg.py` 提供 Direct 参数，`cartpole_direct_env.py` 实现 Direct 环境。路径用于说明职责，以下摘录只供阅读，不构成另一套可运行环境。

### 4.1 Manager-based 怎样组合功能

官方 `CartpoleEnvCfg` 继承 `ManagerBasedRLEnvCfg`。场景由场景系统创建，动作、观测、奖励、终止和事件由各自管理器组织。

| 配置 | 通用职责 | 当前 Cartpole 实现 |
| --- | --- | --- |
| `scene` | 声明环境中的对象及布置 | 小车倒立摆、地面和光照 |
| `actions` | 规定输入动作怎样成为控制目标 | 动作乘 100 后成为小车平移关节的目标力 |
| `observations` | 选择并处理提供给策略等使用者的数据 | 相对默认值的关节位置和速度 |
| `rewards` | 定义评分函数和权重 | 存活、杆角偏差、小车和杆的速度等 |
| `terminations` | 定义失败与时间截断条件 | 小车越界、回合超时 |
| `events` | 组织初始化、回合重置或间隔操作 | 本例在重置时随机设置关节状态 |

需要目标采样或难度调整时，还可配置命令与课程管理器；不能把当前 Cartpole 的六类设置当成框架功能的全部范围。

先看动作配置。下面保留官方 `ActionsCfg` 的完整定义，并补齐阅读所需的导入。任务的 `mdp` 模块汇集可复用功能，其中 `JointEffortActionCfg` 来自官方 `isaaclab.envs.mdp`：

```python
from isaaclab.utils import configclass
from isaaclab_tasks.core.cartpole import mdp

@configclass
class ActionsCfg:
    joint_effort = mdp.JointEffortActionCfg(
        asset_name="robot",
        joint_names=["slider_to_cart"],
        scale=100.0,
    )
```

| 接口说明 | 本例含义 |
| --- | --- |
| 功能与角色 | `JointEffortActionCfg` 是关节施力动作配置类，声明怎样把动作转换为目标 |
| 来源与调用形式 | 官方接口，由任务 `mdp` 模块导出；在 `ActionsCfg` 中创建配置项 |
| 关键输入 | `asset_name` 是场景资产名字符串；`joint_names` 选择小车平移关节；`scale=100.0` 让动作 1 对应 100 N 目标力 |
| 默认与省略 | 此处显式设置缩放，未设置的 `offset` 默认 0.0；不声明额外的动作裁剪 |
| 输出与副作用 | 得到配置对象；仅定义这段配置不会加载机器人、施力或推进物理 |
| 时机与选择依据 | 环境使用该配置创建动作项；运行时动作管理器组织处理，动作项缩放输入并设置关节控制目标 |

奖励也采用“选择函数并设置参数”的组织方式。例如，官方 `RewardsCfg` 中的存活项为 `alive = RewTerm(func=mdp.is_alive, weight=1.0)`。`RewTerm` 是从 `isaaclab.managers` 导入的 `RewardTermCfg` 别名；`func` 引用评分函数，`weight` 设置权重，奖励管理器负责调用和汇总。函数既可以复用官方实现，也可以由开发者编写。

### 4.2 Direct 怎样实现同样的职责

官方 `CartpoleEnv` 继承 `DirectRLEnv`。环境配置仍提供场景、仿真周期、动作维度和任务参数；具体任务逻辑位于以下方法中：

| 方法 | 职责 |
| --- | --- |
| `_pre_physics_step(actions)` | 处理一批新输入动作 |
| `_apply_action()` | 把处理后的控制目标设置到机器人对象 |
| `_get_observations()` | 生成观测数据 |
| `_get_rewards()` | 计算奖励 |
| `_get_dones()` | 判断失败和超时 |
| `_reset_idx(env_ids)` | 重置指定并行环境 |

小车动作同样使用缩放值 100。构造时，环境从配置的 `action_scale` 取得该值；`self.cartpole` 保存场景中的机器人对象，`self._cart_dof_idx` 保存按关节名查到的小车关节索引。下面摘录同一环境类的两个方法；`torch.Tensor` 表示 PyTorch 张量，`actions` 的形状为 `(N, 1)`，其中 N 为并行环境数：

```python
def _pre_physics_step(self, actions: torch.Tensor) -> None:
    self.actions = self.action_scale * actions

def _apply_action(self) -> None:
    self.cartpole.set_joint_effort_target_index(
        target=self.actions,
        joint_ids=self._cart_dof_idx,
    )
```

动作 1 经缩放得到 100 N。框架基类组织调用阶段，任务方法负责处理数据与设置目标。这里设置的是机器人对象的目标缓冲，环境随后写入后端并推进物理，才能得到运动结果。

`set_joint_effort_target_index` 是官方机器人对象的方法，`target` 在本例为 `(N, 1)` 的目标力张量，`joint_ids` 指定小车关节；省略的 `env_ids=None` 表示所有环境。该方法返回 `None`，只修改目标缓冲；它在这个固定版本中已标记弃用，以上保留的是当前官方 Cartpole 实际使用的调用。

两种工作流的差别在于任务逻辑怎样组织。修改缩放时，应沿配置值和实际使用者查找，而不是看到相同的 100 就认为两套环境的所有接口与权重都兼容。

## 5. 怎样接入相同的学习库

两项任务都注册了 RSL-RL 算法配置。训练与策略演示分别由官方公共入口 `isaaclab_rl.entrypoints.run_train_cli` 和 `run_play_cli` 选择学习库实现。选择 RSL-RL 后，仍根据 `--task` 选择环境，再通过 wrapper（环境接口适配器）对接 runner（组织采样与更新的训练控制器）。查看它们的任务帮助：

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --help
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --help
```

这里的两条帮助命令不执行训练。选择相同学习库不意味着两种任务的配置和网络权重自动兼容。

## 6. 练习

把小车动作的缩放从100改成50，先指出两种实现各要改哪里的配置、实际由谁消费，再说明动作1的新单位和值。不必为了比较工作流去改官方子模块；在自建工程中复制任务并用新ID注册后再改。

若只想新增一个可复用奖励，Manager-based通常新增函数并配置`RewardTermCfg`；Direct通常在奖励方法中显式组织计算。应按任务复杂度、已有组件和维护需求选择，不能仅凭文件数量判断优劣。

只有两项任务都完成指定步数，才能判定本附录的运行检查通过；源码对照本身不能证明仿真已经运行。

官方概念与实现对照可查阅 [Direct 与 Manager-based 工作流](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/task_workflows.html)。
