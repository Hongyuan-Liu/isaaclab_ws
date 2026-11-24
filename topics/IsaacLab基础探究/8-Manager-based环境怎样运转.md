# Manager-based 环境怎样运转

![第 8 章封面：Manager-based 环境怎样运转](images/8-00-封面.svg)

第 7 章看过，环境配置把 G1 任务组织成八个配置字段。这些配置都只是声明：写下“每回合开始时随机设置初态”，并不会自己执行。那么，谁读取这些声明、按什么顺序创建对象、每个环境步里先做什么后做什么？本章回答这个问题：从任务 ID 到每个环境步，框架按什么顺序执行什么。

讲解对象是 Isaac Lab 提供的环境类 `ManagerBasedRLEnv` 和它的父类 `ManagerBasedEnv`，结合本例的配置。第 1 节先看环境由什么组成，以及任务 ID 怎样变成一个环境对象；第 2 节看环境对象构造时，场景和各个管理器按什么顺序创建；第 3 节拆开一个环境步；第 4 节看回合结束的环境怎样重置；第 5 节把八个配置字段与执行时机汇成一张总图，后面讲命令、动作、观测、奖励、终止、事件和课程时，都可以回到这张表定位。

## 1. 环境由场景和管理器组成

一个强化学习环境每一步都要做很多事：换算动作、推进物理、判断回合是否结束、算奖励、重置、换目标、算观测。第 1 章讲过，Manager-based 写法把这些事按职责分成几类，每一类交给一个管理器（Manager）。

管理器是 Isaac Lab 的运行对象。每个管理器读取环境配置里对应的一个字段，例如奖励管理器读 `rewards`；字段里列出的每个条目叫一个项（term），写明调用哪个函数、传什么参数、权重多少；管理器在规定的时机调用这些函数，汇总结果，并保存需要的数据，例如每一项的回合累计。用户要做的，是写配置、选函数，而不是写调度逻辑：

```text
环境配置的一个字段（例如 rewards）
  ├─ 项 track_linear：func=..., weight=1.0, params={...}
  ├─ 项 alive：func=..., weight=0.15
  └─ ...
        │ 构造环境时
        ▼
对应的管理器（奖励管理器）
     每个环境步的固定时机：依次调用各项的函数 → 乘权重 → 求和，并记下各项的回合累计
```

场景不是管理器：它不由“项”组成，而是装着地图、机器人、传感器这些对象，负责创建它们、在每个物理步与物理引擎交换数据。管理器的项都要从场景里读数据，所以场景是环境的底座，管理器建在它上面。

把场景和这些管理器组织在一起的，是 Isaac Lab 官方的环境类 `ManagerBasedRLEnv`，实现在子模块的 `IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`。它继承同目录 `manager_based_env.py` 里的 `ManagerBasedEnv`：场景、事件、动作、观测由父类负责，命令、奖励、终止、课程和回合计数由它自己补上。本章讲的都是这两个文件里的代码。本例没有写自己的环境类，直接用它，任务的内容全在传进来的配置对象里。

每个管理器的执行时机由框架固定，只要弄清“哪个管理器在哪个时机执行”，就能推出整个环境的行为。本章接下来讲的正是这个时机。

### 1.1 从任务 ID 到环境对象

第 3 章运行过 `isaaclab zero_agent`：它按任务 ID 构造环境，每一步送入全 0 动作。它不涉及学习库，是看清环境怎样被创建的最短路径。`zero_agent` 是 Isaac Lab 自带的命令，实现在子模块的 `IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/simple_agents.py`。去掉录制视频和异常处理，它做的事是这几行：

```python
env_cfg, _ = resolve_task_config(args_cli.task, "")    # ① 按任务 ID 得到环境配置对象
apply_env_overrides(args_cli, env_cfg)                # ② 用 --num_envs 等选项改写配置
with launch_simulation(env_cfg, args_cli):            # ③ 启动仿真程序
    env = gym.make(args_cli.task, cfg=env_cfg)        # ④ 按注册信息构造环境对象
    env.reset()                                       # ⑤ 所有环境开始第一个回合
    while ...:
        env.step(action_policy())                     # ⑥ 每次推进一个环境步
```

①按任务 ID 找到第 4 章注册时写下的环境配置类 `G1VelocityEnvCfg`，创建一个配置对象，第 7 章的 `__post_init__` 随之执行。②把 `--num_envs`、`--device` 等命令行选项写进这个对象，做法见第 7 章 3.4 节。③按配置启动仿真程序，`--viz` 在这里决定查看器。④`gym.make` 按注册时写下的 `entry_point="isaaclab.envs:ManagerBasedRLEnv"` 构造环境，把配置对象传进去，相当于调用 `ManagerBasedRLEnv(cfg=env_cfg)`。

①②处理的只是配置对象，③准备好仿真程序；从④开始，后面的事都在 `ManagerBasedRLEnv` 内部发生，⑤⑥就是第 2—4 节的内容。训练和策略演示的入口也要经过这四步，但和 `zero_agent` 相比多了两件事：一是还要按同一个任务 ID 解析出第 4 章第 6 节的算法配置 `G1PPORunnerCfg`，它声明学习库怎样训练：采样步数、网络结构、PPO 参数等；二是环境建好后交给学习库去跑，而不是像 `zero_agent` 这样自己循环送入全 0 动作。

## 2. 构造：场景和管理器按什么顺序创建

这里的构造，指 1.1 节第④步 `gym.make` 调用 `ManagerBasedRLEnv(cfg=env_cfg)` 创建环境对象的过程，也就是这个类的 `__init__` 方法。整个运行只构造一次，之后的每个环境步、每次重置都不再经过这里。

构造时，`ManagerBasedRLEnv` 把配置的各个字段分别交给对应的执行者：场景交给第 6 章用过的 `InteractiveScene`，其余七个字段各交给一个管理器。构造分三段，以 `sim.reset()` 为界：

![环境对象的构造顺序：管理器要等物理开始运行后才能创建](images/8-01-构造顺序.svg)

**物理开始运行之前**，先按 `sim` 字段创建仿真上下文 `SimulationContext`，再按 `scene` 字段创建场景：地图、机器人、传感器，按环境复制。事件管理器也在这时创建，用来执行 `prestartup` 时机的事件，即物理开始运行前对场景的修改；本例没有这类事件。

**`sim.reset()`**：物理开始运行。和第 6 章 1.3 节一样，机器人、传感器对象这时才连上物理引擎，能读到状态数据。

**物理开始运行之后**，依次创建命令、动作、观测、终止、奖励、课程管理器（还有一个录制管理器，本例为空）。为什么要等到这时？管理器创建时就要解析自己的各项：动作管理器要按关节名找出 29 个关节在仿真数据中的列号，观测管理器要调用每一项算出维度，这些都要读运行中的机器人数据，而这些数据在 `sim.reset()` 之后才存在。

管理器建好后，按观测和动作的维度生成观测空间和动作空间。“空间”是强化学习环境接口 Gymnasium 的说法，指 `gym.spaces` 对象：它只描述数据的形状和取值范围，不存放数据。第 4 章看到的观测形状 `(4, 480)`、`(4, 495)` 和动作形状 `(4, 29)`，就是从这两个空间里读出来的。每一步真正的观测数据，存在第 3 节 `step()` 里的 `obs_buf` 这类缓冲区里。

最后执行 `startup` 时机的事件，本例在这里随机设置机器人各刚体的摩擦系数和躯干质量，整个运行只执行这一次；它放在最后，是因为它可能用到所有管理器都已就绪的环境。

构造时，各管理器依次打印自己的内容。事件管理器虽然在物理开始运行前就创建了，它的信息却和后面几个管理器一起打印，所以排在命令管理器之后：

```text
[INFO] Command Manager:  <CommandManager> contains 1 active terms.
[INFO] Event Manager:  <EventManager> contains 3 active terms.
[INFO] Recorder Manager:  <RecorderManager> contains 0 active terms.
[INFO] Action Manager:  <ActionManager> contains 1 active terms.
[INFO] Observation Manager: <ObservationManager> contains 2 groups.
[INFO] Termination Manager:  <TerminationManager> contains 3 active terms.
[INFO] Reward Manager:  <RewardManager> contains 19 active terms.
[INFO] Curriculum Manager:  <CurriculumManager> contains 2 active terms.
[INFO]: Completed setting up the environment...
```

每行后面还有一张表，列出该管理器的各项。事件管理器那行的 3 指的是 `startup`、`reset`、`interval` 三种时机，不是事件的个数。

构造结束时，所有环境还没有开始回合。调用者要先调用一次 `env.reset()`，让所有环境开始第一个回合。之后就只调用 `step()`：哪个环境的回合结束了，`step()` 自己会重置它，不需要调用者再管。

## 3. 一个环境步：`step()` 里发生了什么

`step(action)` 接收所有环境的动作，形状 `(num_envs, 29)`，推进一个环境步，返回观测、奖励、失败终止标记、超时截断标记和附加信息。去掉录制和显示相关的代码，它的主体是：

```python
def step(self, action):
    self.action_manager.process_action(action)                # 1 处理动作
    for _ in range(self.cfg.decimation):                      # 2 推进 decimation 个物理步
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step()
        self.scene.update(dt=self.physics_dt)
    self.episode_length_buf += 1                              # 3 计数
    self.common_step_counter += 1
    self.reset_buf = self.termination_manager.compute()       # 4 判断终止
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)   # 5 计算奖励
    reset_env_ids = self.reset_buf.nonzero()...               # 6 重置回合结束的环境
    if len(reset_env_ids) > 0:
        self._reset_idx(reset_env_ids)
    self.command_manager.compute(dt=self.step_dt)             # 7 更新命令
    self.event_manager.apply(mode="interval", dt=self.step_dt)  # 8 定时事件
    self.obs_buf = self.observation_manager.compute(update_history=True)  # 9 计算观测
    return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
```

第 2 阶段（推进物理）的循环就是第 6 章 2.3 节 `inspect_robot.py` 手写的那四步：设目标、写入物理引擎、推进一个物理步、读回新状态。区别只是“设目标”交给了动作管理器的 `apply_action()`，循环次数是第 7 章的 `decimation`。

下面跟着一个环境走完这一步。设 4 号环境的 G1 在这一步里摔倒了：

1. **处理动作**（动作管理器）。把网络输出的 29 个动作换算成关节目标角，用的是第 1 章的公式：目标角 = 默认角 + 0.25 × 动作。每个环境步只换算一次。
2. **推进物理**（动作管理器、场景、仿真）。4 个物理步，每步 0.005 s，用同一组目标角。每个物理步都把目标写进物理引擎、推进一步、读回新状态并更新传感器。4 号环境的机器人就在这 0.02 s 里倒在了地上。
3. **计数**（环境）。每个环境的回合步数加 1，全局步数也加 1。回合步数到 1000，也就是 20 s，就算超时。
4. **判断终止**（终止管理器）。调用每个终止项，得出每个环境这一步是否结束。4 号环境的机身高度过低，标为失败终止；如果是回合步数到了上限，则标为超时截断。第 1 章讲过这两类结束为什么要分开。
5. **计算奖励**（奖励管理器）。每一项的值乘权重，求和后再乘环境步长 0.02 s；同时把每一项累加进本回合的总和。4 号环境这一步的奖励，按它倒下时的状态计算。
6. **重置**（环境）。只重置第 4 阶段（判断终止）标为结束的环境，4 号环境回到新回合的初始状态，其余环境继续自己的回合。重置的细节见第 4 节。
7. **更新命令**（命令管理器）。每个环境的命令倒计时减 0.02 s，到 0 的环境重新采样目标速度。多久换一次由命令配置的 `resampling_time_range` 决定，它规定一个目标速度保持多少秒，本例是 `(10.0, 10.0)`，即固定 10 s。
8. **定时事件**（事件管理器）。每个环境的事件倒计时减 0.02 s，到 0 的环境执行事件并重新计时。本例每 5 s 推一下机器人。
9. **计算观测**（观测管理器）。为所有环境算出新的观测。4 号环境的这份观测，已经是新回合的第一份观测。

![一个环境步内各阶段的顺序：4 个物理步之后依次是终止、奖励、重置、命令、定时事件和观测](images/8-02-一个环境步.svg)

这个顺序有三个直接后果，后面讲任务配置时都会用到：

- **返回的观测是给下一次动作用的。** 观测在最后一个阶段计算，反映的是推进 0.02 s、处理完重置和命令之后的状态。学习库拿它算出下一次的动作，再传进下一次 `step()`。
- **奖励和终止按同一份状态计算，而且在重置之前。** 就像 4 号环境：终止标记和这一步的奖励都按倒下时的状态算，重置在这之后才发生。
- **本步的奖励用的是旧命令。** 命令在第 7 阶段（更新命令）才更新，第 5 阶段（计算奖励）算速度跟踪奖励时用的还是更新前的目标速度；新命令出现在本步返回的观测里，从下一步起参与奖励。

## 4. 回合重置：`_reset_idx` 做了什么

第 6 阶段（重置）对回合结束的环境调用 `_reset_idx(env_ids)`，`env_ids` 是这些环境的编号。其余环境不受影响，继续自己的回合。重置按下面的顺序进行：

| 顺序 | 调用 | 本例的效果 |
| --- | --- | --- |
| 1 | 课程管理器 `compute(env_ids)` | 用这些环境刚结束的回合表现评分，决定是否调整难度。此时机器人还在回合结束时的位置 |
| 2 | 场景 `reset(env_ids)` | 清空机器人和传感器的内部缓冲，例如接触传感器的历史；不设置机器人的位姿 |
| 3 | `reset` 事件 | 依次设置躯干外力、机身的初始位姿和速度、关节的初始状态，新回合的初态在这一步才真正确定 |
| 4 | 各管理器 `reset(env_ids)` | 各自清理这些环境的记录。例如奖励管理器把各项本回合的总和写进日志后清零，命令管理器立即重新采样目标速度 |
| 5 | 回合步数清零 | |

课程排在第一位，是因为它要用回合结束时的状态评分；如果放在第 3 步之后，机器人已经回到初始位置，就无从判断它这一回合走了多远。

构造后的第一次 `env.reset()` 也走这个流程，只是对象是全部环境。所以第一个回合的初态同样由 `reset` 事件设置，第一组目标速度也由命令管理器的重置采样得到。

## 5. 总图：每个配置字段何时生效

把第 2—4 节合起来，八个配置字段由谁执行、在什么时候执行：

| 配置字段 | 执行者 | 什么时候执行 | 本例的项 |
| --- | --- | --- | --- |
| `scene` | `InteractiveScene` | 环境构造时创建；每个物理步写入、读回；重置时清空缓冲 | 地图、G1、高度扫描、接触传感器、灯光 |
| `commands` | 命令管理器 | 每个环境步的第 7 阶段（更新命令）按计时重采样；重置时立即重采样 | `base_velocity` |
| `actions` | 动作管理器 | 每个环境步的第 1 阶段（处理动作）换算一次；每个物理步写入一次 | `joint_position`，29 维 |
| `observations` | 观测管理器 | 每个环境步的第 9 阶段（计算观测）；`env.reset()` 结束时 | `policy`、`critic` 两组 |
| `rewards` | 奖励管理器 | 每个环境步的第 5 阶段（计算奖励） | 19 项 |
| `terminations` | 终止管理器 | 每个环境步的第 4 阶段（判断终止） | `timeout`、`low_height`、`tilt` |
| `events` | 事件管理器 | `startup`：环境构造的最后一步，只执行一次；`reset`：每次重置；`interval`：每个环境步的第 8 阶段（定时事件）按计时 | 启动时 2 项（摩擦、躯干质量）；重置时 3 项（外力、机身状态、关节状态）；定时 1 项（推扰） |
| `curriculum` | 课程管理器 | 每次重置的第一步，只对被重置的环境 | `terrain`、`velocity` |

有了这张表，修改任务配置时就能判断改动何时起作用。例如把一个事件的 `mode` 从 `startup` 改成 `reset`，它就从“整个运行只执行一次”变成“每个回合开始都执行”；又如调大第 7 阶段（更新命令）讲的 `resampling_time_range`，改变的是多久换一次目标，而不是环境步本身的节奏。

## 官方参考

- [Isaac Lab v3.0.0 环境：ManagerBasedEnv 与 ManagerBasedRLEnv](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.envs.html)
- [Isaac Lab v3.0.0 管理器](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.managers.html)
- [Isaac Lab v3.0.0 教程：创建 Manager-based 强化学习环境](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/tutorials/03_envs/create_manager_rl_env.html)
