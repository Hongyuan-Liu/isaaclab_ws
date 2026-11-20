# Manager-based 环境怎样运转

![第 7 章封面：Manager-based 环境怎样运转](images/7-00-封面.svg)

第 7 章看过，环境配置把 G1 任务组织成八个配置字段。这些配置都只是声明：写下“每回合开始时随机设置初态”，并不会自己执行。那么，谁读取这些声明、按什么顺序创建对象、每个环境步里先做什么后做什么？本章回答这个问题：从任务 ID 到每个环境步，框架按什么顺序执行什么。

讲解对象是 Isaac Lab 提供的环境类 `ManagerBasedRLEnv` 和它的父类 `ManagerBasedEnv`，结合本例的配置。第 1 节从第 3 章用过的 `zero_agent` 出发，看任务 ID 怎样变成一个环境对象，命令行参数在哪一步改动配置；第 2 节看环境对象构造时，场景和各个管理器按什么顺序创建；第 3 节拆开一个环境步；第 4 节看回合结束的环境怎样重置；第 5 节把八个配置字段与执行时机汇成一张总图，后面讲命令、动作、观测、奖励、终止、事件和课程时，都可以回到这张表定位。本章讲的顺序都按本地 Isaac Lab v3.0.0 的源码核对过。

## 1. 从任务 ID 到环境对象

第 3 章运行过 `isaaclab zero_agent`：它按任务 ID 构造环境，每一步送入全 0 动作。它是看清环境怎样被创建的最短路径，因为它不涉及学习库。`zero_agent` 是 Isaac Lab 自带的命令，实现在子模块的 `IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/simple_agents.py`。去掉录制视频和异常处理，它做的事是这几行：

```python
env_cfg, _ = resolve_task_config(args_cli.task, "")    # ① 按任务 ID 得到环境配置对象
apply_env_overrides(args_cli, env_cfg)                # ② 用 --num_envs 等选项改写配置
with launch_simulation(env_cfg, args_cli):            # ③ 启动仿真程序
    env = gym.make(args_cli.task, cfg=env_cfg)        # ④ 按注册信息构造环境对象
    env.reset()                                       # ⑤ 所有环境开始第一个回合
    while ...:
        env.step(action_policy())                     # ⑥ 每次推进一个环境步
```

| 步骤 | 执行者 | 做什么 |
| --- | --- | --- |
| ① | `isaaclab_tasks` 的 `resolve_task_config` | 查注册表、导入并实例化环境配置类，应用 `env.<字段>=值` 形式的覆盖 |
| ② | `isaaclab_rl` 的 `apply_env_overrides` | 把 `--num_envs`、`--device` 等具名选项写进配置 |
| ③ | `launch_simulation` | 按配置启动仿真程序；`--viz` 在这里决定查看器 |
| ④ | Gymnasium 的 `gym.make` | 按注册的 `entry_point` 构造环境类，把配置对象传进去 |
| ⑤⑥ | 环境对象自己 | 第 2—4 节的内容 |

训练、策略演示的入口也要经过这四步，差别在于多解析一份算法配置，具名选项在启动仿真之后才写进配置，最后把环境交给学习库。

### 1.1 解析配置：注册表里的字符串变成配置对象

第 4 章讲过，注册代码把配置类的位置写成字符串：`env_cfg_entry_point="g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg"`。①按任务 ID 取出这条注册记录，按冒号拆成模块和类名，导入模块、取出类，再调用 `G1VelocityEnvCfg()` 创建一个配置对象。运行日志里的第一行信息就是这一步：

```text
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg
```

创建配置对象时，`__post_init__` 随之执行，所以 `decimation=4`、`sim.dt=0.005`、`render_interval=4` 这些值在此刻就写进了对象。此时还没有仿真，也没有任何机器人，得到的只是一个嵌套的配置对象。

### 1.2 命令行覆盖：改的是配置对象的字段

配置对象创建出来之后、交给环境之前，命令行还有两种方式改它：

| 写法 | 例子 | 由谁写进配置 | 改哪个字段 |
| --- | --- | --- | --- |
| 具名选项 | `--num_envs 4`、`--device cuda:0` | ② `apply_env_overrides` | 固定的几个：`scene.num_envs`、`sim.device` 等 |
| 字段路径 | `env.decimation=2`、`env.episode_length_s=10.0` | ① 中的 Hydra 覆盖 | 任意字段，`env.` 后面写字段在配置对象里的路径 |

第二种写法不带 `--`，直接追加在命令末尾。Hydra 是 Isaac Lab 用来处理这类覆盖的配置库，`env.` 开头的改环境配置，`agent.` 开头的改算法配置。

两种覆盖都发生在配置对象创建之后，也就是 `__post_init__` 执行之后。要注意的是：覆盖只改你指定的那个字段，`__post_init__` 里由它推导出的其他字段不会跟着重新计算。本例的 `render_interval` 就是在 `__post_init__` 里按 `decimation` 设的。用一次短运行看看：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 isaaclab zero_agent --task G1Locomotion-Velocity-Flat-G1 \
  --num_envs 4 --max_steps 5 --viz none env.decimation=2
```

环境构造时打印的时间步长：

```text
	Physics step-size     : 0.005
	Rendering step-size   : 0.02
	Environment step-size : 0.01
```

环境步变成了 0.005 × 2 = 0.01 s，说明覆盖生效了；渲染间隔仍是 0.02 s，因为 `render_interval` 在覆盖之前已经按 `decimation=4` 设成了 4，覆盖不会回头改它。要让两者一起变，就得同时写上 `env.sim.render_interval=2`。

### 1.3 构造环境对象：`gym.make`

④调用 `gym.make(任务ID, cfg=env_cfg)`。Gymnasium 按注册记录的 `entry_point="isaaclab.envs:ManagerBasedRLEnv"` 导入环境类，把注册时登记的 `kwargs` 和这里传入的 `cfg` 合在一起作为参数，调用 `ManagerBasedRLEnv(cfg=env_cfg, ...)`。登记的两个配置入口字符串也会一起传进去，环境类不用它们，直接忽略。

从这一刻起，后面的事都在 `ManagerBasedRLEnv` 内部发生。Manager-based 任务的入口都是这个类，任务之间的差别全在传进来的配置对象里。

## 2. 构造：场景和管理器按什么顺序创建

`ManagerBasedRLEnv` 是 Isaac Lab 官方的环境类，实现在子模块的 `IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`；它继承同目录 `manager_based_env.py` 里的 `ManagerBasedEnv`，场景、事件、动作、观测由父类负责，命令、奖励、终止、课程和回合计数由它自己补上。本节和第 3、4 节讲的都是这两个文件里的代码。本例没有写自己的环境类，直接用它，配置对象是 `env_cfg.py` 里的 `G1VelocityEnvCfg`。

### 2.1 管理器：把一个环境拆成几类职责

一个强化学习环境每一步都要做很多事：换算动作、推进物理、判断回合是否结束、算奖励、重置、换目标、算观测。Isaac Lab 提供两种写法。**Direct** 写法（`DirectRLEnv`）由用户写一个环境类，在它的方法里亲手写出每一步的全部逻辑。**Manager-based** 写法（`ManagerBasedRLEnv`，本例用的就是它）则把这些事按职责分成几类，每一类交给一个管理器（Manager）。

管理器是 Isaac Lab 的运行对象。每个管理器读取环境配置里对应的一个字段，例如奖励管理器读 `rewards`；字段里的每一项叫一个项（term），写明调用哪个函数、传什么参数、权重多少；管理器在规定的时机调用这些函数，汇总结果，并保存需要的数据，例如每一项的回合累计。用户要做的，是写配置、选函数，而不是写调度逻辑：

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

这样分的好处是：同一类函数可以在不同任务里复用；改任务往往只要改配置里的一项，不动环境类；每个管理器的执行时机由框架固定，读者只要弄清“哪个管理器在哪个时机执行”，就能推出整个环境的行为。本章接下来讲的正是这个时机。

### 2.2 构造顺序

`ManagerBasedRLEnv` 把配置的各个字段分别交给对应的执行者：场景交给第 6 章用过的 `InteractiveScene`，命令、动作、观测、奖励、终止、事件、课程分别交给一个管理器。构造的顺序如下：

| 顺序 | 创建什么 | 读取的配置 | 说明 |
| --- | --- | --- | --- |
| 1 | 回合计数 `episode_length_buf`、重置标记 `reset_buf` | `scene.num_envs` | 形状都是 `(num_envs,)`，每个环境一份 |
| 2 | 仿真上下文 `SimulationContext` | `sim` | 物理步长、设备、物理后端参数 |
| 3 | 场景 `InteractiveScene` | `scene` | 地图、机器人、传感器，按环境复制 |
| 4 | 事件管理器，执行 `prestartup` 事件 | `events` | `prestartup` 在物理开始运行前修改场景，本例没有这类事件 |
| 5 | `sim.reset()` | — | 物理开始运行；和第 6 章 1.3 节一样，机器人、传感器对象这时才连上物理引擎，能读到状态数据 |
| 6 | 命令管理器 | `commands` | |
| 7 | 录制、动作、观测管理器 | `recorders`、`actions`、`observations` | 录制管理器本例为空 |
| 8 | 终止、奖励、课程管理器 | `terminations`、`rewards`、`curriculum` | |
| 9 | 观测空间、动作空间 | — | 按观测管理器和动作管理器算出的维度生成 |
| 10 | 执行 `startup` 事件 | `events` | 本例的 `material`、`torso_mass` 在这里执行，整个运行只执行这一次 |

![环境对象的构造顺序：管理器要等物理开始运行后才能创建](images/7-01-构造顺序.svg)

为什么管理器要等到第 5 步之后？管理器创建时就要解析自己的各项：动作管理器要按关节名找出 29 个关节在仿真数据中的列号，观测管理器要调用每一项算出维度，这些都要读运行中的机器人数据，而这些数据在 `sim.reset()` 之后才存在。`startup` 事件放在最后，是因为它可能用到所有管理器都已就绪的环境。

本例构造时，各管理器依次打印自己的内容。事件管理器虽然在第 4 步就创建了，它的信息却和第 7 步的几个管理器一起打印，所以排在命令管理器之后：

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

每行后面还有一张表，列出该管理器的各项。事件管理器那行的“3 active terms”数的是时机的种类，不是事件项的个数：本例的 6 个事件按时机分成三张表：`startup` 有 `material`、`torso_mass`；`reset` 有 `external_wrench`、`root_state`、`joint_state`；`interval` 有 `push`，间隔 `(5.0, 5.0)` 秒。第 4 章看到的观测形状 `(4, 480)`、`(4, 495)` 和动作形状 `(4, 29)`，就是第 9 步按这些管理器算出的空间。

构造结束时，所有环境还没有开始回合。调用者要先调用一次 `env.reset()`，它对所有环境执行一遍第 4 节的重置流程，再算出第一份观测。之后就只调用 `step()`：哪个环境的回合结束了，`step()` 自己会重置它，不需要调用者再管。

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

第 2 阶段的循环就是第 6 章 2.3 节 `inspect_robot.py` 手写的那四步：设目标、写入物理引擎、推进一个物理步、读回新状态。区别只是“设目标”交给了动作管理器的 `apply_action()`，循环次数是第 7 章的 `decimation`。

各阶段由谁执行、处理什么数据：

| 阶段 | 执行者 | 做什么 | 本例 |
| --- | --- | --- | --- |
| 1 处理动作 | 动作管理器 | 保存本步和上一步的原始动作；每个动作项把原始动作换算成目标，每个环境步只算一次 | 第 1 章的公式：目标角 = 默认角 + 0.25 × 动作 |
| 2 物理步 | 动作管理器、场景、仿真 | 每个物理步把目标写进机器人的数据缓冲，再写入物理引擎，推进一个物理步，读回新状态并更新传感器 | 4 个物理步，每步 0.005 s；4 步用同一组目标 |
| 3 计数 | 环境 | 每个环境的回合步数加 1；全局步数加 1 | 回合步数达到 1000 即超时 |
| 4 终止 | 终止管理器 | 调用每个终止项，得到每个环境是否结束；`time_out=True` 的项记为超时截断，其余记为失败终止 | `timeout` 截断；`low_height`、`tilt` 失败 |
| 5 奖励 | 奖励管理器 | 每项的值 × 权重，求和后乘环境步长 0.02 s；同时累加每项在本回合的总和 | 19 项 |
| 6 重置 | 环境 | 只重置第 4 阶段标记为结束的环境，见第 4 节 | |
| 7 命令 | 命令管理器 | 每个环境的剩余时间减 0.02 s，到 0 的环境重新采样目标速度 | 每 10 s 换一次 |
| 8 定时事件 | 事件管理器 | 每个环境的事件倒计时减 0.02 s，到 0 的环境执行事件并重新计时 | `push` 每 5 s 一次 |
| 9 观测 | 观测管理器 | 按组计算观测，并把这一帧加入历史 | `policy` 480 维、`critic` 495 维 |

![一个环境步内各阶段的顺序：4 个物理步之后依次是终止、奖励、重置、命令、定时事件和观测](images/7-02-一个环境步.svg)

这个顺序有三个直接后果，后面讲任务配置时都会用到：

- **返回的观测是给下一次动作用的。** 观测在最后一个阶段计算，反映的是推进 0.02 s、处理完重置和命令之后的状态。学习库拿它算出下一次的动作，再传进下一次 `step()`。
- **奖励和终止按同一份状态计算，而且在重置之前。** 一个环境在这一步倒下，它的终止标记和这一步的奖励都按倒下时的状态算；随后它被重置，所以同一次返回的观测已经是新回合的第一份观测。
- **本步的奖励用的是旧命令。** 命令在第 7 阶段才更新，第 5 阶段算速度跟踪奖励时用的还是更新前的目标速度；新命令出现在本步返回的观测里，从下一步起参与奖励。

## 4. 回合重置：`_reset_idx` 做了什么

第 6 阶段对回合结束的环境调用 `_reset_idx(env_ids)`，`env_ids` 是这些环境的编号。其余环境不受影响，继续自己的回合。重置按下面的顺序进行：

| 顺序 | 调用 | 本例的效果 |
| --- | --- | --- |
| 1 | 课程管理器 `compute(env_ids)` | 用这些环境刚结束的回合表现评分，决定是否调整难度。此时机器人还在回合结束时的位置 |
| 2 | 场景 `reset(env_ids)` | 清空机器人和传感器的内部缓冲，例如接触传感器的历史；不设置机器人的位姿 |
| 3 | `reset` 事件 | 依次执行 `external_wrench`、`root_state`、`joint_state`，真正设置新回合的初始位姿、速度和关节状态 |
| 4 | 各管理器 `reset(env_ids)` | 观测：清空历史；动作：原始动作清零；奖励：把各项本回合的总和写进日志后清零；命令：立即重新采样目标速度；事件：`push` 的倒计时重新从 5 s 开始；课程、终止、录制管理器也各自清理这些环境的内部记录 |
| 5 | 回合步数清零 | |

课程排在第一位，是因为它要用回合结束时的状态评分；如果放在第 3 步之后，机器人已经回到初始位置，就无从判断它这一回合走了多远。

构造后的第一次 `env.reset()` 也走这个流程，只是对象是全部环境。所以第一个回合的初态同样由 `reset` 事件设置，第一组目标速度也由命令管理器的重置采样得到。

## 5. 总图：每个配置字段何时生效

把第 2—4 节合起来，八个配置字段由谁执行、在什么时候执行：

| 配置字段 | 执行者 | 什么时候执行 | 本例的项 |
| --- | --- | --- | --- |
| `scene` | `InteractiveScene` | 构造时创建；每个物理步写入、读回；重置时清空缓冲 | 地图、G1、高度扫描、接触传感器、灯光 |
| `commands` | 命令管理器 | 每个环境步的第 7 阶段按计时重采样；重置时立即重采样 | `base_velocity` |
| `actions` | 动作管理器 | 每个环境步的第 1 阶段换算一次；每个物理步写入一次 | `joint_position`，29 维 |
| `observations` | 观测管理器 | 每个环境步的第 9 阶段；`env.reset()` 结束时 | `policy`、`critic` 两组 |
| `rewards` | 奖励管理器 | 每个环境步的第 5 阶段 | 19 项 |
| `terminations` | 终止管理器 | 每个环境步的第 4 阶段 | `timeout`、`low_height`、`tilt` |
| `events` | 事件管理器 | `startup`：构造末尾一次；`reset`：每次重置；`interval`：每个环境步的第 8 阶段按计时 | `material`、`torso_mass`；`external_wrench`、`root_state`、`joint_state`；`push` |
| `curriculum` | 课程管理器 | 每次重置的第一步，只对被重置的环境 | `terrain`、`velocity` |

有了这张表，修改任务配置时就能判断改动何时起作用。例如把一个事件的 `mode` 从 `startup` 改成 `reset`，它就从“整个运行只执行一次”变成“每个回合开始都执行”；调大命令的 `resampling_time_range`，影响的是第 7 阶段多久换一次目标，而不是环境步本身的节奏。

## 官方参考

- [Isaac Lab v3.0.0 环境：ManagerBasedEnv 与 ManagerBasedRLEnv](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.envs.html)
- [Isaac Lab v3.0.0 管理器](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.managers.html)
- [Isaac Lab v3.0.0 教程：创建 Manager-based 强化学习环境](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/tutorials/03_envs/create_manager_rl_env.html)
- [Isaac Lab v3.0.0 用 Hydra 覆盖配置](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/features/hydra.html)
