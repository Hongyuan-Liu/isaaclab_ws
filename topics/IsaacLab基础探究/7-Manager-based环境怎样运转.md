# Manager-based 环境怎样运转：从任务 ID 到每个环境步的执行顺序

前六章把配置写齐了：第 4 章组合出 `G1VelocityEnvCfg` 的八个字段，第 5 章接入 G1 资产，第 6 章搭好场景并定下仿真节奏。但配置只是清单——声明“要什么”，不等于“谁来做、按什么顺序做”。第 3 章零动作运行时打印的那串信息，其实已经把答案露了一角：

```text
[INFO]: Parsing configuration from: g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg
[INFO]: Base environment:  ...
[INFO]: Scene manager:  ...
[INFO] Command Manager:  ...
```

当时只读不追问。本章沿本地 Isaac Lab v3.0.0 的框架源码，把这条链逐行核对一遍：一条运行命令按下之后，任务 ID 怎样变成环境对象；构造阶段场景和各管理器按什么顺序创建；每个环境步内部，动作、物理、终止、奖励、重置、命令、事件、观测谁先谁后；回合重置时课程为什么排在最前面。第 1 章说过 Manager-based 工作流“由框架中的管理器按阶段执行”，本章讲的就是这些阶段的确切位置和顺序。

本章不运行：所有顺序都核对自源码，讲解用摘录和推导完成，没有需要启动仿真才能看到的结论。读完你应当能不看正文，按顺序说出“从 `--task G1Locomotion-Velocity-Flat-G1` 到策略拿到一个新观测”之间发生的每一件事。

导读：第 1 节先给全貌——三个阶段（构造、首次重置、环境步循环）画成一张总图，并立住三个最容易想错的顺序事实。第 2 节讲构造之前的事：注册表里的字符串怎样被解析成配置对象、命令行参数在哪里覆盖、环境由谁构造。第 3 节进构造内部：仿真、场景、管理器的创建顺序，以及 startup 和 prestartup 两个一次性时机。第 4 节拆 `step()`：每个环境步的执行顺序，包括 decimation 物理循环和“观测在重置之后”。第 5 节讲回合重置 `_reset_idx`：课程最前、reset 事件居中、各管理器清零收尾。第 6 节把四种事件时机对照成表，第 7 节是全章时序查阅表。练习和完成标准在最后。

两点说明。本章摘录的框架代码来自官方 v3.0.0 源码的 `isaaclab.envs` 等模块，为聚焦顺序，用 `...` 略去与执行顺序无关的行，但保留的语句严格按源码中的先后排列；涉及本工程的路径省略前缀 `projects/g1_locomotion/`，从工程根目录写起。

## 1. 全貌：三个阶段一张图

整条链分三个阶段。**构造**只发生一次：从任务 ID 解析出配置对象，创建仿真、场景和全部管理器，执行一次 startup 随机化。**首次重置**也只发生一次：环境创建后、开始交互前，把所有环境重置到初始状态，算出第一批观测。之后是反复的**环境步循环**：每个环境步接收一份动作，推进 4 个物理步，判断终止、计算奖励，有环境结束就地重置，最后算观测返回。

```mermaid
flowchart TD
    CLI["命令行 --task G1Locomotion-Velocity-Flat-G1"] --> REG["查 Gym 注册表<br/>读到字符串入口"]
    REG --> PARSE["导入配置模块，实例化 G1VelocityEnvCfg()<br/>__post_init__ 已设 dt=0.005、decimation=4"]
    PARSE --> OVR["命令行参数写回配置<br/>--num_envs 4 覆盖 scene.num_envs"]
    OVR --> LAUNCH["启动仿真运行时"]
    LAUNCH --> MAKE["gym.make 构造 ManagerBasedRLEnv(cfg)"]
    MAKE --> B1
    subgraph BUILD["构造（只发生一次）"]
        B1["创建仿真上下文<br/>打印 Base environment 信息"] --> B2["创建场景<br/>地形、4 台 G1、传感器、灯光"]
        B2 --> B3["创建事件管理器<br/>prestartup 事件（本工程未配置）"]
        B3 --> B4["启动物理，预填场景数据"]
        B4 --> B5["创建其余管理器<br/>命令 → 记录 → 动作 → 观测 → 终止 → 奖励 → 课程"]
        B5 --> B6["生成 Gym 观测/动作空间<br/>startup 事件（只执行一次）"]
    end
    B6 --> R0["首次 reset()：全部环境重置<br/>reset 事件设初态，计算首批观测"]
    R0 --> L1
    subgraph LOOP["环境步循环 step(action)，每步 0.02 s 仿真时间"]
        L1["动作管理器处理动作<br/>得到关节位置目标（暂存）"] --> L2["物理循环 4 次<br/>写目标 → 推进物理 → 更新场景数据"]
        L2 --> L3["终止判断 → 奖励计算"]
        L3 --> L4{"有环境终止或超时？"}
        L4 -- 有 --> L5["_reset_idx：课程更新 → 场景重置<br/>→ reset 事件 → 各管理器清零"]
        L4 -- 无 --> L6
        L5 --> L6["命令更新：到期的环境重新采样目标"]
        L6 --> L7["interval 事件<br/>推扰（事件管理器自行计时）"]
        L7 --> L8["计算观测（在重置之后）"]
    end
    L8 --> RET["返回 obs、reward、terminated、time_outs、extras<br/>→ 下一个环境步"]
```

图里三处顺序最容易被想错，先立住，后面各节逐一核对源码：

- **课程不在环境步主流程里跑**。课程管理器在回合重置时被调用，而且是 `_reset_idx` 的第一步——用刚结束回合的成绩更新难度，随后本次重置按新难度落位。一个环境步里没有任何环境结束时，课程不会被调用。
- **观测在重置之后计算**。刚重置的环境返回的是新回合第一步的观测，不是终态观测；策略下一步拿到的就是它。
- **startup 只执行一次**。机器人材质和躯干质量的随机化发生在构造末尾，整个训练过程不重复；回合重置改变的是初态等 reset 类事件管的东西，不会重新随机化质量。

第 1 章的五类数据也能在这张图上找到各自的生产位置：命令来自命令管理器（构造时创建、每步更新）；动作由策略产生、动作管理器处理；奖励和终止信息在物理推进之后计算；观测最后产生、随返回值交给策略。下面按阶段展开。

## 2. 构造之前：任务 ID 怎样变成配置和环境对象

第 4 章讲过注册：`gym.register` 在注册表里登记任务 ID、环境类入口 `entry_point` 和两个字符串配置入口，安装加导入生效后任务可被发现。注册本身不启动任何东西，这里接着讲运行命令按下之后，注册表里的字符串怎样被用起来。

官方入口（训练、策略演示、零动作都走同一套流程）先做三件事。第一，把外部任务包导入，让注册表里有本任务——就是第 2 章安装、第 4 章注册的那条链，此处不重复。第二，按任务 ID 查注册表，解析环境配置入口。框架里做这件事的函数，主干是这几行（摘自官方 `isaaclab_tasks` 包的配置解析模块，省略分支处理）：

```python
spec = gym.spec(task_name.split(":")[-1])        # 按任务 ID 查 Gym 注册表
cfg_entry_point = spec.kwargs.get(entry_point_key)  # 取出字符串入口
# ...
mod_name, attr_name = cfg_entry_point.split(":")   # 按“模块:类名”拆开字符串
mod = importlib.import_module(mod_name)            # 导入模块
cfg_cls = getattr(mod, attr_name)                  # 取出配置类
cfg = cfg_cls()                                     # 实例化；__post_init__ 随之执行
```

对照本任务：字符串入口是 `g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg`，拆开后导入 `env_cfg` 模块、取出 `G1VelocityEnvCfg` 类、调用得到配置对象。`__post_init__` 在实例化时执行，第 6 章设过的 `sim.dt=0.005`、`decimation=4`、`episode_length_s=20.0` 此刻已经写进对象。零动作运行打印的第一行 `[INFO]: Parsing configuration from: ...` 就来自这里。算法配置走同样路径，入口换成 `rsl_rl_cfg_entry_point`，得到的是 RSL-RL 的运行配置；两边互不引用，各自独立解析。

第三，命令行参数覆盖配置。覆盖分两处。专用参数由入口函数直接写回配置对象：`--num_envs 4` 改 `env_cfg.scene.num_envs`（默认 4096），`--device` 改 `env_cfg.sim.device`，训练命令的 `--max_iterations` 改算法配置的迭代轮数——第 3 章用过的就是这几个专用参数。此外入口还支持按配置路径覆盖字段（写成 `env.字段.子字段=值` 的形式，由 Hydra 配置工具合并进配置树），能改到专用参数没覆盖的字段。无论哪种，覆盖都发生在配置对象上、构造环境之前——改的是清单，不是已建好的环境。

配置就绪后，入口先启动仿真运行时：框架按配置里的物理后端选择启动器，把仿真运行时（本工程是 Isaac Sim 的 PhysX 运行时）拉起来。这一步只准备运行环境，还没有任何机器人或地形。然后才构造环境对象：

```python
env = gym.make(task, cfg=env_cfg)
```

`gym.make` 是 Gymnasium 提供的工厂函数：按任务 ID 查注册表，拿到 `entry_point` 指向的类——本任务是框架的通用环境类 `ManagerBasedRLEnv`——把解析好的配置对象作为 `cfg` 传给它的构造函数。工程自己不写环境类（第 4 章说过这是 Manager-based 的注册特征），所以这一行的效果等价于 `ManagerBasedRLEnv(env_cfg)`。构造函数内部做什么，是下一节的内容。

## 3. 构造阶段：先仿真与场景，后管理器，顺序有讲究

`ManagerBasedRLEnv` 的构造函数很短，因为它把重活交给了基类：

```python
def __init__(self, cfg, render_mode=None, **kwargs):
    # 课程用的全局步数计数器
    self.common_step_counter = 0
    # 先创建回合长度与重置缓冲，再加载管理器：管理器的功能项初始化时要用它们
    self.episode_length_buf = torch.zeros(cfg.scene.num_envs, ...)
    self.reset_buf = torch.zeros(cfg.scene.num_envs, ...)
    # 初始化基类：仿真、场景、各管理器都在这一步创建
    super().__init__(cfg=cfg)
```

值得注意的顺序细节：`episode_length_buf`（每个环境的回合计步数）和 `reset_buf`（每个环境是否需要重置）这两个缓冲在管理器之前创建。源码注释说明了用意：先建缓冲，管理器加载后它们才能在 mdp 函数中被使用。`common_step_counter` 是所有环境共用的总步数计数器，源码注明它服务于课程更新。

`super().__init__` 进入基类后，依次做这些事（骨架摘自基类初始化，语句顺序与源码一致）：

```python
self.sim = SimulationContext(self.cfg.sim)     # 仿真上下文
self.scene = InteractiveScene(self.cfg.scene)  # 场景：地形、机器人、传感器、灯光
self.event_manager = EventManager(self.cfg.events, self)  # 事件管理器
if "prestartup" in self.event_manager.available_modes:
    self.event_manager.apply(mode="prestartup")  # USD 级随机化时机
self.sim.reset()                                # 启动物理，激活物理句柄
self.scene.update(dt=self.physics_dt)           # 预填资产与传感器缓冲
self.sim.physics_manager.set_decimation(self.cfg.decimation)   # 告知物理后端 decimation
self._physics_handles_decimation = self.sim.physics_manager.handles_decimation()  # 第 4 节第 2 步的标志
self.load_managers()                            # 创建其余管理器
```

逐段看。**仿真上下文**（`SimulationContext`）是管理整个仿真进程的对象：一个进程只有一个，负责物理推进、渲染安排和各类设置。零动作运行打印的 `Base environment` 信息块——设备、种子 42、物理步长 0.005、环境步长 0.02——由基类初始化在创建仿真上下文后紧接着打印，数值全部读自配置对象。

**场景**紧随其后：第 6 章的 `FlatSceneCfg` 在这里变成运行对象 `InteractiveScene`，地形、每个环境一台 G1、两个传感器和灯光按配置创建。打印的 `Scene manager` 行、`Number of environments: 4` 行对应这一步。

**事件管理器比其他管理器创建得早**，早到在物理启动之前。源码注释给了原因：有些随机化必须修改 USD 场景本身的属性（注释举的例子是网格缩放），这类操作只能在仿真启动前做，所以事件管理器要先建好。如果配置了 `prestartup` 模式的事件，它们在这里执行——本工程的 `events_cfg.py` 没有配置 prestartup 项，所以这一步跳过。其余管理器都晚于物理启动，因为它们的功能项要读物理数据。

**`sim.reset()` 启动物理**。这不是回合重置，而是把仿真从“已装载”切到“运行”：激活物理句柄，暴露批量读写物理状态的接口。随后场景做一次数据更新，把资产和传感器的缓冲预先填上有效值——源码注释说明，这是让观测管理器初始化时能拿到合法张量；反正随后的首次回合重置会覆盖这些数据。数据预填之后、加载管理器之前，基类把 `decimation` 告知物理后端，并记下它是否接管 decimation 循环——第 4 节第 2 步用到的 `_physics_handles_decimation` 标志就在这里生成，取值在构造时一次性确定，此后每步只是读取这个属性。

**`load_managers()` 创建其余管理器**。强化学习环境的这份方法骨架如下：

```python
def load_managers(self):
    # 顺序有讲究：观测管理器需要知道命令与动作管理器，奖励管理器需要终止管理器
    self.command_manager = CommandManager(self.cfg.commands, self)
    super().load_managers()   # 基类创建：记录 → 动作 → 观测管理器
    self.termination_manager = TerminationManager(self.cfg.terminations, self)
    self.reward_manager = RewardManager(self.cfg.rewards, self)
    self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
    self._configure_gym_env_spaces()
    # 仿真开始时执行一次 startup 事件
    if "startup" in self.event_manager.available_modes:
        self.event_manager.apply(mode="startup")
```

创建顺序是：**命令 → 记录 → 动作 → 观测 → 终止 → 奖励 → 课程**。顺序不是随意的，源码注释写明了两条依赖：观测管理器需要先有命令和动作管理器（观测项里要读命令值，动作空间维度也要等动作管理器就位才能确定），奖励管理器需要先有终止管理器。记录管理器负责按阶段记录数据，本工程没有配置任何记录项，它创建出来但每步的记录调用都是空操作，后文不再展开它的行为。

`_configure_gym_env_spaces` 按观测组和动作项的维度生成 Gym 空间。第 3 章看到的三行——观测空间 `Dict('critic': (4, 495), 'policy': (4, 480))`、动作空间 `(4, 29)`——就是零动作入口读取这些空间后打印的：29 是动作项的维数（29 个关节各一维），第一维 4 是当次 `--num_envs` 的环境数。

最后是 **startup 事件，执行一次**。位置在所有管理器创建完毕之后——源码注释解释：环境可能还有其他管理器要建，随机化应该等全部就绪后再做。本工程 startup 模式有两项：`material`（随机机器人各刚体的摩擦系数等接触参数）和 `torso_mass`（给躯干质量加一个随机变化量）。它们此刻对全部环境执行一次、为各环境随机采样（值可能相同），此后整场训练不再执行：回合重置不会重新随机化质量和摩擦，这是 startup 与 reset 两种时机的本质区别。基类自己也有同样的 startup 调用，但只对非强化学习的基类环境生效；本任务走上面这份子类实现。

构造完成后，环境还不能直接 `step`：各环境的初始状态还没设置。官方入口都会在开始交互前调用一次 `reset()`——零动作入口在打印空间之后直接调用；训练入口由学习库的包装器（把 Gym 环境适配成学习库所需接口的中间层）在构造时调用，源码注释写明：RSL-RL 的运行器不调 reset，由包装器在开始时补上。`reset()` 走的 `_reset_idx` 是第 5 节的主题；它执行 reset 事件设置初态，随后计算第一批观测。

## 4. 一个环境步：step() 的执行顺序

构造和首次重置都只发生一次，训练的绝大部分时间花在环境步循环上。每个环境步 0.02 秒仿真时间（第 6 章：`decimation=4` × `sim.dt=0.005`），`step()` 接收一份形状 `(环境数, 29)` 的动作张量，返回观测、奖励和终止信息。方法骨架如下（保留语句的源码顺序，略去记录、显示、终态观测和界面触发重置的分支）：

```python
def step(self, action):
    self.action_manager.process_action(action.to(self.device))
    ...
    steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
    for _ in range(self.cfg.decimation // steps_per_call):
        self._sim_step_counter += steps_per_call
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        ...
        self.scene.update(dt=self.physics_dt * steps_per_call)

    self.episode_length_buf += 1        # 每环境的回合计步数
    self.common_step_counter += 1       # 所有环境共用的总步数
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    ...
    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
    if len(reset_env_ids) > 0:
        ...
        self._reset_idx(reset_env_ids)
    ...
    self.command_manager.compute(dt=self.step_dt)
    if "interval" in self.event_manager.active_terms:
        self.event_manager.apply(mode="interval", dt=self.step_dt)
    ...
    # 注意：在重置之后计算，让重置的环境拿到正确的观测
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
```

按执行顺序逐步讲清“谁执行、处理什么数据、何时生效”。

**第 1 步：动作处理。** 动作管理器的 `process_action` 把 29 维原始动作按动作配置转换成关节位置目标。此刻只是算出目标并暂存，还没有写进物理——第 1 章的左膝例子在这一步完成：动作 1 转换成目标角 0.3 + 0.25 × 1 = 0.55 rad，但实际角度要等物理推进后才见分晓。

**第 2 步：物理循环，decimation 次。** 循环里的固定四件事：`apply_action` 把暂存的关节目标交给执行器；`write_data_to_sim` 让场景各对象把待写数据提交给物理后端；`sim.step` 推进一个物理步（0.005 秒）；`scene.update` 把物理结果读回资产和传感器的数据缓冲。本工程 `decimation=4`，循环 4 次，同一份动作在 4 个物理步中保持不变——第 6 章算过这笔账，这里是它在源码里的位置。

循环次数由 `steps_per_call` 决定，这个分支值得说清。框架会先问物理后端：“你能否把整个 decimation 循环折叠成一次调用完成？”能折叠的后端把标志 `_physics_handles_decimation` 报告为 True，环境就一次 `sim.step` 推进 4 个物理步。本工程用的 Isaac Sim PhysX 物理管理器不接手这件事——它沿用基类的默认回答 False——所以环境自己循环 4 次，`steps_per_call` 为 1。两种情况下总物理步数相同，区别只在循环由谁执行。

**第 3 步：计数器。** `episode_length_buf` 每个环境加一，记录各自回合内已过的环境步数——超时终止判断的“表”就是它。`common_step_counter` 全局加一，所有环境共用，供课程更新使用。

**第 4 步：终止判断。** 终止管理器的 `compute` 逐项检查终止条件，输出每个环境是否该结束：失败类（本工程为根部高度过低、倾斜过大）写进 `terminated`，超时类写进 `time_outs`，两者合成 `reset_buf`。

**第 5 步：奖励计算。** 奖励管理器的 `compute(dt=self.step_dt)` 把各项奖励加权求和，再乘以环境步长 0.02 秒——奖励是“这一步的得分乘时长”，回合累计由管理器内部另行保存。注意顺序：奖励在重置之前计算，这一步的奖励按倒下时的状态算出、计入刚结束的回合。

**第 6 步：回合重置（如有）。** `reset_buf` 里非零的环境号收集为 `reset_env_ids`，非空则调用 `_reset_idx`。重置发生在同一次 `step` 调用内部，调用方不需要、也不应该再对结束的环境单独调 reset——框架文档明确建议：环境创建后只手动 reset 一次，之后交给 `step` 处理。`_reset_idx` 内部顺序是第 5 节的主题。

**第 7 步：命令更新。** 命令管理器的 `compute(dt)` 给每个环境的命令剩余时间减去 0.02 秒，到期的环境重新采样目标速度并重置计时。它在重置之后调用；刚重置的环境的命令已在 `_reset_idx` 里随命令管理器的重置重新采样过，不会在这里被立即再次采样。命令的具体采样范围和节奏由命令配置决定，本节只关心调用时机。

**第 8 步：interval 事件。** 事件管理器执行 `interval` 模式的事件。与其他模式不同，这个模式的计时由事件管理器自己负责：`apply` 收到本步的 `dt`，给每个事件项的倒计时递减，到期的项才执行函数，并重新在配置的间隔范围内抽下一次时长。本工程 interval 模式只有 `push` 一项：每个环境每 5 秒仿真时间被加一次随机速度增量。它的位置在命令更新之后、观测之前。

**第 9 步：观测计算。** 观测管理器的 `compute(update_history=True)` 生成两组观测（policy 480 维、critic 495 维），并把本步观测写入历史缓冲（本工程观测含多帧历史）。源码在这行上方留着一句注释：在重置之后计算，为了让重置的环境拿到正确的观测。刚重置的环境返回的是新初态下的观测，策略下一个环境步就依据它决策——这就是总图里“观测在重置之后”的落点。

**第 10 步：返回。** 五元组 `(obs, reward, terminated, time_outs, extras)` 交给外层。对照第 1 章的五类数据：命令随观测进入策略输入（观测项里含当前命令），终止信息由 `terminated` 和 `time_outs` 两个布尔张量分摊。环境只负责分开报告失败与超时；超时截断的回合是否计为失败、怎样参与学习，是学习算法侧的处理约定，不属于环境机制。`extras` 里的 `"log"` 字典携带回合统计，来源见下一节。

## 5. 回合重置：_reset_idx 的顺序，课程在最前

回合是环境两次重置之间的一段仿真（第 6 章定义过）。重置只作用于结束的环境，入口有两个：`step()` 第 6 步对当步终止的环境调用；`reset()` 对指定环境（默认全部）调用，训练开始前的那一次全量重置走这里。两条入口最终都进 `_reset_idx`，骨架如下：

```python
def _reset_idx(self, env_ids):
    # 为待重置的环境更新课程
    self.curriculum_manager.compute(env_ids=env_ids)
    # 重置场景各元素的内部缓冲
    self.scene.reset(env_ids)
    # 对这些环境应用 reset 模式事件
    if "reset" in self.event_manager.active_terms:
        env_step_count = self._sim_step_counter // self.cfg.decimation
        self.event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=env_step_count)
    # 各管理器依次重置（顺序敏感），返回的统计信息写进 extras["log"]
    self.extras["log"] = dict()
    info = self.observation_manager.reset(env_ids)   # 观测 → 动作 → 奖励 → 课程
    ...                                              # → 命令 → 事件 → 终止 → 记录
    index_fill_(self.episode_length_buf, env_ids, 0)  # 回合计数清零
```

**课程更新排在第一位**，这是本章最关键的顺序事实之一。课程管理器的 `compute(env_ids)` 对刚结束回合的环境逐项调用课程函数（本工程是地形等级和速度范围两项），让它读“上一回合打得怎么样”——回合累计奖励此刻还在奖励管理器的缓冲里，没被清零——再决定新回合的难度。排在场景重置、reset 事件和各管理器清零之前，意味着更新先落地、随即在本次重置中生效：地形课程直接更新这些环境的地形等级和原点，随后的 reset 事件把机器人放到新原点附近；速度课程扩大命令采样范围后，命令管理器的重置就按新范围采样。如果课程排在管理器清零之后，它读到的将是被清空的统计。这就是课程不在 `step()` 主流程里、而在每次重置开头被调用的完整含义：一个环境步里没有环境结束时，课程不会被调用；有环境结束时，只更新这些环境。

**场景重置**清空机器人、传感器等场景元素的内部缓冲。**reset 事件**只作用于 `env_ids` 里的环境：本工程 reset 模式有三项——`root_state`（在默认初态上加随机位置和朝向偏移）、`joint_state`（默认关节角乘随机系数）、`external_wrench`（本例参数全为 0，等于不施加外力）。其他环境不受打扰，各自的回合继续。传给事件管理器的 `global_env_step_count` 是总环境步数，供事件的触发间隔类条件使用，本工程的事件项没有用到这类条件。

**各管理器依次重置**，顺序在源码里注明是敏感的：观测 → 动作 → 奖励 → 课程 → 命令 → 事件 → 终止 → 记录。每个管理器清掉自己的计数器、计时器或回合累计值，同时返回一份统计信息，全部汇入 `extras["log"]`。奖励管理器返回的是“本回合各项奖励的平均值”，键名形如 `Episode_Reward/项名`——训练日志里按回合统计的分项奖励曲线，数据就从这里流出。命令管理器的重置会为这些环境立即重新采样命令并重置计时（所以第 4 节说，重置过的环境不会在当步的命令更新里被再次采样）。最后 `episode_length_buf` 清零，新回合从第 0 步重新计。

`reset()` 入口在 `_reset_idx` 之后还多做两件事：把场景数据写回物理后端，并调用一次物理前向刷新，让重置的状态立刻反映到物理里。`step()` 内部的重置不做这一步——新状态会在下一个环境步的写数据阶段提交，那时物理推进紧随其后，不需要单独刷新。

## 6. 四种事件时机对照

事件配置里每项的 `mode` 字符串决定执行时机。框架在固定位置触发四种模式，全部对上了源码：

| 模式 | 触发位置 | 执行频率 | 本工程的项 |
| --- | --- | --- | --- |
| `prestartup` | 构造中、事件管理器创建后、物理启动前 | 整场一次 | 未配置 |
| `startup` | 构造末尾、全部管理器创建后 | 整场一次 | `material`、`torso_mass` |
| `reset` | `_reset_idx` 中、场景重置后 | 每次有环境重置 | `root_state`、`joint_state`、`external_wrench`（参数全 0） |
| `interval` | `step()` 末段、命令更新后 | 事件管理器按各项 `interval_range_s` 自行计时 | `push`（每环境 5 s） |

两个容易混淆的界线。其一，startup 与 reset 的分界不是“随机化与否”——四种模式的事件都可以随机——而是“执行几次”：startup 的随机结果整场训练保持，reset 的每次重置重来。本工程把质量、摩擦放在 startup，是让策略在整个训练里适应同一台“体质随机”的机器人；初态放在 reset，是每回合换一个起点。其二，interval 与 reset 的分界在“计时归谁管”：reset 事件由环境的重置流程触发，interval 事件由事件管理器自己计时、环境只负责每步递上 `dt`。事件项内部还有触发间隔等配置细节，属于事件配置的内容，本章只锁定调用位置。

## 7. 时序查阅

正文按三个阶段讲解，这里把全部关键操作按发生顺序集中列出，供对照查阅。

### 7.1 构造阶段（一次）

| 操作 | 执行者 | 输入 → 输出/效果 |
| --- | --- | --- |
| 解析配置入口 | 官方入口的配置解析函数 | 注册表字符串 → `G1VelocityEnvCfg()` 配置对象（`__post_init__` 已执行） |
| 命令行覆盖 | 官方入口的覆盖函数 | `--num_envs` 等参数 → 写回配置对象字段 |
| 启动仿真运行时 | 官方入口的启动器 | 配置中的物理后端选择 → 运行时进程就绪 |
| 构造环境 | `gym.make` | 任务 ID + 配置对象 → `ManagerBasedRLEnv` 实例 |
| 创建仿真上下文 | 环境基类 | `cfg.sim` → 打印设备、种子、步长信息 |
| 创建场景 | 环境基类 | `cfg.scene` → 地形、每环境一台 G1、传感器、灯光 |
| 创建事件管理器 + prestartup | 环境基类 | `cfg.events` → 事件管理器；prestartup 事件（本工程无） |
| 启动物理、预填数据 | 环境基类 | `sim.reset()` + 一次 `scene.update` → 物理句柄激活、缓冲有效 |
| 创建命令~课程管理器 | 环境 `load_managers` | 各字段配置 → 命令、记录、动作、观测、终止、奖励、课程管理器 |
| 生成 Gym 空间 | 环境 `_configure_gym_env_spaces` | 观测组与动作项维度 → 观测空间 (N, 480)/(N, 495)、动作空间 (N, 29) |
| startup 事件 | 环境 `load_managers` 末尾 | `material`、`torso_mass` 各环境随机一次，整场保持 |
| 首次 reset | 官方入口（零动作直接调；训练由包装器构造时调） | 全部环境走 `_reset_idx` → 初态、首批观测 |

### 7.2 每个环境步（step，0.02 s）

| 操作 | 执行者 | 输入 → 输出/效果 |
| --- | --- | --- |
| 动作处理 | 动作管理器 `process_action` | (N, 29) 原始动作 → 关节位置目标（暂存） |
| 物理循环 ×4 | 环境 + 场景 + 物理后端 | `apply_action` → `write_data_to_sim` → `sim.step` → `scene.update`，各 4 次 |
| 计数器 | 环境 | `episode_length_buf`、`common_step_counter` 各 +1 |
| 终止判断 | 终止管理器 `compute` | 场景状态 → `terminated`、`time_outs`、`reset_buf` |
| 奖励计算 | 奖励管理器 `compute(dt=0.02)` | 各项得分 × 权重 × dt → `reward_buf`；回合累计由管理器保存 |
| 回合重置（如有） | 环境 `_reset_idx` | 见 7.3 |
| 命令更新 | 命令管理器 `compute(dt=0.02)` | 剩余时间递减 → 到期环境重采样目标 |
| interval 事件 | 事件管理器 `apply(mode="interval")` | 各项倒计时递减 → 到期项执行（`push` 每 5 s） |
| 观测计算 | 观测管理器 `compute` | 场景与命令状态 → (N, 480)/(N, 495) 观测 + 历史缓冲更新 |
| 返回 | 环境 `step` | 五元组 `(obs, reward, terminated, time_outs, extras)` |

### 7.3 每次回合重置（_reset_idx，只作用于 env_ids）

| 操作 | 执行者 | 输入 → 输出/效果 |
| --- | --- | --- |
| 课程更新 | 课程管理器 `compute(env_ids)` | 上一回合统计 → 更新地形等级、速度范围 |
| 场景重置 | `scene.reset(env_ids)` | 清场景元素内部缓冲 |
| reset 事件 | 事件管理器 `apply(mode="reset")` | `root_state`、`joint_state`、`external_wrench`（全 0） |
| 管理器重置 | 观测→动作→奖励→课程→命令→事件→终止→记录 | 清各自计数/累计，统计汇入 `extras["log"]`；命令重采样 |
| 计数清零 | 环境 | `episode_length_buf[env_ids] = 0` |

## 8. 练习

1. 排顺序：某个环境在第 999 个环境步超时。从“这一步的终止判断”到“策略拿到下一步观测”，按顺序列出发生在这个环境上的所有事，并回答：策略下一步拿到的观测对应什么状态？
2. 课程时机：4096 个环境在一整个环境步里都没有终止，这一步课程管理器被调用了吗？如果只有一个环境摔倒，课程更新作用于哪些环境？为什么课程函数此时还能读到上一回合的累计奖励？
3. decimation：把 `decimation` 从 4 改成 2（`sim.dt` 不变），物理循环执行几次？同一份动作持续几个物理步？`steps_per_call` 的值由谁决定，本工程为什么是 1？
4. 改配置：想让躯干质量每个回合都重新随机，只改 `events_cfg.py` 里的一个字段就行。改哪个字段、改成什么？改完后质量随机化的执行位置从构造末尾挪到哪里？
5. 辨析：“奖励算完才重置”决定了一个什么事实？如果顺序反过来（先重置再算奖励），倒地那一步的得分会去哪里、课程还能读到正确的回合统计吗？

## 9. 完成标准

- 能按顺序说清构造链：查注册表解析字符串入口 → 实例化配置 → 命令行覆盖 → 启动运行时 → `gym.make` 构造环境，并指出 `__post_init__` 在哪一步执行。
- 能复述管理器创建顺序（命令 → 记录 → 动作 → 观测 → 终止 → 奖励 → 课程）和两条依赖原因，说明事件管理器为什么创建得最早、startup 为什么放最后。
- 能逐步说出 `step()` 的执行顺序，并解释三个关键顺序点：观测在重置之后计算、奖励在重置之前计算、PhysX 下物理循环执行 4 次的原因。
- 能说出 `_reset_idx` 的内部顺序，解释课程为什么排在第一位、它读取的统计此时为什么还没被清零。
- 能用四种事件时机对照表，说清 startup 与 reset 的分界（执行次数）和 interval 与 reset 的分界（计时归谁管）。

## 10. 官方参考资料

| 官方资料 | 适合查阅的内容 |
| --- | --- |
| [Isaac Lab v3.0.0 环境类 API](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.envs.html) | `ManagerBasedRLEnv`、`ManagerBasedEnv` 的方法说明与调用约定 |
| [Isaac Lab v3.0.0 管理器 API](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.managers.html) | 各管理器的接口、事件模式的官方定义 |
| [Isaac Lab v3.0.0 官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0) | 核对 `step`、`_reset_idx`、`load_managers` 的语句顺序与注释 |
