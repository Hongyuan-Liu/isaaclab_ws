# 环境配置：`env_cfg.py`

![第 7 章封面：环境配置：env_cfg.py](images/7-00-封面.svg)

第 5、6 章讲了一台 G1 的配置和运行。一个训练任务远不止一台机器人：还要有地图、传感器、目标速度、奖励、终止条件……这些配置分散在 `tasks/velocity/config/g1/` 的八个文件里，由 [env_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py) 中的 `G1VelocityEnvCfg` 组合成一份完整的环境配置。本章回答：这份环境配置要组织哪些内容，本例怎样组合它们，又在哪里设置整个环境共用的参数。

第 1 节看 Manager-based 环境配置规定了哪些字段；第 2 节看本例怎样组合八个配置文件；第 3 节看 `__post_init__` 里的仿真节奏、物理设置和其他全局参数；第 4 节看策略演示时的配置差异 `play_mode`。

## 1. 一份 Manager-based 环境配置要组织什么

第 4 章的注册代码把任务 ID 的配置入口指向 `G1VelocityEnvCfg`，Manager-based 任务的全部内容都写在这个配置类里。它要组织哪些内容，由父类 `ManagerBasedRLEnvCfg` 规定。配置类用 Isaac Lab 的装饰器 `@configclass` 定义，用法类似 Python 的 `dataclass`：类里写带默认值的字段，创建后自动调用 `__post_init__` 做补充设置。

父类规定了八个任务内容字段，框架按字段名读取，名字不能改。`scene` 用来创建场景，其余七个各交给一个管理器处理：

| 字段 | 通用职责 | 必填或省略时 |
| --- | --- | --- |
| `scene` | 场景：并行环境数，以及每个环境里有哪些机器人、物体、地形、传感器和灯光 | 必填 |
| `commands` | 命令：给任务设定的目标，如目标速度、目标位姿；按规则采样并定期更换 | 可省略，默认 `None`，不生成命令 |
| `actions` | 动作：策略输出的每一维怎样换算成对机器人的控制，如关节目标角或力 | 必填 |
| `observations` | 观测：分组声明网络能读到哪些量，以及缩放、噪声、历史帧等处理 | 必填 |
| `rewards` | 奖励：由哪些项组成、每项用什么函数和权重 | 必填 |
| `terminations` | 终止：回合在什么条件下结束，包括超时截断和各种失败条件 | 必填 |
| `events` | 事件：在启动时、回合重置时或按时间间隔对环境执行的操作，如设置初态、随机化物理属性、施加推扰 | 可省略，默认只有一项：重置时把场景恢复为场景配置中的默认状态 |
| `curriculum` | 课程：根据训练表现调整任务难度的规则 | 可省略，默认 `None`，不调整难度 |

这几类彼此通过名字引用，例如奖励要读命令，就写命令项的名字。除了这八个字段，父类还有一批运行参数，如 `decimation`（每个环境步含几个物理步）、`episode_length_s`（回合最大时长）、`sim`（仿真设置）和 `seed`。

## 2. 本例的组合

[env_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py) 中的 `G1VelocityEnvCfg` 先声明八个字段，这里省略了原文件的注释：

```python
@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: FlatSceneCfg = FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
```

八个字段的配置类各从同目录的一个文件导入，`env_cfg.py` 只做组合：

| 字段 | 配置类 | 文件 | 本例内容 |
| --- | --- | --- | --- |
| `scene` | `FlatSceneCfg` | [scene_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/scene_cfg.py) | 4096 个并行环境；由地形生成器铺出的平地地图；每个环境一台 G1（资产配置来自 `assets/g1.py`）；躯干上的高度扫描器；全身刚体的接触传感器；一盏穹顶光 |
| `commands` | `CommandsCfg` | [commands_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/commands_cfg.py) | 一个命令项 `base_velocity`：前后、侧向速度和转向角速度三个分量，每 10 s 重新采样 |
| `actions` | `ActionsCfg` | [actions_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/actions_cfg.py) | 一个动作项 `joint_position`：29 维动作换算成 29 个关节的目标角 |
| `observations` | `ObservationsCfg` | [observations_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/observations_cfg.py) | 两个观测组：`policy` 给策略网络，`critic` 给价值网络 |
| `rewards` | `RewardsCfg` | [rewards_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/rewards_cfg.py) | 19 个奖励项，涵盖速度跟踪、存活、平稳、能耗、姿态和步态 |
| `terminations` | `TerminationsCfg` | [terminations_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/terminations_cfg.py) | 3 个终止项：超时、根部过低、倾斜过大 |
| `events` | `EventsCfg` | [events_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/events_cfg.py) | 6 个事件项：启动时随机化材质和躯干质量；重置时设置躯干外力（本例范围为 0，实际不施加）、整体初态和关节初态；每 5 s 推扰一次 |
| `curriculum` | `CurriculumCfg` | [curriculum_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/curriculum_cfg.py) | 2 个课程项：地形等级、线速度命令范围 |

![G1VelocityEnvCfg 组合八个配置文件；算法配置独立，只靠注册配成一对](images/7-01-配置组合.svg)

## 3. `__post_init__`：全局参数与字段之间的一致

`__post_init__` 是配置对象创建完成后自动调用的方法（`@configclass` 基于 Python 的 dataclass），这里只改配置字段，不启动仿真：

```python
def __post_init__(self):
    self.seed = 42
    self.decimation = 4
    self.episode_length_s = 20.0
    self.sim.dt = 0.005
    self.sim.render_interval = self.decimation
    self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    self.sim.physics_material = self.scene.terrain.physics_material
    self.sim.visualizer_cfgs = ViserVisualizerCfg()
    self.ui_window_class_type = None
    self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain is not None
```

它做两类事。一是设置环境整体的运行参数，它们不属于八个字段，而是父类自带的：仿真节奏、物理设置、随机种子、默认查看器。二是让字段之间保持一致：仿真的默认接触材质取自场景里地形的材质；地形是否按难度分级，取决于课程配置里有没有地形课程项。

### 3.1 仿真节奏：物理步和环境步

仿真按什么节奏往前走？这里有两个时间尺度。物理引擎每推进一次叫一个**物理步**：它要解接触、关节约束和刚体运动，步长越小越准、越稳定。策略每做一次决策叫一个**环境步**：读一次观测、给一次动作、得一次奖励。策略没必要像物理引擎那样频繁地决策，真机的控制程序通常也比电机驱动慢得多。所以一个环境步里包含若干个物理步，这几个物理步都沿用同一个动作。

| 设置 | 是什么 | 本例 |
| --- | --- | --- |
| `sim.dt` | 物理步长：物理引擎每推进一次的仿真时间 | 0.005 s |
| `decimation` | 一个环境步包含几个物理步；环境步长 = `sim.dt` × `decimation`，也就是第 1 章说的策略决策一次的间隔 | 4，环境步 0.02 s |
| `episode_length_s` | 一个回合最长多少仿真秒，到时就超时结束 | 20 s，即 1000 个环境步 |
| `sim.render_interval` | 每几个物理步更新一次画面；只影响显示 | 4，与环境步一致 |

汇总起来，物理步 0.005 s（200 Hz），环境步 0.005 × 4 = 0.02 s（50 Hz）。

### 3.2 物理设置

两项与物理有关：

- **`PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)`**：PhysX 在 GPU 上为接触信息预留的缓冲容量，默认是 `5 * 2**15`。几千台 G1 同时与地面接触时，接触点很多，本例把它加大一倍，避免缓冲不够。
- **`sim.physics_material = self.scene.terrain.physics_material`**：没有单独设置材质的刚体，默认使用这里的材质。本例让它与地图材质相同，也就是静摩擦和动摩擦系数都为 1.0。

### 3.3 其余设置

- **`seed = 42`**：环境的随机种子，初态、物理参数、命令等随机采样都从它开始。
- **`sim.visualizer_cfgs = ViserVisualizerCfg()`**：默认查看器用 Viser，在浏览器里看画面；命令行的 `--viz` 可以改选，训练时用 `--viz none` 关闭。
- **`ui_window_class_type = None`**：不创建 Kit 桌面版的环境控制窗口，不影响 Viser。
- **`scene.terrain.terrain_generator.curriculum = self.curriculum.terrain is not None`**：课程配置里有地形课程项时，地形生成器才按难度排列地形块。这一项让场景和课程两个字段保持一致。

## 4. `play_mode`：策略演示时的配置差异

```python
def play_mode(self):
    self.scene.num_envs = 32
    self.scene.terrain.terrain_generator.num_rows = 2
    self.scene.terrain.terrain_generator.num_cols = 10
    self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
```

`play_mode` 是策略演示时调用的钩子：`play` 加载配置后调用它，本例在其中把环境数设为 32、缩小地图、把命令范围放到上限。命令行参数还会再覆盖它，例如第 4 章第 9 节的 `play.sh` 传入 `--num_envs 4`，最终就是 4 个环境。

## 官方参考

- [Isaac Lab v3.0.0 Manager-based 环境配置：ManagerBasedRLEnvCfg](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.envs.html)
- [Isaac Lab v3.0.0 仿真配置：SimulationCfg](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/api/lab/isaaclab.sim.html)
