# 创建 Manager-based 工程

第 3 章里，我们给这个工程建好环境后，输入任务 ID `G1Locomotion-Velocity-Flat-G1`，`list_envs` 就能列出它，`zero_agent` 也能构造出 4 台 G1 的环境。这个任务并不在 Isaac Lab 源码里，它来自工作区中一个独立的工程 `projects/g1_locomotion/`。本文回答两个问题：第一，一个放在 Isaac Lab 之外的工程，怎样变成能按 ID 运行的任务；第二，开发这个任务时，要改模型、奖励、算法等内容，分别该去哪个文件。

讲解的对象就是 `g1_locomotion` 工程本身，顺序如下。第 1 节说明工程骨架从哪来：Isaac Lab 官方生成器能生成什么，本工程在此基础上保留了什么、改了什么。骨架有了，还要让 Python 和 Isaac Lab 认识这个包，这是第 2 节 `pyproject.toml` 的职责。Isaac Lab 找到包以后，要靠第 3 节的 `gym.register` 知道包里有哪个任务、用哪个环境类和哪份配置。第 4 节打开这份配置 `G1VelocityEnvCfg`，看它怎样把场景、命令、动作等八类内容组合起来，以及算法配置为什么单独放。第 5 节把前面的内容整理成一张职责地图，回答“要改什么去哪里”。第 6 节说明 `scripts/` 下训练和策略演示脚本的职责，以及运行结果写到哪里。

读完后，你应该能从 `list_envs` 输出的一行出发，逐列找到它在工程里的出处；拿到一项修改需求时，能直接指出要改哪个文件、改完是否需要重新同步环境。所有命令从工作区根目录执行，先激活第 3 章建好的工程环境。

## 1. 工程骨架从哪来

### 1.1 官方生成器

从零开始写一个 Isaac Lab 工程，要准备包结构、安装元数据、任务注册、环境配置和算法配置，文件之间的名字还要互相对得上。Isaac Lab 提供了一个模板生成器来完成这些准备工作，入口是 `isaaclab` 命令的 `--new` 选项（简写 `-n`）。这是一个维护选项，不是 `list_envs` 那样的子命令，所以要写成 `isaaclab --new`。

`--new` 后面的参数全部转交给生成器。查看生成器自己的选项：

```bash
isaaclab --new --help
```

不带参数时，生成器以问答方式逐项询问；加上 `--non_interactive`，就改为全部从命令行参数读取。带了下表中的生成参数却不加 `--non_interactive`，生成器会报错退出。几个关键选项如下：

| 选项 | 作用 | 默认值 |
| --- | --- | --- |
| `--task_type external\|internal` | External：工程放在 Isaac Lab 仓库之外，自成一个可安装的包（官方推荐）；Internal：任务直接写进 Isaac Lab 源码的 `source/isaaclab_tasks` | `external` |
| `--project_path`、`--name` | 工程的父目录和工程名。工程名必须是合法的 Python 标识符，它同时成为包名；父目录不能位于 Isaac Lab 仓库内 | 非交互模式下必填 |
| `--author` | 作者，写入 `pyproject.toml` 和 `LICENSE`；可重复给出多个 | 非交互模式下必填 |
| `--initial_content cartpole\|stubbed\|blank` | 初始内容：Cartpole 是能直接运行的倒立摆示例；Stubbed 生成同样的文件结构，但任务函数只抛出 `NotImplementedError`，必填配置写成 `MISSING`；Blank 只有包结构和工具配置，没有任务 | `cartpole` |
| `--task_name`、`--robot_name` | 任务族名和机器人名，决定目录名和任务 ID | `balance`、`cartpole` |
| `--workflow` | 工作流，如 `manager-based:single-agent` | `manager-based:single-agent` |
| `--rl_library`、`--rl_algorithm` | 为哪些强化学习库和算法生成配置文件 | `rsl_rl`、`ppo` |

为了看清生成器给出的骨架，可以用与本工程相同的名字，生成一个 Stubbed 工程到临时目录。下面的命令只是示意，不要把 `--project_path` 指向 `projects/`，那里已经有本例工程：

```bash
isaaclab --new --non_interactive --task_type external \
  --project_path /tmp/isaaclab_template_demo --name g1_locomotion --author "Your Name" \
  --initial_content stubbed --task_name velocity --robot_name g1 \
  --workflow manager-based:single-agent --rl_library rsl_rl --rl_algorithm ppo
```

生成器会在 `/tmp/isaaclab_template_demo/g1_locomotion/` 下创建以下文件（`.gitignore`、`.vscode/` 等工具配置从略），并在该目录初始化一个 Git 仓库。输出中有一行 `Generating 'G1Locomotion-Velocity-G1' task...`，说明生成的任务 ID 是 `G1Locomotion-Velocity-G1`：

```text
g1_locomotion/
├── pyproject.toml                  # 包元数据、依赖、任务入口登记
├── README.md
├── LICENSE
├── scripts/list_envs.py            # 转调 isaaclab list_envs 的兼容脚本
├── src/g1_locomotion/
│   ├── __init__.py
│   ├── assets/__init__.py          # 资产配置的位置
│   ├── assets/data/.gitkeep        # 模型文件的位置
│   └── tasks/
│       ├── __init__.py             # 让各任务目录的注册代码随包导入执行
│       └── velocity/               # 任务族
│           ├── config/g1/          # 某个机器人的任务配置
│           │   ├── __init__.py     # gym.register
│           │   ├── env_cfg.py      # 环境配置：场景、动作、观测、事件、奖励、终止都在这一个文件里
│           │   └── agents/rsl_rl_ppo_cfg.py   # RSL-RL 的 PPO 配置
│           └── mdp/                # 任务函数：events、observations、rewards、terminations 四个占位文件
└── tests/test_registration.py      # 检查任务注册
```

官方文档把这种骨架称为 External 工程、`src` 布局，指的是两个特点。**External** 指工程独立于 Isaac Lab 仓库，有自己的 `pyproject.toml`，像普通 Python 包一样安装，代码和版本管理都与 Isaac Lab 仓库分开。**`src` 布局**指 Python 包 `g1_locomotion` 放在 `src/` 子目录里，不直接放在工程根目录。这样，在工程根目录启动 Python 时，不会因为当前目录恰好有个同名文件夹而误导入源码；能导入 `g1_locomotion`，说明包确实装进了环境。

目录名也有固定的组织约定：`tasks/<任务族>/config/<机器人>/` 放某个机器人在这个任务族里的配置与注册，`tasks/<任务族>/mdp/` 放这个任务族共用的任务函数。这些名字只是约定，框架不会按目录名去找文件；真正把它们连起来的，是下面几节要讲的登记和显式引用。

### 1.2 本工程保留了什么、改了什么

`g1_locomotion` 沿用了生成器的骨架，然后按 G1 速度任务的需要填充和调整。当前工程的结构如下：

```text
projects/g1_locomotion/
├── pyproject.toml
├── README.md
├── scripts/                         # 训练、策略演示、资产检查、评估脚本（第 6 节）
├── src/g1_locomotion/
│   ├── assets/
│   │   ├── g1.py                    # G1 资产配置：模型路径、关节名、初态、PD 执行器
│   │   └── data/g1_29dof/           # G1 29 自由度 USD 模型及来源记录
│   └── tasks/
│       ├── __init__.py              # 与生成器模板相同
│       └── velocity/
│           ├── config/g1/
│           │   ├── __init__.py      # gym.register
│           │   ├── env_cfg.py       # 组合下面八个文件，设置仿真节奏
│           │   ├── scene_cfg.py
│           │   ├── commands_cfg.py
│           │   ├── actions_cfg.py
│           │   ├── observations_cfg.py
│           │   ├── rewards_cfg.py
│           │   ├── terminations_cfg.py
│           │   ├── events_cfg.py
│           │   ├── curriculum_cfg.py
│           │   └── agents/rsl_rl_ppo_cfg.py
│           └── mdp/
│               ├── rewards.py       # 本任务自定义的奖励函数
│               └── curricula.py     # 本任务自定义的课程函数
└── tests/                           # 不启动仿真的单元测试
```

与生成结果对照，差别集中在下面几处：

| 位置 | 生成器给出的 | 本工程 | 原因 |
| --- | --- | --- | --- |
| `pyproject.toml`、`src/` 布局、`tasks/__init__.py` | 模板内容；依赖按所选学习库写成 `isaaclab-dev[rsl-rl]` | 保留，只把依赖扩成 `isaaclab-dev[isaacsim,rsl-rl,viser,video]`（第 2 章第 6 节的做法，再加上查看器和录视频要用的两项）；`tasks/__init__.py` 一字未改 | 安装和注册的机制不需要改 |
| 任务 ID | `G1Locomotion-Velocity-G1`，由“工程名-任务族-机器人”拼成 | `G1Locomotion-Velocity-Flat-G1` | 在 ID 中注明是平地任务 |
| 环境配置 | 全部写在 `env_cfg.py` 一个文件里，没有命令和课程 | `env_cfg.py` 只负责组合，每类配置单独一个文件，增加了命令和课程 | 速度任务的每类配置都较长，按职责拆开便于单独阅读和修改 |
| `mdp/` | 四个占位文件 | 只有 `rewards.py`、`curricula.py` | 其余功能都能用官方实现（第 5 节） |
| `scripts/list_envs.py` | 有 | 删除 | 官方 `isaaclab list_envs` 已经能完成，不需要只转发参数的脚本 |
| `scripts/` 其他脚本、`assets/` | `scripts/` 只有上一行的脚本；`assets/` 只有空的 `data/` | 增加训练、演示、检查、评估脚本，G1 模型和资产配置 | 本任务的实际需要 |

还有一处差别在注册文件里，第 3 节再看。

## 2. `pyproject.toml`：让 Python 和 Isaac Lab 认识这个包

骨架有了，但 Python 还不知道 `src/g1_locomotion/` 是一个包，Isaac Lab 也不知道这个包里有任务。这两件事都由 [pyproject.toml](../../projects/g1_locomotion/pyproject.toml) 声明，并在安装时写进环境。下面两张表是本节重点：

```toml
[project]
name = "g1_locomotion"
version = "0.1.0"
description = "Isaac Lab environments for g1_locomotion."
readme = "README.md"
license = { file = "LICENSE" }
authors = [
    { name = "liuhongyuan" },
]
requires-python = ">=3.12,<3.13"
dependencies = [
    # isaacsim：物理与渲染运行时；rsl-rl：训练库；viser：浏览器查看器；video：录制视频用的 moviepy。
    "isaaclab-dev[isaacsim,rsl-rl,viser,video]",
]

[project.entry-points."isaaclab.tasks"]
g1_locomotion = "g1_locomotion.tasks"
```

`[project]` 是 Python 打包标准规定的包元数据表。`name` 是安装后的包名，`version` 是版本号；`requires-python` 限定 Python 3.12；`dependencies` 写的是 Isaac Lab 仓库根项目的名字 `isaaclab-dev` 和四个可选依赖（第 2 章讲过它们的含义）。`isaaclab-dev` 不在 PyPI 上，uv 靠下面 `[tool.uv.sources]` 里的本地路径找到它。

`[project.entry-points."isaaclab.tasks"]` 声明一个插件入口（entry point）。插件入口是包元数据的一部分，作用是让别的程序按约定的组名发现本包提供的功能。这里的组名是 `isaaclab.tasks`，由 Isaac Lab 规定；等号左边的 `g1_locomotion` 是入口名，只用来区分同组的多个入口；右边的 `g1_locomotion.tasks` 是要导入的模块。

它和任务的关系是：官方命令在按任务 ID 查找任务之前，先导入 `isaaclab.tasks` 组里登记的全部模块。导入 `g1_locomotion.tasks` 会执行工程里的注册代码，任务 ID 就进入了注册表。所以 Isaac Lab 不扫描磁盘目录，也不需要知道工程放在哪里，它只认环境里登记过的入口。

插件入口是安装时登记在环境里的，这一点决定了什么时候要重新同步环境。普通源码改完即生效，因为 uv 把工程以可编辑方式装进它的环境；但包名、版本和插件入口是登记在环境里的副本。修改 `pyproject.toml` 里的这些元数据之后，环境里登记的仍是旧信息，必须在工程目录里重新执行 `uv sync`，让环境重新登记。

文件的其余部分不影响任务注册，按用途分为几组：

| 部分 | 作用 |
| --- | --- |
| `[build-system]`、`[tool.uv.build-backend]` | 用 `uv_build` 构建包，`module-name` 指明 `src/` 下的包名 |
| `[project.optional-dependencies]`、`[dependency-groups]` | 可选功能和开发工具的依赖，本例的功能已经写在上面的 `dependencies` 里，不使用它们 |
| `[tool.uv]`、`[tool.uv.sources]`、`[[tool.uv.index]]` | 只给 uv 使用的依赖解析规则。生成器在 `[tool.uv.sources]` 中把 `isaaclab-dev` 等名字指向本地源码的相对路径，如 `../../IsaacLab`。`uv sync` 就是按这些规则解析依赖的，所以工程自己的环境才能装上 Isaac Lab |
| `[tool.ruff]`、`[tool.pyright]`、`[tool.pytest.ini_options]`、`[tool.codespell]` | 代码格式、类型检查和测试工具的设置，与运行无关 |

## 3. 注册：任务 ID 登记了什么

### 3.1 `gym.register`

Isaac Lab 导入 `g1_locomotion.tasks` 后，就能找到这个包。但包里有哪些任务、每个任务用哪个环境类、读哪份配置，要由注册代码说明。生成器提供的 `tasks/__init__.py` 负责在包被导入时，让各任务目录 `__init__.py` 中的注册代码随之执行；开发时不需要改这个文件。本例唯一的任务注册在 [tasks/velocity/config/g1/\_\_init\_\_.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/__init__.py)，全文如下：

```python
"""Gym注册只提供任务查找，不启动仿真或训练。"""

import gymnasium as gym

TASK_ID = "G1Locomotion-Velocity-Flat-G1"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1VelocityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg",
    },
)
```

`gym.register` 是第三方库 Gymnasium 提供的函数。Gymnasium 是强化学习环境的通用接口库，内部维护一张进程内的全局注册表，按 ID 记录每个环境的构造信息。调用 `gym.register` 只是往这张表里加一条记录，返回 `None`；它不导入环境类，不创建环境，也不启动仿真。各参数如下：

| 参数及本例取值 | 作用 |
| --- | --- |
| `id="G1Locomotion-Velocity-Flat-G1"` | 任务 ID，命令行 `--task` 后面填的就是它。ID 在注册表里必须唯一 |
| `entry_point="isaaclab.envs:ManagerBasedRLEnv"` | 环境类，格式为“模块路径:类名”。它与 `pyproject.toml` 的插件入口名字相近，但不是一回事：插件入口指向要导入的任务包，这里指向环境类 |
| `disable_env_checker=True` | 关闭 Gymnasium 的环境检查。不写时，Gymnasium 用 `gym.make` 创建环境时会套上一层 `PassiveEnvChecker` 包装：创建时检查动作和观测空间，第一次 reset、step 时检查返回值，都按单个环境的接口约定。Isaac Lab 的环境一次返回所有并行环境的批量张量，生成器模板和官方任务普遍关闭这项检查，本例沿用 |
| `kwargs["env_cfg_entry_point"]` | 环境配置类的位置，同样是“模块:类名”字符串 |
| `kwargs["rsl_rl_cfg_entry_point"]` | RSL-RL 算法配置类的位置 |

`kwargs` 是 Gymnasium 留给注册者的附加信息，键名由使用它的程序约定。Isaac Lab 约定用 `env_cfg_entry_point` 找环境配置，用 `<库名>_cfg_entry_point` 找某个强化学习库的算法配置。

两个配置入口都用 `f"{__name__}..."` 拼出来。`__name__` 是当前模块的完整名，在这个文件里等于 `g1_locomotion.tasks.velocity.config.g1`，所以环境配置入口最终是 `g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg`。这样写，挪动目录时不必手改字符串里的包路径。

为什么全部用字符串，而不直接导入类？因为注册发生在导入任务包的时候，`list_envs` 这类只想看看有哪些任务的命令也会触发它。字符串不需要导入配置类，配置类所依赖的仿真模块、模型路径都不会被碰到，所以 `list_envs` 不启动 Isaac Sim 也能在几秒内列出任务。等到真正构造环境时，官方入口才按字符串导入类。这也是第 2、3 章强调“任务出现在列表里，不说明配置能实例化”的原因。

### 3.2 `list_envs` 的每一列从哪里来

现在可以把第 3 章读过的任务列表和注册代码对上了。本机运行：

```bash
isaaclab list_envs --keyword G1Locomotion
```

输出（省略标题行）：

```text
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
| S. No. | Task Name                     | Entry Point                     | Config                                                          | RL Libraries |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
|   1    | G1Locomotion-Velocity-Flat-G1 | isaaclab.envs:ManagerBasedRLEnv | g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg | rsl_rl       |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
```

逐列对照：

| 列 | 来自注册代码的哪一处 | 对应的工程文件 |
| --- | --- | --- |
| `Task Name` | `id=TASK_ID` | `config/g1/__init__.py` |
| `Entry Point` | `entry_point=` | 框架自带的 `ManagerBasedRLEnv`，工程里没有对应文件 |
| `Config` | `kwargs["env_cfg_entry_point"]` 拼接后的字符串 | `config/g1/env_cfg.py` 中的 `G1VelocityEnvCfg` |
| `RL Libraries` | `kwargs["rsl_rl_cfg_entry_point"]`：`list_envs` 逐个检查六个库的 `<库名>_cfg_entry_point` 键，本例只有 `rsl_rl` 这一个 | `config/g1/agents/rsl_rl_ppo_cfg.py` 中的 `G1PPORunnerCfg` |

而这一行之所以能出现，是因为 `pyproject.toml` 登记了入口 `g1_locomotion.tasks`，导入它时执行了上面的 `gym.register`。

### 3.3 与生成器模板的差别

生成器给出的注册代码还多两样东西：`from . import agents`，以及 `kwargs` 中的 `"default_agent": "rsl_rl"`。本工程把算法配置入口写成 `f"{__name__}.agents.rsl_rl_ppo_cfg:..."`，不需要预先导入 `agents` 包；同时去掉了 `default_agent`。类名也换了：模板的 `VelocityEnvCfg`、`PPORunnerCfg` 在本工程里是 `G1VelocityEnvCfg`、`G1PPORunnerCfg`，注册字符串随之修改。第 3 章讲过，没有登记默认库时，`train` 和 `play` 必须显式写 `--rl_library rsl_rl`，第 6 节的两个 shell 脚本替你写好了这一项。

## 4. 配置组合：`G1VelocityEnvCfg`

### 4.1 一份 Manager-based 环境配置要组织什么

注册代码把 `Config` 列指向 `G1VelocityEnvCfg`。Manager-based 环境的全部任务内容都写在这个配置类里，那么它要组织哪些内容？

答案由它的父类 `ManagerBasedRLEnvCfg` 规定。这是 Isaac Lab 官方的配置类，用 `@configclass` 装饰。第 1 章见过的 `@configclass` 用法类似 Python 的 `dataclass`：类里写带默认值的字段，创建实例时得到一份可修改的配置对象，创建后自动调用 `__post_init__` 做补充设置。配置对象只是声明（第 1 章），环境类拿到配置后，才按各字段创建场景和管理器。

`ManagerBasedRLEnvCfg` 规定了下面八个任务内容字段。框架按字段名读取配置，所以名字不能改。`scene` 用来创建场景，其余七个字段各交给一个对应的管理器处理：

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

这几类是并列的职责，彼此通过名字引用。例如奖励和观测要读命令，就写命令项的名字；动作和观测要读机器人，就写场景里机器人字段的名字。事件不只是重置，终止也不只是超时；生成器的 Stubbed 模板就没有命令和课程两个字段，需要时再加。

除了这八个字段，父类还有一批运行参数，如 `decimation`（每个环境步包含几个物理步，必填）、`episode_length_s`（回合最大时长，必填）、`sim`（仿真设置）和 `seed`。

### 4.2 本例的组合

[env_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py) 中的 `G1VelocityEnvCfg` 如下，这里省略了原文件的注释：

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

    def play_mode(self):
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
```

八个字段都填了，每个字段的配置类从同目录的一个文件导入。这个文件本身只做组合，不写具体的奖励项或动作规则：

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

`__post_init__` 在配置对象创建后设置各模块共用的参数：随机种子（训练和演示入口会用算法配置的 `seed` 覆盖它）、第 3 章算过的仿真节奏（`dt=0.005`、`decimation=4`、回合 20 s）、PhysX 物理后端的接触缓冲容量、默认接触材质、默认查看器 Viser，以及地形生成器是否按课程组织。

`play_mode` 是父类 `ManagerBasedRLEnvCfg` 提供的策略演示钩子：官方策略演示入口加载配置后调用它，加 `--train_env_cfg` 时不调用，直接使用训练配置。父类的默认实现把环境数限制在 50 以内并关闭观测噪声；本例覆写时不调用父类实现，改为把环境数设为 32、缩小地图、把命令范围直接放到上限，因此观测噪声仍然保留。之后命令行参数还会覆盖其中的值，例如第 6 节的 `play.sh` 传入 `--num_envs 4`，最终就是 4 个环境。

### 4.3 `agents/` 与环境配置相互独立

算法配置 `G1PPORunnerCfg` 不在 `G1VelocityEnvCfg` 的字段里，而是单独放在 [agents/rsl_rl_ppo_cfg.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/config/g1/agents/rsl_rl_ppo_cfg.py)。它声明 RSL-RL 怎样训练：每轮每个环境采样多少步、训练多少轮、多久保存一次检查点、策略网络和价值网络的结构、PPO 的更新参数。

两份配置互不导入：`env_cfg.py` 不引用算法配置，`rsl_rl_ppo_cfg.py` 也不引用环境配置。把它们配成一对的，只有注册代码里的两个字符串入口。因此同一个任务可以交给不同的强化学习库训练，每个库各登记一个 `<库名>_cfg_entry_point`，环境配置一行不改；反过来，调整网络层数或学习率，也不会改动环境配置。

两者之间只有一处按名字约定的衔接：算法配置的 `obs_groups = {"actor": ["policy"], "critic": ["critic"]}` 写的是观测配置里的组名。修改观测组名时，要同步修改这里。

## 5. 职责地图：要改什么，去哪个文件

把前面几节合起来，开发 G1 速度任务时的修改位置如下。路径相对于 `projects/g1_locomotion/src/g1_locomotion/`，`config/g1/` 指 `tasks/velocity/config/g1/`：

| 要改什么 | 文件 | 典型内容 |
| --- | --- | --- |
| 模型 | `assets/data/g1_29dof/` | USD 模型文件 |
| 资产配置 | [assets/g1.py](../../projects/g1_locomotion/src/g1_locomotion/assets/g1.py) | 模型路径、关节名、默认关节角、PD 增益与力矩限制 |
| 场景 | `config/g1/scene_cfg.py` | 地形、机器人放进场景的路径、传感器、灯光 |
| 仿真节奏与后端 | `config/g1/env_cfg.py` 的 `__post_init__` | `sim.dt`、`decimation`、回合时长、物理后端设置、默认查看器 |
| 并行环境数 | `config/g1/env_cfg.py` 的 `scene` 字段 | 默认 4096；运行时也可用 `--num_envs` 覆盖 |
| 目标 | `config/g1/commands_cfg.py` | 速度命令的采样范围、重采样时间、站立比例 |
| 控制 | `config/g1/actions_cfg.py` | 控制哪些关节、`scale`、偏置 |
| 输入 | `config/g1/observations_cfg.py` | 观测项、缩放、噪声、历史帧 |
| 评分 | `config/g1/rewards_cfg.py` | 奖励项、权重、参数 |
| 结束 | `config/g1/terminations_cfg.py` | 超时与失败条件的阈值 |
| 随机化 | `config/g1/events_cfg.py` | 物理属性随机化、初态采样、推扰 |
| 难度 | `config/g1/curriculum_cfg.py` | 地形等级和命令范围的调整规则 |
| 算法 | `config/g1/agents/rsl_rl_ppo_cfg.py` | 采样步数、训练轮数、网络结构、PPO 参数 |
| 策略演示的配置差异 | `config/g1/env_cfg.py` 的 `play_mode` | 演示时的环境数、地图大小、命令范围 |
| 任务 ID、配置入口 | `config/g1/__init__.py` | `gym.register` |
| 包名、插件入口 | `projects/g1_locomotion/pyproject.toml` | 改完需要重新执行 `uv sync` |

表里只有最后一行需要重新同步，其余都是普通源码，改完下次运行即生效。

观测、奖励、终止、事件和课程配置里的每一项，都通过 `func=` 引用一个函数来完成实际计算，例如奖励项 `alive = RewardTermCfg(func=mdp.is_alive, weight=0.15)`。配置决定用哪个函数、传什么参数、权重多少，函数只负责计算。动作和命令则使用配置类：动作直接选用官方的 `JointPositionActionCfg`，命令用继承官方配置类的子类。这些函数和配置类有三个来源：

| 来源 | 本例用到的例子 |
| --- | --- |
| Isaac Lab 通用 MDP 模块 `isaaclab.envs.mdp` | 动作配置类 `JointPositionActionCfg`、命令配置类继承的官方 `UniformVelocityCommandCfg`，观测函数 `base_ang_vel`、奖励 `is_alive`、终止 `time_out`、事件 `push_by_setting_velocity` 等，占了绝大多数 |
| 官方速度任务的函数 `isaaclab_tasks.core.velocity.mdp` | 奖励 `track_lin_vel_xy_yaw_frame_exp`、`feet_slide`，课程 `terrain_levels_vel` |
| 本工程 `tasks/velocity/mdp/` 与 `commands_cfg.py` | 奖励 `joint_power`、`gait_contact`、`swing_clearance`，课程 `lin_vel_cmd_levels`；`commands_cfg.py` 中的子类 `VelocityCommandCfg`，增加了速度范围上限 `limit_ranges` |

本工程的原则是能用官方实现就用官方的，[mdp/](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/mdp/) 只放官方没有的函数，所以只有 [rewards.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/mdp/rewards.py) 和 [curricula.py](../../projects/g1_locomotion/src/g1_locomotion/tasks/velocity/mdp/curricula.py) 两个文件。配置文件用 `from ... import mdp as task_mdp` 引用它们，与官方的 `mdp` 区分开。要新增一个官方没有的奖励，就在 `mdp/rewards.py` 里写函数，再到 `rewards_cfg.py` 里加一项引用它。

文件之间还靠名字衔接，修改名字时要连带检查引用方：

- 场景中的机器人字段名 `robot`：动作、命令配置中的 `asset_name="robot"`，以及各项函数参数中的 `SceneEntityCfg("robot")`，都按这个名字找机器人；
- 命令项名 `base_velocity`：观测、奖励和课程按这个名字读取命令；
- 奖励项名 `track_linear`：速度课程按这个名字读取跟踪成绩；
- 观测组名 `policy`、`critic`：算法配置的 `obs_groups` 按这两个名字分配输入。

## 6. `scripts/` 与运行输出

### 6.1 训练与策略演示入口

第 3 章说过，`isaaclab train` 和 `isaaclab play` 可以直接训练和演示。本工程在 [scripts/](../../projects/g1_locomotion/scripts/) 中为它们各准备了一对入口：shell 脚本保存常用参数，Python 脚本调用官方入口。[train.sh](../../projects/g1_locomotion/scripts/train.sh) 全文如下：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 直接使用本工程 .venv 里的 Python（环境的建立见教程第 2、3 章），不需要先激活环境，从任何目录启动都可以。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 默认使用正式训练配置；末尾参数直接交给官方 CLI，可覆盖下面的选项。
exec "${PROJECT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --viz none \
    "$@"
```

脚本做三件事。第一，设置 GPU：没有预先设置 `CUDA_VISIBLE_DEVICES` 时默认用 7 号卡，进程内编号为 `cuda:0`；要换卡，就在命令前写 `CUDA_VISIBLE_DEVICES=6`。第二，设置 `OMNI_KIT_ACCEPT_EULA=yes`（接受 NVIDIA 软件许可）。第三，直接用本工程 `.venv` 里的 Python 运行 `train.py`，所以不需要先激活环境，从任何目录启动都可以，并带上一组默认选项：RSL-RL、本例任务 ID、4096 个环境、50000 轮、不开查看器。`"$@"` 把你在命令末尾追加的参数接在默认选项之后，同一选项出现两次时以后一次为准，所以追加的参数会覆盖默认值。例如短跑检查流程：

```bash
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke
```

[train.py](../../projects/g1_locomotion/scripts/train.py) 只有一个动作：

```python
if __name__ == "__main__":
    # 让官方日志归属工程；--checkpoint使用绝对路径。
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_train_cli())
```

官方训练入口 `isaaclab_rl.entrypoints.run_train_cli` 把日志写到当前工作目录下的 `logs/`。`os.chdir` 先把工作目录切到工程根目录 `projects/g1_locomotion/`，于是无论从哪里启动，日志都落在工程里。也因为工作目录变了，`--checkpoint` 要写绝对路径或 `latest`，相对路径会按工程根目录解释。

[play.sh](../../projects/g1_locomotion/scripts/play.sh) 和 [play.py](../../projects/g1_locomotion/scripts/play.py) 结构相同，调用的是官方策略演示入口 `run_play_cli`。`play.sh` 的默认选项是 `--checkpoint latest`（本任务最新的检查点）、`--num_envs 4`、`--viz viser`。

这两对脚本不另建环境、wrapper 或训练循环，环境构造和训练流程全部由官方入口完成。

### 6.2 检查与评估脚本

其余脚本承担资产检查和专项评估，这里只列职责：

| 脚本 | 职责 |
| --- | --- |
| [inspect_usd.py](../../projects/g1_locomotion/scripts/inspect_usd.py) | 直接读取 USD 模型中的刚体、关节名称和连接关系，不启动物理仿真 |
| [inspect_robot.py](../../projects/g1_locomotion/scripts/inspect_robot.py) | 加载 G1，改变一个关节（默认左膝）的目标角，读取 PD 控制下的实际运动；手动推进一个简单场景，不运行强化学习任务 |
| [check_model.py](../../projects/g1_locomotion/scripts/check_model.py) | 按 `manifest.json` 核对模型文件的大小和 SHA256，再读取 USD 结构，不启动仿真 |
| [evaluate.py](../../projects/g1_locomotion/scripts/evaluate.py) | 在相同任务和条件下，比较默认 PD、初始化网络和训练后网络三种模式（`--mode pd\|untrained\|trained`） |
| [evaluation_stats.py](../../projects/g1_locomotion/scripts/evaluation_stats.py) | 评估用的统计：让每个环境完成相同数量的完整回合，汇总速度误差、姿态和失败比例 |

[tests/](../../projects/g1_locomotion/tests/) 下是不启动仿真的单元测试，用标准库 `unittest` 编写，检查任务注册、关节名、自定义奖励与速度课程的数值，以及评估统计。

### 6.3 日志目录

训练输出写在工程内的 `logs/rsl_rl/<实验名>/` 下。实验名来自算法配置的 `experiment_name = "g1_velocity"`，每次运行再建一个以启动时间命名的子目录，用 `--run_name` 时把名字接在时间后面；`run_name` 是任意字符串，只用来区分运行。时间格式为 `年-月-日_时-分-秒`，例如 `2026-11-18_08-00-02`。下面是一次 `--run_name smoke` 运行的目录结构，检查点轮数等文件名随运行而不同：

```text
projects/g1_locomotion/logs/rsl_rl/g1_velocity/<启动时间>_smoke/
├── model_0.pt, model_2.pt          # 检查点：第 N 轮的网络和优化器状态
├── params/
│   ├── env.yaml                    # 本次运行实际使用的环境配置快照
│   └── agent.yaml                  # 本次运行实际使用的算法配置快照
├── run.json                        # 运行元数据，策略演示和续训查找检查点时使用
├── events.out.tfevents.*           # TensorBoard 训练曲线
├── git/                            # 代码仓库状态记录（本例为 IsaacLab.diff）
└── exported/                       # 策略演示时导出的网络：policy.pt（JIT）、policy.onnx 及其外部权重文件 policy.onnx.data
```

`params/` 记录的是命令行覆盖之后的最终配置，与源码里的默认值可能不同。迁移检查点时，要连同相邻的 `params/` 和 `run.json` 一起复制。`logs/` 已被工程的 `.gitignore` 排除，不进入版本库。

## 7. 练习

1. 不运行，回答：如果把 `env_cfg.py` 中的类名 `G1VelocityEnvCfg` 改成 `G1FlatVelocityEnvCfg`，还要改哪个文件的哪一行？只改类名、不改那一行时，`isaaclab list_envs --keyword G1Locomotion` 能否照常列出任务？`zero_agent` 呢？说明理由。
2. 下面四项修改分别去哪个文件，哪一项改完需要在工程目录里重新执行 `uv sync`？（a）推扰间隔从 5 s 改为 8 s；（b）策略网络隐藏层改为 `[256, 128]`；（c）在 `pyproject.toml` 中把入口名 `g1_locomotion` 改成 `g1_tasks`；（d）环境步长从 0.02 s 改为 0.01 s。
3. 执行 `bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --viz viser` 时，`--num_envs` 和 `--viz` 最终取什么值？为什么？日志写在哪个目录下？
4. 第 1.1 节的生成命令得到的任务 ID 是 `G1Locomotion-Velocity-G1`。要把它改成本例的 `G1Locomotion-Velocity-Flat-G1`，需要改哪个文件的哪一行？改完要不要重新同步环境？改动后 `list_envs` 的哪些列会变、哪些不变？
5. 假设要让同一个任务也能用 skrl 训练，需要新增什么文件、在注册代码里加什么？`G1VelocityEnvCfg` 需要改吗？

## 官方参考

- [Isaac Lab v3.0.0 模板生成器：创建自己的工程或任务](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/developer-tools/template_generator.html)
- [Isaac Lab v3.0.0 创建 Manager-based 强化学习环境](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/create_manager_rl_env.html)
- [Isaac Lab v3.0.0 任务工作流：Direct 与 Manager-based](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/task_workflows.html)
