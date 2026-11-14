# 创建 Manager-based 工程：一堆文件怎样变成按 ID 运行的任务

前三章都在工程外面操作：装好环境，用任务 ID 从列表里找到 `G1Locomotion-Velocity-Flat-G1`，再让它以零动作跑起来。任务 ID 背后到底是什么？一堆 Python 文件放在框架源码之外，凭什么能被官方命令发现、按名字调用？

本章打开 `projects/g1_locomotion/`，回答两个问题：一个外部工程怎样变成可以按 ID 运行的任务；开发时要改什么，分别去哪个文件改。先看骨架从哪来——官方生成器提供了 External 工程的标准布局，这是第 1 节。第 2 节读 `pyproject.toml`，它声明这是一个可安装的包，并登记框架发现任务的入口。第 3 节跟着入口找到 `gym.register` 注册声明，看清任务 ID 怎样和环境类、环境配置、算法配置挂上钩。第 4 节读环境配置类 `G1VelocityEnvCfg`，看它怎样用八个字段组合出完整任务。第 5 节把组合关系整理成一张职责地图。第 6 节看 `scripts/` 的两级入口和训练日志落在何处。概念讲解为主，只在最后用一条命令确认骨架完整。

本章只读和摘录工程代码，不修改任何工程文件。命令从工作区根目录执行，先激活环境：

```bash
conda activate isaaclab-3.0
```

下文的工程路径除目录树外都省略前缀 `projects/g1_locomotion/`，从工程根目录写起。

## 1. 骨架从哪来：官方生成器

先交代出处。`isaaclab --new` 是 `isaaclab` 命令的顶层选项（第 3 章的命令表里出现过），调用官方模板生成器，在框架源码之外或之内创建工程骨架；它只创建文件，不安装、不注册、不运行仿真。生成这种骨架的命令形式是：

```bash
isaaclab --new --non_interactive --task_type external \
  --project_path projects --name my_project \
  --author "作者名" --initial_content blank \
  --workflow manager-based:single-agent --rl_library rsl_rl --rl_algorithm ppo
```

各选项决定骨架创建在哪里、包含什么：

| 参数及本例取值 | 作用 |
| --- | --- |
| `--task_type external` | 创建独立于 Isaac Lab 源码的外部工程；另一选择 `internal` 是往框架源码里加任务 |
| `--project_path projects` | 存放工程的父目录 |
| `--name my_project` | 工程名；生成器在父目录下创建同名目录，它同时是包名和 `src/` 下的 Python 包名 |
| `--author "作者名"` | 作者名，写入包元数据；可重复给出多位作者 |
| `--initial_content blank` | 初始内容：`blank` 只有骨架、`cartpole` 填入可运行的 Cartpole 示例、`stubbed` 是留空的同款结构 |
| `--workflow manager-based:single-agent` | 工作流选 Manager-based，任务形态选单智能体 |
| `--rl_library rsl_rl` | 生成 RSL-RL 库的算法配置入口 |
| `--rl_algorithm ppo` | 算法选 PPO |
| `--non_interactive` | 直接使用命令行参数，不逐项问答；缺少必填信息时报错 |

按本地 v3.0.0 的模板源码，External 骨架生成这些内容：工程根目录的 `pyproject.toml`、`README.md`、`LICENSE` 和 `.gitignore` 等开发配套；`src/<工程名>/` 下的包入口、`tasks/<任务族>/`（内含 `mdp/` 任务函数目录和 `config/<机器人>/` 配置目录，后者又含环境配置与 `agents/` 算法配置）、`assets/`（含 `data/`，放工程自有 USD 模型）；`scripts/` 只放一个转发 `list_envs` 的示例脚本；`tests/` 放注册测试。`src` 布局指包代码不在工程根，而在 `src/<包名>/` 里。

`g1_locomotion` 的骨架就是这种 External、`src` 布局的模板产物：工程名、包名与 `src/` 下的 Python 包名都叫 `g1_locomotion`，任务族是 `tasks/velocity/`，机器人配置目录是 `config/g1/`。在此之上按本任务做了替换和取舍：配置内容换成 G1 速度跟踪任务，USD 模型放进 `assets/data/g1_29dof/` 作为普通 Git 二进制保存（模板默认建议用 Git LFS，本工作区未启用）；`scripts/` 里模板的转发脚本没有保留，换成调用官方训练入口的自有脚本（第 6 节）。Cartpole 只是生成器提供的一种填充示例，本工作区不为它保留工程。本章不需要你生成新工程，命令和参数表用来说明骨架的选择项。

## 2. pyproject.toml：声明一个可安装的包

生成器留下的 `pyproject.toml` 是包的声明文件，pip 和构建工具从这里读取“这是个什么包、叫什么名字、依赖什么、对外提供什么入口”。本工程声明的核心部分如下（摘自 `projects/g1_locomotion/pyproject.toml`，省略了可选依赖等后续段落）：

```toml
[build-system]
requires = ["uv_build>=0.12.6,<0.13"]
build-backend = "uv_build"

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
    "isaaclab-dev",
]

[project.entry-points."isaaclab.tasks"]
g1_locomotion = "g1_locomotion.tasks"
```

各段先看职责。`[build-system]` 告诉安装工具用哪个构建后端把源码变成可导入的包；模板默认用 `uv_build`，pip 安装时会按声明临时准备这个构建工具。`[project]` 是包元数据：`name` 是 pip 安装的包名，也对应 `src/` 下的包目录名；`version`、`description`、`authors`、`license` 是发布信息；`requires-python` 限定解释器版本，与本工作区 Conda 环境里的 Python 3.12 一致；`dependencies` 声明运行依赖 `isaaclab-dev`——前一章已经解释过，安装本工程必须加 `--no-deps` 跳过依赖解析，因为整套 Isaac Lab 依赖已经在环境里装好并验证过版本组合。

最关键的是最后一段。`[project.entry-points."isaaclab.tasks"]` 是 Isaac Lab 约定的任务入口组：等号左边的 `g1_locomotion` 是入口名，右边的 `"g1_locomotion.tasks"` 是一个 Python 模块路径。可编辑安装之后，框架正是通过这个声明找到并导入 `g1_locomotion.tasks` 模块。第 3 章见过它的另一个用途：在工程目录下运行 `isaaclab list_envs` 时只列本工程的任务，判断依据就是当前目录（或其上级）的 `pyproject.toml` 是否声明了 `isaaclab.tasks` 入口。

文件里还有两段 `uv` 专用配置值得认识。`[tool.uv.sources]` 为 `uv` 工具登记 Isaac Lab 源码目录的相对路径；`[tool.uv.build-backend]` 的 `module-name = "g1_locomotion"` 告诉构建后端到 `src/g1_locomotion/` 找包代码。这些都是 `uv` 工作流的配置，pip 不读取它们；本工作区沿用 Conda 加 pip 的安装方式，所以安装命令仍然是前一章那条：

```bash
python -m pip install --no-deps -e projects/g1_locomotion
```

`-e` 可编辑安装意味着普通源码修改（改配置、改函数）立即生效，无需重装；重新执行安装的时机只有两种——移动了工程目录，或修改了包元数据（例如 `[project.entry-points]` 的声明）。工程当前已安装，日常运行只需激活环境。

## 3. 注册：把任务 ID 和三个入口连起来

包能被导入了，任务 ID 从哪里来？答案在注册声明里。它放在 `src/g1_locomotion/tasks/velocity/config/g1/__init__.py`，是完整文件（不含版权头）：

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

`gym.register` 来自 Gymnasium——Isaac Lab 采用的 Gym 接口库，任务注册表由它维护。`id` 是全局唯一的任务 ID，运行命令的 `--task` 用的就是它；名称按“工程-任务族-地形-机器人”分段（`G1Locomotion`、`Velocity`、`Flat`、`G1`），从 ID 就能看出内容，这是命名习惯而不是框架要求。

剩下的声明是三个字符串入口，格式统一为“模块路径:类名”，注册时只登记字符串，不导入任何配置：

- `entry_point` 指向框架提供的通用环境类 `isaaclab.envs:ManagerBasedRLEnv`。工程自己不写环境类，这正是 Manager-based 工作流（第 3 章对照过）的注册特征：环境的行为由配置决定，配置才属于本工程。
- `env_cfg_entry_point` 展开后是 `g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg`，指向工程的环境配置类。代码里的 `f"{__name__}"` 取当前模块名，注册文件已经位于包内深处，用模块名拼路径可以少写前缀、避免写死。
- `rsl_rl_cfg_entry_point` 指向同一目录下 `agents/rsl_rl_ppo_cfg.py` 里的 `G1PPORunnerCfg`，为 RSL-RL 学习库提供算法配置。任务可以同时为多个学习库登记各自的算法配置入口，`list_envs` 的 `RL Libraries` 列显示的就是这一项；本工程只接 RSL-RL。

`disable_env_checker=True` 关闭 Gymnasium 注册时默认开启的环境检查器；本任务由框架的官方入口创建和运行，不依赖这项检查。

注册代码为什么放在 `config/g1/__init__.py`、又怎样被执行？`pyproject.toml` 的任务入口指向模块 `g1_locomotion.tasks`；这个包的 `__init__.py` 借助官方提供的 `import_packages` 辅助函数递归导入各级子包，导入进行到 `config/g1/__init__.py` 时，注册代码执行，任务进入注册表。所以“安装 + 导入”生效后任务才可被发现，目录名本身只是组织约定。工程要支持另一台机器人，做法就是在 `config/` 下新建兄弟目录、放入自己的配置和注册声明；要用另一个已注册任务，换 `--task` 的 ID 即可。

## 4. G1VelocityEnvCfg：八个字段组合出完整环境

`env_cfg_entry_point` 指向的 `env_cfg.py` 是任务的组合中心。官方基类 `ManagerBasedRLEnvCfg` 规定了环境配置必须有哪些字段，本工程用八个文件各自定义一项职责，再由 `G1VelocityEnvCfg` 组合（摘自 `src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py`，省略了导入和两个方法）：

```python
@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    # scene：配置环境数量、机器人、地形、传感器和灯光；FlatSceneCfg由本工程scene_cfg.py定义。
    # num_envs=4096表示并行运行4096个环境，每个环境有一台G1。
    # env_spacing是规则网格布局的原点间距(m)；本例使用生成地形，实际原点由地形块位置决定，不保证相隔2.5 m。
    scene: FlatSceneCfg = FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()              # 目标：生成前后、侧向和转向目标速度。
    actions: ActionsCfg = ActionsCfg()                 # 控制：将策略输出缩放、加默认角度偏置，得到关节目标角度。
    observations: ObservationsCfg = ObservationsCfg()  # 输入：配置策略网络与价值网络读取哪些数据及如何处理。
    rewards: RewardsCfg = RewardsCfg()                 # 评价：配置奖励函数、参数和权重。
    terminations: TerminationsCfg = TerminationsCfg()  # 结束：配置超时、根部过低、倾斜过大的回合结束条件。
    events: EventsCfg = EventsCfg()                    # 事件：配置启动随机化、回合重置和定时推扰。
    curriculum: CurriculumCfg = CurriculumCfg()        # 课程：配置地形等级和目标速度范围如何随训练表现调整。
```

先分清配置与运行对象：`@configclass` 装饰的类声明的是各字段的默认配置；调用 `G1VelocityEnvCfg()` 得到配置对象；运行命令按注册入口加载这个类、创建配置对象，之后才由框架据此创建场景和各管理器。写配置不等于创建了机器人或启动了仿真。字段名 `scene`、`commands` 等八个名字由基类规定，框架按字段名读取；字段的内容是本工程的选择，一项职责对应一个文件：

| 字段 | 职责 | 定义文件 | 本工程内容 |
| --- | --- | --- | --- |
| `scene` | 环境里有什么、怎么布置 | `scene_cfg.py` | 平面地形、G1、高度射线与接触传感器、灯光，默认 4096 个并行环境 |
| `commands` | 给机器人的目标怎样产生 | `commands_cfg.py` | 前后、侧向、转向目标速度的均匀采样范围与重采样周期 |
| `actions` | 输入动作怎样变成控制目标 | `actions_cfg.py` | 29 维动作各乘 0.25、加默认关节角偏置，得到关节位置目标 |
| `observations` | 策略和价值网络读什么 | `observations_cfg.py` | `policy` 与 `critic` 两组观测，含噪声与五帧历史 |
| `rewards` | 一步行为怎样评分 | `rewards_cfg.py` | 跟踪、存活、步态、能耗等 19 项奖励及权重 |
| `terminations` | 回合何时结束 | `terminations_cfg.py` | 超时截断、根部高度过低、倾斜过大 |
| `events` | 指定时机执行的操作 | `events_cfg.py` | 启动物理随机化、重置初态采样、定时推扰 |
| `curriculum` | 难度怎样变化 | `curriculum_cfg.py` | 地形等级课程与目标速度范围课程 |

类里省略的 `__post_init__()` 是配置对象创建后自动执行的收尾方法，设置各模块共用的参数：随机种子、物理步长 0.005 秒、每环境步 4 个物理步、回合上限 20 秒。种子和步长正是零动作运行开始时打印的那几行信息，可见打印的运行参数就来自这份配置。把跨模块的设置集中在一处，避免八个文件互相引用。

算法配置不在其中。`agents/rsl_rl_ppo_cfg.py` 定义的 `G1PPORunnerCfg` 继承 RSL-RL 的 `RslRlOnPolicyRunnerCfg`，管的是网络结构、PPO 参数、每轮采样步数和保存安排；它不参与环境步的计算，环境配置里也没有它的字段。两边通过注册声明里的 `rsl_rl_cfg_entry_point` 关联，各自独立修改互不影响：调奖励不用动算法配置，调学习率不用动环境规则。

## 5. 职责地图：要改什么，去哪个文件

把前几节的关系压成一张地图。工程实际结构如下（路径从工程根写起，省略各 `__init__.py`）：

```text
projects/g1_locomotion/
├── pyproject.toml                      # 包声明与任务入口
├── scripts/                            # 运行入口与检查脚本
│   ├── train.sh / train.py             # 训练：shell 与 Python 两级入口
│   ├── play.sh / play.py               # 策略演示：同上
│   ├── inspect_usd.py / inspect_robot.py    # 资产检查
│   └── evaluate.py / evaluation_stats.py / check_model.py    # 专项评估与核对
├── src/g1_locomotion/
│   ├── assets/
│   │   ├── g1.py                       # G1 资产配置
│   │   └── data/g1_29dof/              # USD 模型与来源记录
│   └── tasks/velocity/
│       ├── mdp/                        # 本工程自定义任务函数
│       │   ├── rewards.py
│       │   └── curricula.py
│       └── config/g1/
│           ├── __init__.py             # 任务注册
│           ├── env_cfg.py              # 组合与仿真节奏
│           ├── scene_cfg.py
│           ├── commands_cfg.py
│           ├── actions_cfg.py
│           ├── observations_cfg.py
│           ├── rewards_cfg.py
│           ├── terminations_cfg.py
│           ├── events_cfg.py
│           ├── curriculum_cfg.py
│           └── agents/rsl_rl_ppo_cfg.py    # PPO 与网络
└── tests/                              # 注册与核心逻辑测试
```

开发时的定位表：

| 要改什么 | 去哪里 | 当前实现要点 |
| --- | --- | --- |
| 机器人模型、关节顺序、PD 增益、初始姿态 | `src/g1_locomotion/assets/g1.py` | 29 关节名、脚部刚体名、USD 路径与执行器参数；模型文件在 `assets/data/g1_29dof/` |
| 场景：地形、传感器、灯光、并行环境数 | `tasks/velocity/config/g1/scene_cfg.py` | 平面地形、高度射线与接触传感器；`num_envs` 可被命令行覆盖 |
| 目标：速度命令范围与重采样 | `commands_cfg.py` | 继承官方 `UniformVelocityCommandCfg`，增加范围上限 `limit_ranges` |
| 控制：动作缩放、偏置、关节选择 | `actions_cfg.py` | `JointPositionActionCfg`，`scale=0.25`，偏置取默认关节角 |
| 输入：观测项、噪声、历史 | `observations_cfg.py` | policy、critic 两组观测的处理顺序与五帧历史 |
| 评分：奖励项、参数、权重 | `rewards_cfg.py` | 19 项 `RewardTermCfg`，函数多数来自官方，少数自定义 |
| 结束：终止条件与阈值 | `terminations_cfg.py` | 超时、根部高度、倾斜角三项 |
| 随机化：初态、物理参数、推扰 | `events_cfg.py` | startup、reset、interval 三种时机的事件项 |
| 难度：课程规则 | `curriculum_cfg.py` | 地形等级与线速度范围两项课程 |
| 算法：网络结构、PPO 参数、采样安排 | `agents/rsl_rl_ppo_cfg.py` | `G1PPORunnerCfg`，与环境配置相互独立 |
| 仿真节奏与回合时长 | `env_cfg.py` 的 `__post_init__` | 物理步长、decimation、回合秒数、种子 |
| 官方没有的任务函数 | `tasks/velocity/mdp/` | 只放必要的自定义实现 |
| 支持新机器人 | `config/` 下新建目录 | 各自的配置文件与注册声明 |

关于 `mdp/` 再说一句。配置项里的 `func` 需要指向具体的函数，能用官方实现就用官方的：多数观测、动作、终止、事件函数直接来自 `isaaclab.envs.mdp`，少数奖励来自官方速度任务家族 `isaaclab_tasks.core.velocity.mdp`。官方没有的才自己写，供配置选择的自定义函数本工程只有四个——`rewards.py` 里的 `gait_contact`（步态接触评分）、`swing_clearance`（抬脚评分）、`joint_power`（功率惩罚），以及 `curricula.py` 里的 `lin_vel_cmd_levels`（速度范围课程）；同文件里另有几个不进配置的纯辅助函数。它们是纯计算函数，由对应的配置文件选择并传参。

## 6. scripts/：两级入口和日志去处

配置在包里，运行入口在 `scripts/`。训练和策略演示（加载已保存的策略，每个环境步根据当前观测实时计算动作并运行仿真）各有一对入口，以训练为例（摘自 `scripts/train.sh` 与 `scripts/train.py`，两者都是完整文件）：

```bash
#!/usr/bin/env bash
set -euo pipefail

# 运行本脚本前先激活 isaaclab-3.0 环境；本脚本只定位入口，不负责激活环境。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 默认使用正式训练配置；末尾参数直接交给官方 CLI，可覆盖下面的选项。
exec python "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --viz none \
    "$@"
```

```python
"""官方训练入口：按任务配置创建环境与算法，采样并更新策略；通过--task选择任务。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_train_cli

if __name__ == "__main__":
    # 让官方日志归属工程；--checkpoint使用绝对路径。
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_train_cli())
```

两级各管一段。shell 层负责环境准备：按脚本自身位置定位入口（从任何目录运行都有效）、默认选物理 GPU 7（进程内编号为 `cuda:0`）、设置 `OMNI_KIT_ACCEPT_EULA=yes` 接受 NVIDIA 软件许可，并给出常用默认参数；追加在末尾的参数直接转交官方命令行，覆盖同名默认值，例如 `--num_envs 32` 就不再用 4096。Python 层只做两件事：把工作目录切到工程根，让日志落在工程内、`--checkpoint` 可以用绝对路径；然后调用官方训练入口 `run_train_cli`——创建环境、采样、更新策略的完整流程由官方入口执行，本工程不另写训练循环。`play.sh` 与 `play.py` 结构相同，调用官方 `run_play_cli`，默认加载本任务最新检查点、开 4 个并行环境并启用 Viser 浏览器查看。

`scripts/` 里其余脚本不是训练入口，而是本工程的检查与评估工具：

| 脚本 | 职责 |
| --- | --- |
| `inspect_usd.py` | 直接读取 USD 中的刚体、关节名称与连接关系，不启动仿真 |
| `inspect_robot.py` | 固定基座加载 G1，改变一个关节的目标角，读取 PD 控制下的实际响应；自带简单场景与物理循环，不运行强化学习任务 |
| `evaluate.py` | 在相同速度任务与条件下比较默认 PD、初始网络、训练后网络三种控制来源 |
| `evaluation_stats.py` | 评估的统计口径：每个环境完成相同数量的完整回合，汇总速度误差、姿态与失败比例 |
| `check_model.py` | 按清单核对模型文件的大小和哈希，再读取 USD 结构；不启动仿真 |

训练输出统一落在工程内的日志目录：

```text
projects/g1_locomotion/logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/
├── model_数字.pt       # 训练检查点
├── params/            # 环境和算法配置快照
├── run.json           # 运行元数据，供检查点发现等流程使用
├── events.out.tfevents.*  # TensorBoard 日志
├── exported/          # 策略演示时导出的 JIT/ONNX 网络
└── videos/
    ├── train/         # 训练录制的 MP4
    └── play/          # 策略演示录制的 MP4
```

目录名由实验名 `g1_velocity`、时间戳和可选的运行名组成，`--run_name` 用于区分实验。`params/` 与 `run.json` 记录本次运行实际使用的配置，检查点迁移时要连同它们一起复制。日志、权重、视频和导出网络都被 `.gitignore` 排除，不入版本库。

最后确认一次骨架链路。目的：验证工程从包声明、注册到配置组合的整条静态链路在当前环境里完整可用。从工作区根目录运行：

```bash
isaaclab list_envs --keyword G1Locomotion
```

预期输出仍是那张带边框的五列表，其中 `G1Locomotion-Velocity-Flat-G1` 占一行：`Entry Point` 指向框架环境类，`Config` 指向 `G1VelocityEnvCfg`，`RL Libraries` 含 `rsl_rl`——与第 3 节的注册声明逐项对应。任务出现在列表中，说明安装、入口声明和注册都生效。再结合可编辑安装的性质：修改第 5 节表里的任何配置文件后，直接重跑命令即可看到新行为，无需重新安装；只有动了 `pyproject.toml` 的元数据才需要重装。

## 7. 练习

1. 指出 `pyproject.toml` 中哪一行决定“官方命令能发现本工程注册的任务”。如果把整个工程目录移动到别处，之后必须重做哪些操作？普通源码修改呢？
2. 注册声明里 `entry_point`、`env_cfg_entry_point`、`rsl_rl_cfg_entry_point` 三个字符串分别指向谁？要为另一台机器人添加一个同类任务，需要新建哪些文件？
3. 把动作缩放从 0.25 改成 0.5、把回合上限从 20 秒改成 30 秒、把 PPO 每轮每个环境的采样步数改掉，分别应修改哪个文件？改完是否需要重装工程？
4. 说明 `train.py` 里 `os.chdir` 到工程根的原因。若去掉这一行，训练日志目录会出现在哪里？

参考要点：第 1 题 `g1_locomotion = "g1_locomotion.tasks"` 一行；移动目录或改包元数据后重装（带 `--no-deps -e`），普通修改即时生效；第 2 题分别指向框架环境类、本工程环境配置类、RSL-RL 算法配置类，新机器人需要在 `config/` 下新建目录并放入配置与注册；第 3 题依次是 `actions_cfg.py`、`env_cfg.py` 的 `__post_init__`、`agents/rsl_rl_ppo_cfg.py`，都不需要重装；第 4 题让日志与检查点落在工程内，去掉后落在启动命令时所在的目录。

## 8. 完成标准

- 能按顺序说清生成器、`pyproject.toml`、安装、注册、运行各自完成什么，以及“生成器只创建文件、安装让包可导入、注册随导入执行、命令才启动仿真”的先后关系。
- 能解释任务入口组声明与注册声明的对应：三个字符串入口分别指向环境类、环境配置类和算法配置类，注册只登记入口。
- 能列出 `G1VelocityEnvCfg` 八个字段的职责和对应的配置文件，并说明算法配置为什么独立在外。
- 拿到“改模型、场景、目标、控制、输入、评分、结束、随机化、难度、算法”任一需求，能直接定位到文件；能说明 `mdp/` 只放必要的自定义函数。
- 能说清 train/play 的 shell 与 Python 两级入口各自做什么、官方入口承担什么，并描述日志目录的结构。

## 9. 官方参考资料

| 官方资料 | 适合查阅的内容 |
| --- | --- |
| [Isaac Lab v3.0.0 模板生成器说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/developer-tools/template_generator.html) | External/Internal 的选择、初始内容与工作流选项、生成结果的说明 |
| [Isaac Lab v3.0.0 官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0) | 模板生成器实现、`pyproject.toml` 模板与任务入口约定的原文 |
