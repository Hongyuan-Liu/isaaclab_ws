# 创建Manager-based工程

## 目标与预期效果

本章使用官方生成器创建Cartpole平衡工程，介绍工程安装、文件职责和任务配置。完成后，应能找到配置的修改位置，并运行任务。

示例工程名为`cartpole_project`，复用官方Cartpole模型。该模型由沿轨道平移的小车和一根可转动的杆组成，任务目标是控制小车推力，使杆保持直立。

## 工程怎样组织任务

一个机器人学习任务需要模型、环境配置和算法配置。模型描述机器人的几何、关节和物理属性；环境配置规定场景、控制方式和任务规则；算法配置设置网络结构和训练参数。训练得到的权重保存网络参数，供策略演示或续训使用，创建工程时还没有这些权重。

Manager-based通过配置组织任务：开发者选择功能、设置参数，由`ManagerBasedRLEnv`创建场景和管理器，执行动作处理、奖励计算、重置等操作。各项配置的职责在下文结合Cartpole说明。

本例选择External工程，即把代码放在Isaac Lab框架源码之外，便于独立维护。操作顺序为：生成工程 → 安装工程 → 查询任务 → 运行任务。

## 使用官方生成器

`isaaclab`是安装Isaac Lab后提供的官方命令，`--new`调用工程生成器，创建包声明、任务配置和运行脚本。`isaaclab --help`查看总帮助，`isaaclab --new --help`查看生成器选项。

下面的命令用于首次创建。已有`cartpole_project`时，跳过生成命令，直接安装和运行工程。

```bash
conda activate isaaclab-3.0
isaaclab --new --help
isaaclab --new --non_interactive --task_type external \
  --project_path topics/04_project_basics --name cartpole_project \
  --author "Isaac Lab Learner" --initial_content cartpole \
  --workflow manager-based:single-agent --rl_library rsl_rl --rl_algorithm ppo
```

这些参数决定工程创建在哪里、包含什么内容：

| 参数及本例取值 | 作用 |
| --- | --- |
| `--project_path topics/04_project_basics` | 指定存放工程的父目录 |
| `--name cartpole_project` | 指定工程名，生成器在父目录下创建同名目录 |
| `--task_type external` | 创建位于Isaac Lab框架源码之外的独立工程 |
| `--initial_content cartpole` | 用可运行的Cartpole任务填充工程 |
| `--workflow manager-based:single-agent` | 采用Manager-based工作流，创建单智能体任务 |
| `--rl_library rsl_rl` | 选择RSL-RL训练库 |
| `--rl_algorithm ppo` | 生成PPO算法配置 |
| `--non_interactive` | 直接使用命令中的参数，不逐项询问；缺少必填信息时会报错 |
| `--author "Isaac Lab Learner"` | 设置工程作者，写入包元数据 |

生成的工程位于`topics/04_project_basics/cartpole_project/`。此时文件已经创建，但工程还没有安装到Python环境中。

## 安装工程与认识目录

工程中的`pyproject.toml`声明项目名、构建工具、依赖和任务入口，`src/cartpole_project/`保存Python包代码。用pip将工程可编辑安装到已有Conda环境，使Python能导入这个包，官方命令能发现它提供的任务：

```bash
python -m pip install --no-deps -e topics/04_project_basics/cartpole_project
```

`-e`让Python直接使用工程源码，普通代码修改后无需重装；移动工程或修改包入口声明后需重新安装。`--no-deps`跳过运行依赖安装，适用于Isaac Lab及训练依赖已经配好的环境。pip仍会临时准备模板要求的`uv_build`构建工具。

模板中的`[tool.uv.sources]`是uv专用配置，pip不读取它。本例使用Conda中已安装的框架。

以下路径相对于`cartpole_project/`工程根目录。

| 文件/目录 | 职责与本例内容 |
| --- | --- |
| `src/cartpole_project/assets/` | 包内自有资产入口；本例复用官方`CARTPOLE_CFG`，无需复制模型 |
| `src/cartpole_project/tasks/balance/` | 平衡任务族；包含任务函数及不同机器人的配置 |
| `src/cartpole_project/tasks/balance/config/cartpole/env_cfg.py` | 场景及各项任务配置，组合成`BalanceEnvCfg` |
| `src/cartpole_project/tasks/balance/mdp/` | 复用官方任务函数，增加本任务需要的函数 |
| `src/cartpole_project/tasks/balance/config/cartpole/agents/rsl_rl_ppo_cfg.py` | PPO和网络配置；本例实验名为`cartpole_project` |
| `scripts/train.py`、`scripts/play.py` | 调用官方入口，并把日志工作目录设为本工程 |

这些目录按职责组织代码。框架通过配置和显式引用使用其中的内容，目录名本身不会触发运行。

## env_cfg.py怎样组织任务配置

`env_cfg.py`集中定义场景、动作、观测、事件、奖励、终止条件和仿真周期，最后由`BalanceEnvCfg`组合成完整的环境配置。

这些配置类使用Isaac Lab的`@configclass`装饰器。调用`BalanceEnvCfg()`得到的是配置对象；框架创建环境时，才会根据它创建场景和管理器。

### 场景配置：决定环境中放什么、怎样布置

`InteractiveSceneCfg`是Isaac Lab提供的场景配置基类，用于组织机器人、地面、灯光、传感器等对象，并设置并行环境的数量和间距。它保存的是创建场景所需的配置；运行时由场景类`InteractiveScene`读取配置，创建和管理这些对象。

“并行环境”表示同时运行多套相同任务。例如，Cartpole配置`num_envs=8`就会创建8套小车和杆，每套有自己的状态和回合进度，可以分别接收动作、结束和重置。

本工程定义`BalanceSceneCfg`，继承它提供的通用场景设置，再加入Cartpole所需的对象：

| 字段或设置 | 本例作用 |
| --- | --- |
| `ground` | 创建地面 |
| `robot` | 加载官方Cartpole机器人 |
| `dome_light` | 创建环境光源 |
| `num_envs=4096` | 默认创建4096个并行环境，运行时可用`--num_envs`覆盖 |
| `env_spacing=4.0` | 相邻环境原点间隔4 m |

其中，`robot`是机器人在场景中的名称。动作配置中的`asset_name="robot"`和`SceneEntityCfg("robot")`通过这个名称找到它。

场景按环境编号组织对象，例如前两个环境中的机器人路径为`/World/envs/env_0/Robot`、`/World/envs/env_1/Robot`。其中`Robot`是场景节点名，`{ENV_REGEX_NS}`是Isaac Lab用于匹配各环境路径的占位符。写成`{ENV_REGEX_NS}/Robot`，就能统一指定每个环境下的机器人，无需逐个写路径。

地面路径`/World/ground`和光照路径位于各环境之外，因此由所有环境共享。

### 各项配置怎样分工

| 配置类别 | 通用职责 | 当前Cartpole示例及意义 |
| --- | --- | --- |
| physics | 为物理后端声明参数及可选预设 | `BalancePhysicsCfg`提供多后端预设，`default`为PhysX；命令显式写`physics=isaacsim_physx`以展示选择机制 |
| scene | 定义对象及环境布局 | 默认4096个并行环境、原点间隔4 m；地面可见范围100×100 m，运行用`--num_envs 8`覆盖环境数 |
| actions | 定义输入维度、关节选择及变换 | `JointEffortActionCfg`只作用`slider_to_cart`，输入每环境1个标量，`scale=100`使原始1对应100 N的小车关节力 |
| observations | 定义组、顺序、处理与历史 | policy按声明顺序拼接相对默认关节位置与速度，每项2维，合计4维；位置含m和rad，速度含m/s和rad/s；关闭观测噪声 |
| events | 定义按时机执行的状态或属性操作 | 当前只有reset事件：小车位置均匀偏移[-1,1] m、速度[-0.5,0.5] m/s；杆角/角速度均匀偏移[-π/4,π/4] rad、rad/s。按重置环境、所选关节独立采样，加到默认值上；不是每步扰动 |
| rewards | 把任务目标写成可计算评分 | 存活项权重+1、失败项-2、杆角平方项-1、小车绝对速度项-0.01、杆绝对角速度项-0.005；RewardManager将各函数结果乘权重及环境步时长后求和 |
| terminations | 区分失败与截断，控制重置 | 小车超出[-3,3] m为失败；达到5 s为时间截断，`time_out=True`明确标识截断 |
| commands | 定义目标采样与重采样 | 本例目标固定为杆角0，未配置命令项 |
| curriculum | 根据进展改变难度 | 本例未配置课程项 |

### __post_init__()：补充配置初始化

`__post_init__()`是配置对象的初始化后处理方法。调用`BalanceEnvCfg()`时，框架先设置各字段，再自动调用它，完成仿真周期、回合时长等设置。无需手动调用，也不会在每个仿真步执行。

本例在这里设置：

| 设置 | 作用 |
| --- | --- |
| `sim.dt = 1 / 120` | 每个物理步推进1/120秒仿真时间 |
| `decimation = 2` | 每次环境步执行2个物理步，即每1/60秒接收一次新动作 |
| `episode_length_s = 5` | 每回合最多5秒，对应300个环境步 |
| `sim.render_interval = decimation` | 每2个物理步更新一次渲染 |
| `sim.physics = BalancePhysicsCfg()` | 设置可选物理后端及默认选择 |
| `sim.default_visualizer_cfg` | 设置查看器的默认相机位置 |

把相互关联的设置放在这里，便于统一调整。例如，渲染间隔直接使用`decimation`的值，保持两者一致。

### joint_pos_target_l2()：计算关节角与目标角的平方误差

`joint_pos_target_l2()`是本工程在`tasks/balance/mdp/rewards.py`中定义的函数，用于衡量所选关节偏离目标角度的程度。参数`env`提供当前环境，`asset_cfg`选择机器人和关节，`target`指定目标角度（rad）。函数先将当前角度换算到[-π, π]范围，再计算与目标角的差，平方后按关节求和。每个并行环境返回一个数，结果形状为`(N,)`，N为环境数。

本例的奖励配置选择杆关节`cart_to_pole`，设目标角`target=0.0` rad，即杆直立的位置。函数返回的就是杆角偏差的平方：偏差为0.1 rad时返回0.01 rad²，偏差为0时返回0。

函数返回非负误差，奖励配置用`weight=-1.0`将它变成惩罚；RewardManager再乘环境步时长，计入每步总奖励。因此，杆偏离直立位置越远，这项奖励越低，促使策略学习保持杆直立。该函数只计算评分，不直接控制关节。

配置中的`mdp`汇集这些任务函数。除本工程实现的函数外，也通过`mdp/__init__.py`导入官方函数供配置使用。

## 安装、注册与运行的关系

1. **安装工程**：将工程接入当前Python环境，让官方命令能够发现它提供的任务。安装本身不会启动仿真。
2. **注册任务**：为任务指定ID，并关联环境类、环境配置和算法配置。本例模板已在`tasks/balance/config/cartpole/__init__.py`中注册`CartpoleProject-Balance-Cartpole`，使用时保留即可。
3. **运行任务**：通过`--task CartpoleProject-Balance-Cartpole`选择任务，框架读取配置并创建环境。训练会更新策略；策略演示则加载已有权重，根据当前观测计算动作。

修改场景或任务规则，主要改`env_cfg.py`及其引用的函数；修改PPO和网络参数，改`agents/rsl_rl_ppo_cfg.py`。使用现有任务时无需修改注册文件。

## 运行与判断结果

工程安装完成后，先查询任务，再运行仿真，检查安装、注册和配置是否生效。以下命令在工作区根目录执行。

### 1. 确认任务已被发现

`isaaclab list_envs`列出可用任务，`--keyword`按任务ID中的文字筛选：

```bash
isaaclab list_envs --keyword CartpoleProject
```

列表中应出现`CartpoleProject-Balance-Cartpole`。这说明工程安装和任务注册已生效。

### 2. 不给小车施力，检查仿真能否运行

`zero_agent`是官方提供的**零动作运行命令**，每一步都向环境输入0，无需训练或准备权重。本例动作控制小车推力，输入0对应0 N；仿真仍会计算重力和物体运动，因此杆可能倒下。

下面用它检查模型加载和环境步进：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
isaaclab zero_agent --task CartpoleProject-Balance-Cartpole \
  --num_envs 8 --max_steps 120 --device cuda:0 \
  --viz none physics=isaacsim_physx
```

命令中的设置如下：

| 设置 | 含义 |
| --- | --- |
| `OMNI_KIT_ACCEPT_EULA=yes` | 接受NVIDIA软件许可，允许无交互启动 |
| `CUDA_VISIBLE_DEVICES=7`、`--device cuda:0` | 使用物理GPU7；它在本进程内编号为0 |
| `--task` | 选择刚才发现的Cartpole任务 |
| `--num_envs 8` | 创建8个并行环境 |
| `--max_steps 120` | 运行120个环境步，本例推进2秒仿真时间 |
| `--viz none` | 关闭查看器 |
| `physics=isaacsim_physx` | 选择Isaac Sim的PhysX物理后端 |

正常启动后，终端会输出观测空间和动作空间：每个环境有4个观测量、1个动作量。程序运行120个环境步后自动退出，全程不打开显示窗口。若没有导致程序终止的错误，就说明任务能够运行；这项检查不评估平衡能力。

## 练习与完成标准

1. 把运行命令中的`--num_envs 8`改成4。指出被覆盖的配置字段，以及观测和动作第一维怎样变化。
2. 将动作对应的目标力从“输入1对应100 N”改为“输入1对应50 N”，指出应修改的配置。
3. 说明安装工程、注册任务和运行任务分别完成什么；修改场景与PPO参数时，各应修改哪个文件？

能完成工程安装、用官方命令发现任务、运行模板，并找到各项配置的修改位置，即达到本章目标。

## 官方参考资料

- [Isaac Lab v3.0.0官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)：工程生成器、环境类、任务加载及训练入口。
