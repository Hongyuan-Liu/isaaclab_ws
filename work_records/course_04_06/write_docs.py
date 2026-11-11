from pathlib import Path
ROOT = Path('/mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/topics')
def write(topic,name,text):
    path=ROOT/topic/'docs'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text)

write('04_project_basics','创建ManagerBased工程.md','''# 创建Manager-based工程

## 目标与预期效果

本章建立一个独立的Cartpole平衡任务，理解“生成文件、安装包、发现任务、创建环境、运行算法”是五件事。验收目标是能追踪任务ID怎样到达环境配置，并知道接入G1时分别修改哪些职责。本章保留官方生成器的可运行模板，不要求现在设计完整G1任务。

工程是[cartpole_project](../cartpole_project/README.md)。模板机器人为官方Cartpole：一个沿轨道平移的小车和一根转动的杆。算法输出小车推力，使杆保持向上。模型来自官方资产配置，工程没有自行编造质量或惯量。

## 概念、职责与实现思路

Isaac Gym中常见的创建仿真、加载资产、设置初态、施加控制、计算奖励和重置，在Manager-based中分成声明与执行两层。配置描述对象和规则；`ManagerBasedRLEnv`创建场景及管理器，持有环境步循环。配置文件不是正在运行的环境，也不是策略网络。

| 对象 | 声明什么 | 谁读取或执行 |
| --- | --- | --- |
| USD模型与资产配置 | 几何、关节、物理属性及Python覆盖值 | 场景通过资产配置构造Articulation |
| scene | 机器人、地面、光照、传感器、副本数和原点 | InteractiveScene |
| actions | 算法输出怎样变成控制目标 | ActionManager处理并写入目标 |
| observations | 哪些数据作为策略输入、如何处理 | ObservationManager |
| events | startup、reset、interval等时机的状态/属性操作 | EventManager |
| rewards | 每步评分项及权重 | RewardManager |
| terminations | 失败条件和时间截断 | TerminationManager |
| commands、curriculum | 任务目标的采样、难度如何更新 | 对应管理器；模板未增加有效项 |
| agents | 算法、网络、采样和优化参数 | 官方训练入口选择的算法后端 |
| 权重文件 | 网络训练所得数值 | play或续训读取；生成工程不会产生权重 |

本章按“生成External工程 → 可编辑安装 → 加载注册 → 运行模板”实现。External表示代码位于官方框架仓库之外，便于独立维护；它不是新的物理后端。Manager-based表示任务逻辑由管理器组合；Direct则由环境类实现相应方法。手动仿真循环不自动成为Direct强化学习环境。

## 使用官方生成器

`isaaclab`是本地官方包安装到Conda环境的命令。`isaaclab --help`查看总帮助，`isaaclab --new --help`查看生成器选项。`--new`转入`IsaacLab/tools/template/cli.py`，生成文件，不安装依赖，也不运行物理。本工作区已经生成下述工程，**阅读已有代码时不要再覆盖生成**；以下命令记录首次创建的完整做法。

```bash
conda activate isaaclab-3.0
isaaclab --new --help
isaaclab --new --non_interactive --task_type external --project_path topics/04_project_basics --name cartpole_project --author "Isaac Lab Learner" --initial_content cartpole --workflow manager-based:single-agent --rl_library rsl_rl --rl_algorithm ppo
```

`--project_path`是父目录，生成器再追加`--name`，不是把文件直接放在专题根。`--non_interactive`使参数成为完整输入；缺少必填参数会报错。`--task_type external`选择独立工程；`--initial_content cartpole`选择可运行样例；`--workflow manager-based:single-agent`选择单智能体管理器任务；`rsl_rl/ppo`选择算法配置模板。省略工作流/算法时生成器也有默认值，本例显式写出以便复现。作者写入包元数据，不影响仿真。

生成器会初始化独立Git仓库。本工作区由根仓库统一管理，交付工程已移除刚生成的嵌套`.git`；不要在使用时删除根仓库或官方子模块的`.git`。

## 可编辑安装与目录角色

[pyproject.toml](../cartpole_project/pyproject.toml)是Python工程元数据：项目名、构建后端、依赖与插件入口。`src/cartpole_project`才是Python包；工程目录与包名相同是本课程约定，不是框架按目录猜测任务。官方生成器提供`uv_build`构建后端，本例沿用已有Conda，使用pip接入工程。

```bash
python -m pip install --no-deps --no-build-isolation -e topics/04_project_basics/cartpole_project
```

`-e`让导入指向当前源码，修改Python通常不必重装；项目移动或入口元数据变化后重新安装。`--no-deps`保留已有Isaac Lab/Isaac Sim依赖，`--no-build-isolation`使用当前环境已有构建后端。若提示缺少构建后端，应核对现有环境，不移除这两个参数去升级整套仿真依赖。安装不会自动创建环境、运行训练或下载权重。

| 文件/目录 | 本例内容与增加自有任务的位置 |
| --- | --- |
| [assets/](../cartpole_project/src/cartpole_project/assets/) | 包内自有资产入口；本章复用官方`CARTPOLE_CFG`，因此无需再复制一份模型 |
| [tasks/balance/](../cartpole_project/src/cartpole_project/tasks/balance/) | 平衡任务族；换机器人仍可保留“平衡”这一任务职责 |
| [config/cartpole/env_cfg.py](../cartpole_project/src/cartpole_project/tasks/balance/config/cartpole/env_cfg.py) | 此机器人的场景及各项配置，显式组合成`BalanceEnvCfg` |
| [mdp/](../cartpole_project/src/cartpole_project/tasks/balance/mdp/) | 复用官方任务函数并增加本任务所需函数，不只放奖励 |
| [agents/rsl_rl_ppo_cfg.py](../cartpole_project/src/cartpole_project/tasks/balance/config/cartpole/agents/rsl_rl_ppo_cfg.py) | PPO和网络结构；本例实验名为`cartpole_project` |
| [scripts/train.py](../cartpole_project/scripts/train.py)、[play.py](../cartpole_project/scripts/play.py) | 调官方入口，并把日志工作目录设为本工程 |

这些名字服务于代码组织。实际运行由配置字段、`class_type`、函数引用和注册入口决定；把目录改叫`mdp2`不会自动产生新机制，必须同时修改引用。

## env_cfg怎样组织一次任务

先看[完整配置](../cartpole_project/src/cartpole_project/tasks/balance/config/cartpole/env_cfg.py)。`@configclass`是Isaac Lab配置工具，使类型字段、继承和默认值能组成可实例化的配置对象。`BalanceEnvCfg()`返回配置；场景和管理器要等环境构造时才创建。

`BalanceSceneCfg`继承官方`InteractiveSceneCfg`。机器人字段命名为`robot`，后面的`asset_name="robot"`和`SceneEntityCfg("robot")`通过这个键找到场景对象。`{ENV_REGEX_NS}/Robot`匹配并行环境内的机器人，地面`/World/ground`与光照为共享世界对象。

| 配置类别 | 通用职责 | 当前Cartpole示例及意义 |
| --- | --- | --- |
| physics | 为物理后端声明参数及可选预设 | `BalancePhysicsCfg`保留生成器的多后端预设；模板默认是Newton MJWarp，课程命令显式选择`physics=isaacsim_physx` |
| scene | 定义对象及副本布局 | 默认4096副本、原点间隔4 m；地面可见范围100×100 m，运行用`--num_envs 8`覆盖副本数 |
| actions | 定义输入维度、关节选择及变换 | `JointEffortActionCfg`只作用`slider_to_cart`，输入每副本1个标量，`scale=100`使原始1对应100 N的小车关节力；不是G1的位置PD |
| observations | 定义组、顺序、处理与历史 | policy按声明顺序拼接相对默认关节位置与速度，每项2维，合计4维；位置含m和rad，速度含m/s和rad/s；关闭观测噪声 |
| events | 定义按时机执行的状态或属性操作 | 当前只有reset事件：小车位置均匀偏移[-1,1] m、速度[-0.5,0.5] m/s；杆角/角速度均匀偏移[-π/4,π/4] rad、rad/s。按重置副本、所选关节独立采样，加到默认值上；不是每步扰动 |
| rewards | 把任务目标写成可计算评分 | alive +1、失败-2、杆角平方-1、小车绝对速度-0.01、杆绝对角速度-0.005；RewardManager按环境步时长积分各项，详细公式留到专题09 |
| terminations | 区分失败与截断，控制重置 | 小车超出[-3,3] m为失败；达到5 s为时间截断，`time_out=True`明确标识截断 |
| commands | 定义目标采样与重采样 | 模板目标是杆角0，未定义速度命令；速度任务在专题07引入 |
| curriculum | 根据进展改变难度 | 本模板未配置有效课程；专题11再增加 |

`BalanceEnvCfg.__post_init__`设`sim.dt=1/120 s`、`decimation=2`，所以一个环境步推进2个物理步，环境频率60 Hz。5 s回合上限为300个环境步。`render_interval=2`表示每2个物理步提供一次渲染更新，与环境步在本例恰好相同；显示不是控制器。

`mdp.joint_pos_target_l2`是[本工程函数](../cartpole_project/src/cartpole_project/tasks/balance/mdp/rewards.py)，其余许多函数由[mdp包](../cartpole_project/src/cartpole_project/tasks/balance/mdp/__init__.py)复用官方接口。目录名不决定函数属于框架还是示例，应查看导入来源。

## 从包入口到运行对象

[注册文件](../cartpole_project/src/cartpole_project/tasks/balance/config/cartpole/__init__.py)调用Gymnasium的`gym.register`。Gymnasium是第三方环境注册库；Isaac Lab在其kwargs中约定配置入口。

1. pip把`[project.entry-points."isaaclab.tasks"] cartpole_project="cartpole_project.tasks"`写入已安装包元数据。
2. 官方CLI读取该组entry point并执行`entry_point.load()`，导入`cartpole_project.tasks`。仅有Python包目录、未安装元数据时，不会自动成为已安装插件。
3. [tasks/__init__.py](../cartpole_project/src/cartpole_project/tasks/__init__.py)调用官方`import_packages`递归导入，跳过mdp等黑名单；注册文件因此执行。
4. `gym.register(id="CartpoleProject-Balance-Cartpole", entry_point="isaaclab.envs:ManagerBasedRLEnv", kwargs=...)`把ID和构造器登记到Gym注册表；此时不启动仿真。
5. 官方解析工具读取`env_cfg_entry_point`字符串，导入并实例化`BalanceEnvCfg`，再应用命令行覆盖。`rsl_rl_cfg_entry_point`独立指定算法配置，不是环境配置。
6. `run_train_cli`选择RSL-RL后端，在`launch_simulation`启动运行时后用`gym.make(task, cfg=env_cfg)`创建`ManagerBasedRLEnv`。环境创建场景及管理器；wrapper把其数据接口交给runner，runner收集样本并调用学习算法。

`run_play_cli`也用同一个ID解析环境和算法配置，随后加载权重并推理。它不会从权重文件自动推断出任意机器人任务。专题12、13继续沿官方源码解释训练和回放执行链。

## 运行与判断结果

以下命令都在工作区根目录。`isaaclab list_envs`是官方任务发现命令，`--keyword`按任务ID子串筛选。显式筛选避免因当前目录不是工程而列出全部任务。

```bash
isaaclab list_envs --keyword CartpoleProject
isaaclab zero_agent --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 isaaclab zero_agent --task CartpoleProject-Balance-Cartpole --num_envs 8 --max_steps 120 --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`CUDA_VISIBLE_DEVICES=7`选择物理GPU7，进程内编号变为`cuda:0`。`zero_agent`是官方无权重运行入口；本例施加零小车力，仍可能倒杆、触发边界或超时重置；120指环境步，理想仿真时间2 s。它用于验证运行链，不证明策略学会平衡。物理后端选择使用Hydra预设语法`physics=isaacsim_physx`，不是Python脚本参数`--physics`。

训练/回放脚本很薄，只调用官方接口。先查看它们自己的帮助，再做有限训练：

```bash
python topics/04_project_basics/cartpole_project/scripts/train.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/04_project_basics/cartpole_project/scripts/train.py --task CartpoleProject-Balance-Cartpole --rl_library rsl_rl --num_envs 8 --max_iterations 2 --run_name tutorial_smoke --device cuda:0 --viz none physics=isaacsim_physx
python topics/04_project_basics/cartpole_project/scripts/play.py --help
```

日志归`topics/04_project_basics/cartpole_project/logs/rsl_rl/cartpole_project/`，时间戳目录名由官方入口生成。回放需要本次真实生成的检查点绝对路径；`--checkpoint`不可填写不存在的示例路径。两次迭代只是流程检查，不是性能验收。增加`--viz viser`或`--viz kit`使用同一个任务流程，显示教程见专题13及附录。

本章已通过Python语法、配置构造和模型/包引用的静态核对；物理运行、短训练、权重回放及显示开关需以实际运行记录为准，未据静态检查声称通过。详细记录归[work_records](../../../work_records/course_04_06/)。

## 源码入口与练习

对照[官方CLI插件加载](../../../IsaacLab/source/isaaclab/isaaclab/cli/__init__.py)、[配置解析](../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/utils/hydra.py)、[ManagerBasedRLEnv](../../../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py)和[官方训练入口](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/)阅读。生成器来自[tools/template/cli.py](../../../IsaacLab/tools/template/cli.py)。

练习：只把`--num_envs 8`改成4，解释哪项配置发生覆盖、观测第一维怎样变化，其他参数保持相同。再指出“换成G1”需要改资产、场景、动作、观测、奖励、终止和算法维度中的哪些内容，哪些可以复用官方函数。不要仅修改机器人字段就把旧Cartpole权重用于G1。
''')
write('05_robot_assets','接入与配置G1资产.md','''# 接入与配置G1资产

## 目标与预期效果

本章把来源可核查的G1 29DOF模型变成能由Isaac Lab加载、设置初态并施加PD目标的资产。先固定基座检查关节与驱动，再切换浮动基座观察同一目标下的物理响应。固定检查不能证明机器人能够浮动站立，发出目标也不等于实际关节已经跟踪目标。

代码在[g1_asset_basics](../g1_asset_basics/README.md)。本章尚未定义强化学习任务，因此没有Gym任务ID、策略网络或训练权重；直接运行有限步数的[inspect_robot.py](../g1_asset_basics/scripts/inspect_robot.py)。这是基础仿真实验，不是Direct强化学习环境。后续Manager-based场景仍使用同一种`ArticulationCfg`。

## 模型文件、资产配置与运行对象

模型描述机器人由哪些刚体和关节构成。USD可以组合多个层，保存网格、材质、物理属性和场景结构；URDF描述连杆、关节、碰撞和惯量，常引用外部mesh。Isaac Lab的URDF转换器可把URDF转换成USD，再由`UsdFileCfg`加载。转换不是把文件后缀改名；单位、坐标、固定关节合并及驱动都会影响结果。本例已有已审计USD，不重复转换。

| 层次 | 本例文件/对象 | 职责 |
| --- | --- | --- |
| 资产模型 | [入口USD及依赖](../g1_asset_basics/src/g1_asset_basics/assets/data/g1_29dof/) | 保存30个刚体、29个可动关节、50个网格及原始质量/惯量/驱动 |
| 资产配置 | [assets/g1.py](../g1_asset_basics/src/g1_asset_basics/assets/g1.py)中的`G1_CFG` | 声明模型路径、根/关节初态、Python物理覆盖与执行器 |
| 场景配置 | [scene_cfg.py](../g1_asset_basics/src/g1_asset_basics/scene_cfg.py)中的`RobotSceneCfg` | 给资产指定场景路径，与地面和灯光组合，组织副本 |
| 运行时对象 | `scene["robot"]`返回Articulation | 持有后端句柄、批量状态、控制目标与写入接口 |

配置对象不是USD模型，也不是运行中的机器人。`RobotSceneCfg`的`robot`字段通过`class_type`告诉官方`instantiate`创建哪种场景；场景再按`ArticulationCfg`类型创建Articulation。构造发生在`launch_simulation`启动运行时之后，避免在Kit尚未准备时访问USD运行类。导入统一放在文件头，配置可以先声明，运行对象后构造。

## 来源、依赖与模型自带属性

本工程把参照工程已经审计的模型完整复制到自己的`assets/data/g1_29dof`，运行时不跨专题或跨工程读取它。[来源说明](../g1_asset_basics/src/g1_asset_basics/assets/data/g1_29dof/来源说明.md)记录上游为Unitree的Hugging Face模型库，提交`323e350252b9c3aee9c40acbfdad84f6ce46a5ac`；[manifest.json](../g1_asset_basics/src/g1_asset_basics/assets/data/g1_29dof/manifest.json)记录各文件字节数与SHA256、关节极限、原始驱动、刚体质量及惯量。

入口层`g1_29dof_rev_1_0.usd`通过相对路径引用`configuration/`中的base、physics和sensor三层，复制时必须保留目录结构。50个网格都在USD内，没有外置mesh依赖；`OmniPBR.mdl`是由Isaac Sim解析的材质运行时模块，不是漏拷贝的网格。模型库未附独立许可文件，工程代码许可不作为模型数据许可声明，来源记录随模型保留。

来源清单给出模型单位1 m、Z轴向上，29个关节、30个刚体，总质量约33.341142 kg。各刚体的对角惯量单位kg·m²，质心/主惯性轴仍由原USD保存，Python没有重算几何或惯量。清单中的关节边界为USD角度deg；运行时转动关节状态、边界和目标使用rad。清单审计值与运行时读回是不同证据，必须分别核对。

模型中已经有驱动，例如左hip_pitch原始刚度约24.8449、阻尼约0.00994、最大力矩88 N·m；本例通过Python执行器明确覆盖为100、2和88。踝关节USD原始最大力矩50 N·m，本配置覆盖为25 N·m。读回值应对照最终配置，不能看到与USD不同就认定加载错误。

## 资产配置的实现思路

`G1_CFG`由官方`ArticulationCfg`组合而成：先告诉场景去哪里加载USD，再声明初态和驱动。基础检查只复制配置并改变`spawn.fix_root_link`；不改模型源文件，不复制另一套场景或物理循环。

`ArticulationCfg(prim_path=..., spawn=..., init_state=..., actuators=...)`返回配置。`prim_path="{ENV_REGEX_NS}/Robot"`是每个并行副本内的路径模板，实际路径由场景展开。`spawn=UsdFileCfg(...)`说明如何加载资产；`spawn=None`适用于场景中已存在目标prim的情况，本例需要生成所以显式给出spawn。`MODEL_PATH`由`Path(__file__)`定位包内模型，运行目录变化不改变模型来源。

### 初态、坐标与关节匹配

| 字段 | 本例值、单位与生效时机 |
| --- | --- |
| `init_state.pos` | `(0,0,0.8)` m，相对环境原点的根位置；脚本初始化时加上`scene.env_origins`再写世界位置 |
| `init_state.rot` | `(0,0,0,1)`，Isaac Lab 3.0四元数顺序xyzw，表示单位旋转；不能沿用旧资料的wxyz写法 |
| 根线/角速度 | 未覆盖，继承零向量，单位m/s、rad/s，世界坐标；初始化写入一次 |
| `joint_pos` | 正则表达式到关节角的字典，单位rad，初始化时按运行时名称解析；不是每步采样 |
| `joint_vel` | `{ ".*": 0 }`，所有关节初始速度0 rad/s；无随机过程 |
| `soft_joint_pos_limit_factor` | 0.9，无量纲；围绕硬边界中点把半范围缩到90%，只生成软限位数据，不直接把每个位置目标裁剪到软范围 |

本例关节初态：hip_pitch -0.1、knee 0.3、ankle_pitch -0.2；两侧shoulder_pitch 0.3，left/right shoulder_roll分别+0.25/-0.25；elbow 0.97，left/right wrist_roll分别+0.15/-0.15 rad。未匹配的关节保留默认缓冲的零角，脚本打印`default_joint_pos`逐项确认。所有副本使用同一组初态，未增加噪声。

`JOINT_NAMES`是本工程定义的SDK顺序清单：左右腿各6个、腰3个、左右臂各7个，共29个。它不是后端状态数组必须采用的顺序。脚本打印`robot.joint_names`作为实际张量列顺序，同时验证名称集合；后续动作应通过名称解析得到索引，不应把清单顺序直接当状态列索引。资产中的正则表达式按名字匹配，例如`.*_hip_pitch_joint`匹配左右两个髋俯仰关节；重复匹配、遗漏驱动关节应在配置/运行检查时解决。

### 执行器、PD与限制

官方`ImplicitActuatorCfg`把关节驱动交给物理求解器。位置目标为`q_target`、默认速度目标为0时，可用`τ≈Kp(q_target-q)+Kd(0-qdot)`理解PD反馈；实际响应还受力矩/速度/位置边界、重力、接触和求解器影响。`set_joint_position_target_index`只设置目标，不会瞬间把关节角变为目标。

| 分组及匹配对象 | Kp：N·m/rad | Kd：N·m·s/rad | 求解器力矩上限N·m | 求解器速度上限rad/s |
| --- | --- | --- | --- | --- |
| `hip_yaw_pitch`：hip_pitch、hip_yaw、waist_yaw，共5关节 | 髋100，waist_yaw 200 | 髋2，waist_yaw 5 | 88 | 32 |
| `hip_roll_knee`：两侧hip_roll和knee，共4关节 | hip_roll 100，knee 150 | hip_roll 2，knee 4 | 139 | 20 |
| `ankle_upper_body`：两侧ankle、shoulder、elbow、wrist_roll及waist_roll/pitch，共16关节 | 40 | shoulder/elbow/wrist_roll 1，ankle 2，waist 5 | 25 | 37 |
| `wrist_pitch_yaw`：两侧wrist_pitch/yaw，共4关节 | 40 | 1 | 5 | 22 |

四组共29个关节，每组`armature=0.01 kg·m²`，显式增加关节等效转动惯量，不是把整个机器人质量加0.01 kg。刚度/阻尼可传标量或名称正则到数值的字典；`None`表示采用模型值，`MISSING`表示必须配置。armature省略/None保留模型值，本例显式覆盖。`joint_effort_limit`与`joint_velocity_limit`是3.0求解器限制字段，单位分别N·m、rad/s；不是策略原始动作的clip，也不是关节位置的上下界。

本章没有策略动作缩放、偏置、归一化或随机量，循环直接发默认位置目标。后续专题07才加入“原始动作 → scale/offset/clip → 关节目标”的变换链，执行器仍处理物理响应。

### 物理属性与固定/浮动基座

| 资产字段 | 本例选择与影响 |
| --- | --- |
| `fix_root_link=False` | 原资产配置明确选择浮动基座；检查脚本默认覆盖为True固定根，`--no-fixed-base`恢复浮动，启动加载时生效，不能在步循环中直接改配置期待模型重建 |
| `disable_gravity=False` | 刚体受重力；`SimulationCfg.gravity`默认世界`(0,0,-9.81)` m/s² |
| `enabled_self_collisions=True` | 启用模型自身碰撞，碰撞几何来自USD；不是只显示网格相交 |
| position/velocity solver iterations | 显式8/4次；PhysX约束迭代数，无单位，在求解时使用，不等于decimation |
| linear/angular damping | 都显式0，单位分别s⁻¹；与关节PD阻尼不同 |
| 最大线/角速度 | 显式1000 m/s和1000 rad/s，是刚体速度限制；不替代每个关节的电机速度限制 |
| 最大去穿透速度 | 显式1 m/s，用于接触求解的穿透修正，避免把接触修正速度误当电机速度 |
| retain_accelerations | False，不在每步保留外力/加速度状态；本例没有外力推扰 |
| activate_contact_sensors | True，为后续接触读取开启报告；本章未创建接触传感器 |

质量、质心、惯量、硬关节位置边界和碰撞几何来自USD；初态、执行器参数、软限位因子和以上物理字段由Python明确覆盖。地面和仿真未显式覆盖的字段沿用对应官方配置默认值，不把默认值称为本章重新设计的参数。

## 检查脚本怎样读写机器人

[inspect_robot.py](../g1_asset_basics/scripts/inspect_robot.py)采用单一顺序：构造配置 → `launch_simulation` → `SimulationContext` → `instantiate(scene_cfg)` → `sim.reset()` → 写初态 → 循环。`instantiate`解析`InteractiveSceneCfg.class_type`，实际构造官方InteractiveScene，场景再创建资产。`sim.reset()`初始化物理句柄和数据后才能可靠读状态。

| 接口 | 输入、返回与副作用 |
| --- | --- |
| `robot.data.*.torch` | 官方ProxyArray的PyTorch视图；`joint_pos`/`joint_vel`为`(N,29)`，单位rad/rad/s；它不是新采样的随机数据 |
| `default_root_pose` | `(N,7)`，位置3维及xyzw四元数4维；本例clone后加原点，避免修改默认缓冲 |
| `write_root_pose_to_sim_index(root_pose=...)` | 世界根位姿`(N,7)`；省略env_ids写全部副本，返回None并改变物理状态；根姿态写入与目标命令不同 |
| `write_root_velocity_to_sim_index` | 世界根线速度和角速度`(N,6)`，初始化为零；立即写入状态 |
| `write_joint_position/velocity_to_sim_index` | 关节状态`(N,29)`；关节顺序使用运行时顺序，初始化一次 |
| `set_joint_position_target_index(target=...)` | `(N,29)` rad；返回None，更新目标缓冲，省略关节/副本索引作用全部；每步发默认目标 |
| `scene.write_data_to_sim()` | 把目标/外力等缓存送到物理后端；本身不推进时间 |
| `sim.step(render=...)` | 推进一次0.005 s物理，按每4步显示一次；无显示时仍推进物理 |
| `scene.update(0.005)` | 更新资产和传感器时间/缓存，随后读取新状态 |

`report_robot`是本例辅助函数，打印实际关节/连杆顺序、默认角度、PD、armature、力矩/速度/硬与软位置限制、质量和惯量。角度边界形状`(N,29,2)`，最后一维是lower/upper；质量`(N,30)`，惯量的具体后端表示由输出形状确认，不把质量清单当运行时读回。函数验证29个关节的名称集合和所有报告张量有限，但不自动声称所有值与设定完全一致；读者应逐项对照本节表格。

循环结束打印根位姿、根位移及最大关节角误差。固定基座时仍可观察关节误差；浮动基座中重力、接触、PD耦合会改变根运动。没有平衡策略时跌倒不等于模型接入失败，应先核对基座类型、单位、初态和驱动。

## 安装、运行与结果边界

工程由本地官方External空白模板生成，包名`g1_asset_basics`，模型属于本工程。命令均在工作区根目录：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps --no-build-isolation -e topics/05_robot_assets/g1_asset_basics
python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 1 --steps 240 --fixed-base --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 1 --steps 240 --no-fixed-base --device cuda:0 --viz none
```

安装参数含义见专题04。`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可；选择物理GPU7后进程内使用`cuda:0`。脚本提供自己的`--steps`、`--fixed-base/--no-fixed-base`；官方`add_launcher_args`增加`--device`、`--viz`等启动选项。默认1副本、240物理步、固定根、dt=0.005 s，即1.2 s仿真；脚本显式选择PhysX，未采用模板的Newton默认。提前关闭显示/仿真导致非零退出，只有完成步数才打印`completed_steps`。

显示时把同一条命令的`--viz none`改为`--viz viser`或`--viz kit`。Viser采用官方默认后端，不另建加载器、模型或物理循环。有限检查可能很快退出；需要浏览器查看可把`--steps`改大，仍保留明确步数。Kit窗口和Viser读取此USD的能力需要分别实际验证，不能由无显示模式推定。

已完成语法、无GPU配置构造、独立模型路径和文件哈希核对。固定/浮动运行、驱动读回、接触响应和Viser/Kit显示尚待运行验收；本章没有训练或站立性能结论。[详细验证记录](../../../work_records/course_04_06/)与原始工具不放入教学工程。

## 进入Manager-based及练习

下一章把相同资产字段加入`InteractiveSceneCfg`，再由`ManagerBasedRLEnvCfg.scene`引用；ActionManager仍通过场景键`robot`找到同一个Articulation。基础脚本让我们先看清模型、状态和目标，管理器以后接管目标生成、观测、奖励和重置，不需要重新实现USD加载。

源码入口：[ArticulationCfg](../../../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation_cfg.py)、[执行器配置](../../../IsaacLab/source/isaaclab/isaaclab/actuators/actuator_base_cfg.py)、[Articulation数据接口](../../../IsaacLab/source/isaaclab/isaaclab/assets/articulation/base_articulation_data.py)、[PhysX实现](../../../IsaacLab/source/isaaclab_physx/isaaclab_physx/assets/articulation/articulation.py)。

练习一：固定其余条件，只切换根是否固定，对照`fixed_base`、根位移和角误差；结论限定为这1.2 s的加载/控制响应，不外推到行走。练习二：查左踝roll的USD力矩上限与最终配置，解释为何运行时可能读到25而不是50 N·m。练习三：任选一个关节，按打印的真实名字查出其Kp、Kd、软边界与目标单位，避免用SDK清单下标猜测。
''')
