# 创建Manager-based工程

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

生成器会初始化独立Git仓库。本工作区由根仓库统一管理，专题工程不保留嵌套`.git`；不要在使用时删除根仓库或官方子模块的`.git`。

## 可编辑安装与目录角色

[pyproject.toml](../cartpole_project/pyproject.toml)是Python工程元数据：项目名、构建后端、依赖与插件入口。`src/cartpole_project`才是Python包；工程目录与包名相同是本课程约定，不是框架按目录猜测任务。官方生成器提供`uv_build`构建后端，本例沿用已有Conda，使用pip接入工程。

```bash
python -m pip install --no-deps -e topics/04_project_basics/cartpole_project
```

`-e`让导入指向当前源码，修改Python通常不必重装；项目移动或入口元数据变化后重新安装。`--no-deps`禁止解析和安装本工程的运行依赖，保留已有Isaac Lab/Isaac Sim。pip默认在临时隔离构建环境准备`uv_build`等构建工具，再将本工程可编辑安装到当前Conda；构建隔离不等于另建仿真环境。当前Conda没有匹配模板的构建后端，因此本例保留默认隔离构建。安装不会自动创建仿真环境、运行训练或下载权重。

`[tool.uv.sources]`中的`../../../IsaacLab`相对本工程根目录解析，供uv工作流选择本地源码；pip不会消费这张uv配置表。当前命令依靠已经安装到Conda的框架包，加`--no-deps`安装本工程，不按该表重新安装框架。项目自有USD按工作区约定使用普通Git二进制。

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
| physics | 为物理后端声明参数及可选预设 | `BalancePhysicsCfg`提供多后端预设，`default`为PhysX；命令显式写`physics=isaacsim_physx`以展示选择机制 |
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

`run_play_cli`也用同一个ID解析环境和算法配置，随后加载权重并推理。它不会从权重文件自动推断出任意机器人任务。专题12、13继续沿官方源码解释训练和策略演示执行链。

## 运行与判断结果

以下命令都在工作区根目录。`isaaclab list_envs`是官方任务发现命令，`--keyword`按任务ID子串筛选。显式筛选避免因当前目录不是工程而列出全部任务。

```bash
isaaclab list_envs --keyword CartpoleProject
isaaclab zero_agent --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 isaaclab zero_agent --task CartpoleProject-Balance-Cartpole --num_envs 8 --max_steps 120 --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`CUDA_VISIBLE_DEVICES=7`选择物理GPU7，进程内编号变为`cuda:0`。`zero_agent`是官方无权重运行入口；本例施加零小车力，仍可能倒杆、触发边界或超时重置；120指环境步，理想仿真时间2 s。它用于验证运行链，不证明策略学会平衡。物理后端选择使用Hydra预设语法`physics=isaacsim_physx`，不是Python脚本参数`--physics`。

训练/策略演示脚本很薄，只调用官方接口。先查看它们自己的帮助，再做有限训练：

```bash
python topics/04_project_basics/cartpole_project/scripts/train.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/04_project_basics/cartpole_project/scripts/train.py --task CartpoleProject-Balance-Cartpole --rl_library rsl_rl --num_envs 8 --max_iterations 2 --run_name tutorial_smoke --device cuda:0 --viz none physics=isaacsim_physx
python topics/04_project_basics/cartpole_project/scripts/play.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/04_project_basics/cartpole_project/scripts/play.py --task CartpoleProject-Balance-Cartpole --rl_library rsl_rl --num_envs 8 --checkpoint latest --device cuda:0 --viz viser physics=isaacsim_physx
```

日志归`topics/04_project_basics/cartpole_project/logs/rsl_rl/cartpole_project/`，时间戳目录名由官方入口生成。先成功训练产生检查点，再执行策略演示；`--checkpoint latest`由官方入口在当前工程实验日志内选择最新检查点，也可以换成真实检查点绝对路径。已有其他运行时，应先核对选择到的目录。策略演示默认持续运行，用Ctrl+C退出；它没有本例基础脚本的`--steps`选项。两次迭代只是流程检查，不是性能验收。`--viz viser`或`--viz kit`使用同一个任务流程，显示教程见专题13及附录。

本章已通过Python语法、注册/配置构造及本地链接核对。2026-11-11在GPU7、无显示模式用2副本执行20个zero_agent环境步，退出0；读回policy观测为`(2,4)`、动作为`(2,1)`。同日通过本工程脚本调用官方训练入口，以8副本完成2轮PPO，退出0，含启动与加载的现实耗时约16.91 s。这验证模板创建、环境推进和训练管线，不是平衡能力验收。加载权重进行策略演示及本工程显示开关仍需独立验收，详细记录归[work_records](../../../work_records/course_04_06/VALIDATION.md)。

## 源码入口与练习

对照[官方CLI插件加载](../../../IsaacLab/source/isaaclab/isaaclab/cli/__init__.py)、[配置解析](../../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/utils/hydra.py)、[ManagerBasedRLEnv](../../../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py)和[官方训练入口](../../../IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/)阅读。生成器来自[tools/template/cli.py](../../../IsaacLab/tools/template/cli.py)。

练习：只把`--num_envs 8`改成4，解释哪项配置发生覆盖、观测第一维怎样变化，其他参数保持相同。再指出“换成G1”需要改资产、场景、动作、观测、奖励、终止和算法维度中的哪些内容，哪些可以复用官方函数。不要仅修改机器人字段就把旧Cartpole权重用于G1。

[上一专题](../../03_cli_workflows/docs/使用官方命令并认识任务工作流.md) · [专题目录](../../README.md) · [下一专题](../../05_robot_assets/docs/接入与配置G1资产.md)
