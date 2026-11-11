# 09 奖励终止与MDP函数

本章把“跟踪得好、动作合理、没有摔倒”拆成可检查的评分与终止条件。保留前章五帧观测，在真实Manager-based环境加入G1参照的全部19项奖励，以及低高度、倾斜失败。物理随机化与推扰仍未启用，课程仍为空。

## 目标、函数与管理器的分工

奖励函数读同一环境状态，返回每环境一个值`(N,)`；`RewardTermCfg`选择函数、输入与权重，`RewardManager`每环境步计算加权和。`TerminationTermCfg`描述结束条件，`TerminationManager`分别合并失败和时间截断。任务函数所在`mdp/`只是组织约定，也可以容纳课程、观测或事件函数，框架通过显式函数引用识别它们。

[rewards_cfg.py](../g1_reward_design/src/g1_reward_design/tasks/velocity/config/g1/rewards_cfg.py)主要引用官方`isaaclab.envs.mdp`，平面速度跟踪和滑脚引用官方`isaaclab_tasks.core.velocity.mdp.rewards`；[mdp/rewards.py](../g1_reward_design/src/g1_reward_design/tasks/velocity/mdp/rewards.py)只保留机械功率、接触步态和摆脚高度三个任务函数及其必要公式辅助函数。没有复制官方全套MDP。

## 19项奖励的公式与输入

表中给出未乘权重的函数值f。令q、qd、qdd为关节角/速度/加速度，q0为默认角，a为raw动作；所有Σ都在该环境的指定关节或刚体维求和。z为世界高度；g为机体坐标单位重力方向；速度v、角速度ω除特别注明外采用机体坐标。每项都返回`(N,)`，正权重鼓励高值，负权重惩罚高值。

| 名称 | 函数值f、输入和关键参数 | 权重 |
| --- | --- | --- |
| `track_linear` | exp(-‖cxy-vxy_yaw‖²/0.5²)，m/s误差；世界线速度只按根yaw旋到水平机体坐标，避免roll/pitch混入水平跟踪 | 1.0 |
| `track_yaw` | exp(-(cwz-ωz)²/0.5²)，rad/s误差；ωz为机体坐标 | 0.5 |
| `alive` | 非失败终止为1，失败为0；timeout不视为失败 | 0.15 |
| `vertical_velocity` | vz²，(m/s)² | -2.0 |
| `angular_velocity` | ωx²+ωy²，(rad/s)² | -0.05 |
| `joint_velocity` | Σqd²，全部29关节 | -0.001 |
| `joint_acceleration` | Σqdd²，全部29关节，(rad/s²)² | -2.5e-7 |
| `action_change` | Σ(a当前-a上步)²，无单位 | -0.05 |
| `joint_limits` | Σmax(l-q,0)+max(q-u,0)，软位置限界rad | -5.0 |
| `power` | Σ|实际执行器力矩τ×qd|，W，使用3.0公开`actuators.applied_effort.torch` | -2e-5 |
| `arm_posture` | Σ|q-q0|，肩/肘/腕，rad | -0.1 |
| `waist_posture` | Σ|q-q0|，三个waist关节 | -1.0 |
| `hip_posture` | Σ|q-q0|，左右hip_roll/hip_yaw | -1.0 |
| `upright` | gx²+gy²，无单位；姿态倾斜惩罚 | -5.0 |
| `height` | (z-0.78)²，m²；未给sensor_cfg，所以参考世界0.78 m，不能当作离地高度 | -10.0 |
| `gait` | 左右脚实际接触与期望支撑一致各得1，再乘‖三分量命令‖>0.1门控；周期0.8 s、相位偏置(0,0.5)、支撑比例0.55 | 0.5 |
| `sliding` | 对接触脚求世界水平线速度模长和，m/s；接触由3帧合接触力模长最大值>1 N判断 | -0.2 |
| `clearance` | exp(-Σ[(脚世界z-0.1)² tanh(2×脚世界水平速率)]/0.05)，双脚求和 | 1.0 |
| `non_foot_contacts` | 3帧接触合接触力模长最大值>1 N的非ankle刚体个数；用正则`(?!.*ankle.*).*`选择 | -1.0 |

`SceneEntityCfg`是官方选择配置，负责按名字解析资产关节/连杆或传感器刚体索引，配置阶段提供名字，运行阶段得到索引。左右脚用`preserve_order=True`确保相位偏置对应左、右脚。接触步态读取`current_contact_time>0`，它与滑脚/非脚接触的1 N判据不同。

步态相位为`((episode_length_buf×step_dt) mod 0.8)/0.8 + offset`再模1，小于0.55期望支撑。命令门控沿参照把m/s与rad/s直接放同一范数，不能自行解释为纯线速度阈值。clearance没有接触筛选、没有命令门控，静止时tanh为0，函数值为1；其中`std=0.05`直接作分母，没有平方。按参照保留这些语义，不凭名称重写成另一种步态或离地奖励。

## 权重、时间和相互影响

环境步奖励是`r = 0.02 × Σ(weight_i × f_i)`；0.02 s来自4×0.005。分项回合累计也乘dt。脚本`reward_rates_0`输出的是`weight×f`，虽然官方方法文档称raw，实际缓存已经加权但尚未乘dt。把这些分项求和再乘0.02才能核对`reward_0`。回合日志的`Episode_Reward/...`还把累计除以最长回合20 s，提前失败时不是除以实际存活秒数。

例：水平速度完全匹配时`track_linear`对单步贡献0.02；存活贡献0.003。高度0.80 m时高度项f=0.0004，贡献-0.00008。机械功率100 W时贡献-0.00004。改变dt既改变积分也改变控制响应，不能只乘一个常数就宣称实验等效。

跟踪希望移动，关节速度、功率和姿态惩罚限制动作；脚抬高可减少拖地却与高度、能耗冲突。总奖励变好可能来自更保守的动作或活得更久，应同时检查速度误差、失败、滑脚和各项贡献。权重是本G1参照选择，不是所有机器人通用标定。

## 失败、超时与自动重置

[terminations_cfg.py](../g1_reward_design/src/g1_reward_design/tasks/velocity/config/g1/terminations_cfg.py)配置三个官方函数。`time_out`的`time_out=True`把它分类为时间截断，`episode_length_buf >= 1000`时结束，即reset后第1000个环境步达到20 s；`root_height_below_minimum(minimum_height=0.2)`在世界根z<0.2 m失败；`bad_orientation(limit_angle=0.8)`以机体重力方向计算倾角，超过0.8 rad失败。阈值的等号边界按源码比较运算，不把0.8 rad误当0.8°。

每步先终止、再奖励；结束环境自动reset，返回的观测通常已经是新回合首帧。`terminated`与`truncated`保留本次步的结束信息。RSL-RL通过timeout信息处理价值估计的截断边界；物理失败不应冒充时间截断。若开启末帧观测相关配置，官方环境在reset前保存终态，检查该配置再消费`info`，不要把返回的新初态当失败状态。

## 检查与练习

问题：奖励求和能否与返回值一致？固定状态或首步小动作，读回19项率值，求和乘step_dt；对选定高度/速度项手算。问题：失败与时间截断是否独立？先用配置覆盖把episode缩为0.1 s验证truncated，再在工作记录工具中设置低根高度/倾角检查对应函数，不修改教程默认值。有限检查只能证明接口与算式。

练习：解释clearance静止为何为1；给出一个提高总奖励却降低速度跟踪的可能状态；说明增大控制频率后为什么要重新看动作变化项。

## 从工作区根目录运行

本章的`scripts/inspect_task.py`是教学有限步脚本，先按任务ID加载配置，再调用官方`launch_simulation`启动所需运行时，最后由`instantiate(cfg)`调用`cfg.class_type(cfg)`构造`ManagerBasedRLEnv`。配置类与torch在文件头部导入，运行对象在launch后创建；没有另写物理后端循环。`--viz`由官方启动器提供，`none`关闭显示，`viser`开启官方默认浏览器查看器；两种选择共用同一环境和步进流程。

首次接入本章包做可编辑安装；已安装后源码修改直接生效。`--no-deps`保留既有运行依赖；pip默认在临时隔离环境安装`uv_build`等构建工具，不升级Conda中的仿真运行依赖。`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`CUDA_VISIBLE_DEVICES=7`选择物理GPU7，进程内`cuda:0`对应这张卡。运行前先检查GPU负载；不要因本次验收临时选卡改变教程习惯。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/09_rewards_terminations/g1_reward_design
python topics/09_rewards_terminations/g1_reward_design/scripts/inspect_task.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/09_rewards_terminations/g1_reward_design/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --action_amplitude 0 --viz none
```

`--num_envs`是环境数，`--steps`是本脚本最多环境步数；20步=0.4 s仿真时间。`--action_amplitude`是全部关节同一正弦raw动作的幅值，默认0.1，频率1 Hz；这是接口实验输入。`--reset_at 10`在第10环境步之前额外全量reset一次，省略为-1不额外reset；自动终止复位仍由环境执行。`--no_corruption`在管理器构造前关policy噪声。本例物理后端由`env_cfg.py`中的`PhysxCfg`选定。脚本打印首步、每50步及末步数据，每步检查观测、奖励和状态是否有限，并在退出前报告`completed_steps`；非有限值或查看器提前关闭会在launch上下文内抛错并返回非零状态。正常完成后关闭环境并退出，不保留本次查看器服务。

可视化时把同一命令的`--viz none`改为`--viz viser`，给足例如`--steps 1000`以留浏览器连接时间；服务器终端给出监听地址。端口转发沿环境章说明，Ctrl+C退出会执行清理。不能用0.4 s短脚本未连接上浏览器就判定Viser不工作。

训练和策略演示入口分别为[train.py](../g1_reward_design/scripts/train.py)、[play.py](../g1_reward_design/scripts/play.py)，仅转交官方`run_train_cli`/`run_play_cli`；不会在本章重复构造wrapper、runner或learn。可以先用`python topics/09_rewards_terminations/g1_reward_design/scripts/train.py --help`查看官方选项，任务选`--task G1RewardDesign-Velocity-G1`，`--rl_library rsl_rl`。PPO学习、权重兼容与策略演示契约到12/13展开；本章检查不要求训练。

## 源码入口与验证范围

配置组合见[env_cfg.py](../g1_reward_design/src/g1_reward_design/tasks/velocity/config/g1/env_cfg.py)，注册见[config/g1/__init__.py](../g1_reward_design/src/g1_reward_design/tasks/velocity/config/g1/__init__.py)。Python包名负责模块寻址，任务ID负责Gym注册查找，目录名仅用于组织。模型及相对依赖、来源与哈希清单见[assets/data](../g1_reward_design/src/g1_reward_design/assets/data/g1_29dof/来源说明.md)，与其他章节无运行时导入关系。

具体接口以本地v3.0.0源码为准：[ManagerBasedRLEnv](../../../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py)、[管理器](../../../IsaacLab/source/isaaclab/isaaclab/managers/)、[官方MDP](../../../IsaacLab/source/isaaclab/isaaclab/envs/mdp/)。本章新增机制的核对入口在下表。

| 本章重点 | 本地源码 |
| --- | --- |
| 奖励dt与累计 | [源码](../../../IsaacLab/source/isaaclab/isaaclab/managers/reward_manager.py) |
| 官方公式 | [源码](../../../IsaacLab/source/isaaclab/isaaclab/envs/mdp/rewards.py) |
| 失败与超时 | [源码](../../../IsaacLab/source/isaaclab/isaaclab/envs/mdp/terminations.py) |

CPU验收已通过本章配置构造、Python语法、独立导入、四个USD哈希、相对源码路径和文档链接检查；动作/观测处理、历史局部复位、速度推扰和课程边界另用真实官方函数进行隔离检查。

统一GPU验收在物理GPU7（进程`cuda:0`）以2环境完成8个环境步（0.16 s仿真时间），`--viz none`，退出码0且输出`finite=true`。实际读回19项奖励，policy/critic为`(2,480)`/`(2,495)`；已打印环境0的分项率之和×0.02与返回奖励最大误差约1.9e-9。该短运行没有专门构造低高度、倾斜及20 s超时边界。

在奖励与超时配置相同的专题11四环境真实环境中，专项断言确认19项加权率之和×0.02等于返回奖励；把仅环境0的回合步数设为上限后，timeout结果为`[True,False,False,False]`。这是人为设置计数的边界检查，详见[真实环境机制记录](../../../work_records/course_completion/manager_probes.json)。

命令、日志与验证边界见[07—11验收记录](../../../work_records/course_07_11/VALIDATION.md)。本次物理验收关闭显示，Viser仍需单独验证；有限步通过也不代表策略已学会行走。

[上一专题](../../08_observations/docs/观测缩放噪声与历史.md) · [专题目录](../../README.md) · [下一专题](../../10_events_randomization/docs/事件随机化重置与推扰.md)
