from pathlib import Path
ROOT = Path('/mnt/data2/home/liuhongyuan/workspace/isaaclab_ws')
CHAPTERS = [
(7,'07_commands_actions','g1_command_control','G1CommandControl-Velocity-G1','速度命令与关节位置动作'),
(8,'08_observations','g1_observation_lab','G1ObservationLab-Velocity-G1','观测缩放噪声与历史'),
(9,'09_rewards_terminations','g1_reward_design','G1RewardDesign-Velocity-G1','奖励终止与MDP函数'),
(10,'10_events_randomization','g1_randomization','G1Randomization-Velocity-G1','事件随机化重置与推扰'),
(11,'11_curriculum','g1_curriculum','G1Curriculum-Velocity-G1','课程与难度调整')]
CONTENT = {}
CONTENT[7] = '''本章建立“跟踪机体速度”的任务：命令说明希望机器人怎样移动，动作说明每个关节下一步应追踪哪个角度。验收目标是解释并读回两条数据链，不要求未训练机器人已经跟踪成功。

## 概念、职责与实现思路

命令不是直接写入根速度的控制器。`CommandManager`按副本保存三维目标，观测把目标交给策略，奖励比较目标与实际运动。策略输出29维无单位动作；`ActionManager`把它变成29个关节位置目标，隐式PD执行器根据误差产生受限力矩，物理后端积分得到实际状态。

沿用前章G1、平地、接触与高度传感器；先构造真实`ManagerBasedRLEnv`，启用速度命令和位置动作，再用统一有限步循环读取结果。为了让环境闭合，本章保留单帧policy/critic、两个跟踪奖励和存活奖励、20秒超时及确定性根/关节重置。它们是前置支撑配置，观测在08展开、奖励与失败在09展开、随机化在10展开、课程在11加入。本章没有物理随机化、推扰和课程。

## 速度命令：描述目标

[commands_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/commands_cfg.py)中的`CommandsCfg.base_velocity`是官方`UniformVelocityCommandCfg`的配置。本例扩展的`VelocityCommandCfg.limit_ranges`只是课程上限字段，官方命令生成器读取的是`ranges`；本章尚无人修改范围。

| 字段 | 本例数值与语义 |
| --- | --- |
| `asset_name` | `"robot"`，从场景找G1，读取姿态与实际速度 |
| `ranges.lin_vel_x/y` | 各`(-0.1,0.1)` m/s，机体坐标前向/侧向目标，各副本各分量独立均匀采样 |
| `ranges.ang_vel_z` | `(-0.1,0.1)` rad/s，机体偏航速度目标 |
| `resampling_time_range` | `(10,10)` s，副本各自计时；重置和计时结束重采样，固定周期不表示共享同一速度 |
| `rel_standing_envs` | `0.02`，每次采样以2%概率把该副本三分量命令全置零；四副本不保证恰有一个站立 |
| `heading_command` | `False`，直接采样偏航速度；无目标航向，`rel_heading_envs=1.0`此时不参与航向控制 |
| `debug_vis` | `True`，允许查看器显示目标/实测箭头；不改变物理状态 |
| `limit_ranges` | x `(-0.5,1.0)`、y `(-0.3,0.3)` m/s，yaw `(-0.2,0.2)` rad/s；本章不用于采样 |

`env.command_manager.get_command("base_velocity")`返回设备上`(N,3)`张量，顺序为vx、vy、wz，不写物理。零命令只是站立目标，能否站立取决于策略和控制响应。环境默认种子42控制随机序列，不保证跨GPU/后端逐位相同。

## 动作：从无单位输入到rad目标

[actions_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/actions_cfg.py)的官方`JointPositionActionCfg`是一个动作项配置；`asset_name="robot"`选择作用对象，`joint_names=[".*"]`选择全部29关节。默认不强制表达式顺序，实际按仿真资产顺序；不能把资产文件里的SDK名单当成策略输出顺序。脚本打印`robot.joint_names`，各下标应与该顺序对照。

`scale=0.25`和`use_default_offset=True`给出

```text
processed_target = raw_action × 0.25 + default_joint_pos
```

默认关节角由[资产配置](../PACKAGE/src/PACKAGE/assets/g1.py)给出。假设某膝关节默认0.3 rad：raw=0时目标0.3 rad，raw=1时目标0.55 rad，raw=-1时目标0.05 rad。这里没有把动作归一化为角度比例，更没有把根速度设为命令。

处理顺序是保存raw → 乘scale → 加offset → 可选clip → 写入关节位置目标。动作项`clip`省略为`None`，本例不裁剪目标；训练wrapper的`clip_actions=None`也不裁剪raw。若在动作配置显式加`clip={".*":(-0.5,0.5)}`，限制的是处理后的绝对目标rad，不是raw±0.5。不要为了教学默认启用它而改变G1基准。

关节位置软限位用于后续惩罚、重置裁剪，不能等同动作项clip。PD的刚度单位N·m/rad、阻尼N·m·s/rad；资产按组设置40—200与1—5。求解器的力矩限值5/25/88/139 N·m、速度限值20/22/32/37 rad/s是执行层约束，不能保证无约束raw给出的目标可达。实际位置受惯量、重力、碰撞和控制周期影响，不应要求一步等于目标。

`env.step(actions)`接收设备张量`(N,29)`。先处理一次动作，再在4个物理子步重复施加目标；物理dt=0.005 s，环境周期0.02 s，即50 Hz。返回观测、`(N,)`奖励、失败标记、超时标记和附加信息，同时推进物理并自动重置结束副本。

## 对照检查与练习

问题：把raw幅值从0改为0.1，位置目标是否仅相对默认角变化±0.025 rad？控制同一种子、四副本、步数与场景，分别运行下节命令，将第二次的`--action_amplitude 0`改为`0.1`。首步正弦值为0，从后续步检查非零差值。输出中的raw和processed是动作项缓存；若该步恰好自动reset，它们可能已被清零，因此同时看终止标记。实际响应不应用来替代变换公式的检查。

练习：按打印的关节名选出膝关节手算目标；解释零动作为何不是“所有关节零角”；解释命令不变时动作为何仍可变化。\n'''
CONTENT[8] = '''本章把物理状态变成策略和价值网络能使用的输入。目标是手算policy/critic维数、定位每段含义，并解释噪声、缩放和历史的先后顺序；有限步读回用于核对输入接口，不能证明这些信息足以获得某个行走成绩。

## 从任务信息选择观测

速度跟踪需要目标命令、姿态、关节位置/速度和上一动作。policy面向机器人可获得的信息，省略难以直接精确测量的根线速度；critic训练时额外读取仿真真值线速度。critic不是另一套物理环境，两个组从同一副本读取状态。这里的“可测”是设计选择，真实传感器、估计器与延迟仍需另行接入。

实现保持前章命令/动作、三个支撑奖励、超时及确定性reset，只在[observations_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/observations_cfg.py)展开噪声与五帧历史。`ObservationTermCfg`声明函数、参数及处理方式，`ObservationGroupCfg`组织拼接和历史；`ObservationManager`读取声明、解析`SceneEntityCfg`关节索引并执行。`joint_selection()`是本例辅助函数，返回独立选择配置，避免多个观测项共享可变索引；它不是官方观测API。

## 每帧输入及单位

以下顺序就是配置字段的声明和拼接顺序，N表示并行副本数。

| 项 | 原始数据来源与坐标/单位 | 每帧维数 | scale | policy均匀加性噪声 |
| --- | --- | --- | --- | --- |
| `base_ang_vel` | 根角速度，机体坐标，rad/s | 3 | 0.2 | 每元素U(-0.2,0.2) rad/s |
| `projected_gravity` | 世界单位重力方向投到机体坐标，无单位 | 3 | 1 | 每元素U(-0.05,0.05) |
| `velocity_commands` | 命令vx、vy、wz，m/s、m/s、rad/s | 3 | 1 | 无 |
| `joint_pos_rel` | 实际角减默认角，资产关节顺序，rad | 29 | 1 | 每元素U(-0.01,0.01) rad |
| `joint_vel_rel` | 实际关节速度减默认速度，rad/s | 29 | 0.05 | 每元素U(-1.5,1.5) rad/s |
| `last_action` | 动作管理器最近raw动作，无单位 | 29 | 1 | 无 |

policy单帧3+3+3+29+29+29=96；critic在最前增加机体线速度3维（m/s，scale=1），其余同顺序且不加噪声，单帧99。高度扫描器虽然在场景中存在，本例没有观测项引用它，不能把160多个射线高度算进网络维数。

## 处理顺序、默认值与结果

本地v3.0.0实际顺序是函数读状态 → 自定义modifiers（本例无）→ 噪声 → clip → scale → 延迟（本例无）→ 历史 → 组拼接。`UniformNoiseCfg`默认operation为add，给每次计算的每个元素独立采样；`enable_corruption=False`在构造管理器时去掉组内噪声。本例policy为True、critic为False。它不改变物理速度，也不是PPO输出动作所用的高斯探索噪声。

本例没有观测clip，省略的scale等效1；没有通用offset。`joint_pos_rel`的减默认角来自观测函数自身，不是ObservationManager添加的偏置。角速度2 rad/s加0.1 rad/s噪声再乘0.2得到0.42；关节速度噪声最终幅值为±0.075，不能写成scale后仍±1.5。clip若加入则在scale前执行，其边界应按原始单位解释。

scale只改变数值量级；RSL-RL配置中actor/critic的`obs_normalization=False`，没有运行均值方差归一化。即使输入大致落在[-1,1]也不代表进行了统计归一化。

`history_length=5`、`history_order="term"`、`concatenate_terms=True`得到policy `(N,480)`、critic `(N,495)`。排列是同一项的五帧从旧到新连续放，再接下一项：policy先15个角速度值，再15个重力值、15个命令、145个位置、145个速度、145个raw动作。它不是先拼完整96维帧再重复五次；若改为`"time"`，最终维数相同但排列变化，旧权重因此不兼容。

历史每个环境步更新一次，覆盖最近五个采样时刻，首末相隔0.08 s。局部reset只清对应副本缓冲，第一次append用新观测回填其五槽，避免混进旧回合；每次噪声计算都会重新采样，读回一次不保证数值完全相同。`compute_group(..., update_history=False)`读取而不推进缓冲；不要为打印而额外append改变策略的历史。

## 一次只改一个因素

问题一：关闭噪声是否保留维数和项顺序？相同种子与零动作分别用默认参数和`--no_corruption`运行有限步，比较首帧policy与无噪声critic的对应项；注意critic多一个最前线速度项，且两次运行应对齐物理状态，不能拿任意时刻做逐元素差。

问题二：局部reset会不会残留历史？用官方`CircularBuffer`的CPU张量检查复位某行后首帧回填，详细工具归工作记录；运行脚本`--reset_at 10`可观察全量reset后的输入恢复，但它本身不能证明局部复位正确。

练习：从480维输入定位某个膝关节最新角度；手算0.05缩放后的噪声范围；解释换历史排列为何需要重新训练。\n'''
CONTENT[9] = '''本章把“跟踪得好、动作合理、没有摔倒”拆成可检查的评分与终止条件。保留前章五帧观测，在真实Manager-based环境加入G1参照的全部19项奖励，以及低高度、倾斜失败。物理随机化与推扰仍未启用，课程仍为空。

## 目标、函数与管理器的分工

奖励函数读同一环境状态，返回每副本一个值`(N,)`；`RewardTermCfg`选择函数、输入与权重，`RewardManager`每环境步计算加权和。`TerminationTermCfg`描述结束条件，`TerminationManager`分别合并失败和时间截断。任务函数所在`mdp/`只是组织约定，也可以容纳课程、观测或事件函数，框架通过显式函数引用识别它们。

[rewards_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/rewards_cfg.py)主要引用官方`isaaclab.envs.mdp`，平面速度跟踪和滑脚引用官方`isaaclab_tasks.core.velocity.mdp.rewards`；[mdp/rewards.py](../PACKAGE/src/PACKAGE/tasks/velocity/mdp/rewards.py)只保留机械功率、接触步态和摆脚高度三个任务函数及其必要公式辅助函数。没有复制官方全套MDP。

## 19项奖励的公式与输入

表中给出未乘权重的函数值f。令q、qd、qdd为关节角/速度/加速度，q0为默认角，a为raw动作；所有Σ都在该副本的指定关节或刚体维求和。z为世界高度；g为机体坐标单位重力方向；速度v、角速度ω除特别注明外采用机体坐标。每项都返回`(N,)`，正权重鼓励高值，负权重惩罚高值。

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
| `sliding` | 对接触脚求世界水平线速度模长和，m/s；接触由3帧法向力模长最大值>1 N判断 | -0.2 |
| `clearance` | exp(-Σ[(脚世界z-0.1)² tanh(2×脚世界水平速率)]/0.05)，双脚求和 | 1.0 |
| `non_foot_contacts` | 3帧接触法向力模长最大值>1 N的非ankle刚体个数；用正则`(?!.*ankle.*).*`选择 | -1.0 |

`SceneEntityCfg`是官方选择配置，负责按名字解析资产关节/连杆或传感器刚体索引，配置阶段提供名字，运行阶段得到索引。左右脚用`preserve_order=True`确保相位偏置对应左、右脚。接触步态读取`current_contact_time>0`，它与滑脚/非脚接触的1 N判据不同。

步态相位为`((episode_length_buf×step_dt) mod 0.8)/0.8 + offset`再模1，小于0.55期望支撑。命令门控沿参照把m/s与rad/s直接放同一范数，不能自行解释为纯线速度阈值。clearance没有接触筛选、没有命令门控，静止时tanh为0，函数值为1；其中`std=0.05`直接作分母，没有平方。按参照保留这些语义，不凭名称重写成另一种步态或离地奖励。

## 权重、时间和相互影响

环境步奖励是`r = 0.02 × Σ(weight_i × f_i)`；0.02 s来自4×0.005。分项回合累计也乘dt。脚本`reward_rates_0`输出的是`weight×f`，虽然官方方法文档称raw，实际缓存已经加权但尚未乘dt。把这些分项求和再乘0.02才能核对`reward_0`。回合日志的`Episode_Reward/...`还把累计除以最长回合20 s，提前失败时不是除以实际存活秒数。

例：水平速度完全匹配时`track_linear`对单步贡献0.02；存活贡献0.003。高度0.80 m时高度项f=0.0004，贡献-0.00008。机械功率100 W时贡献-0.00004。改变dt既改变积分也改变控制响应，不能只乘一个常数就宣称实验等效。

跟踪希望移动，关节速度、功率和姿态惩罚限制动作；脚抬高可减少拖地却与高度、能耗冲突。总奖励变好可能来自更保守的动作或活得更久，应同时检查速度误差、失败、滑脚和各项贡献。权重是本G1参照选择，不是所有机器人通用标定。

## 失败、超时与自动重置

[terminations_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/terminations_cfg.py)配置三个官方函数。`time_out`的`time_out=True`把它分类为时间截断，达到20 s（1000环境步；具体首次触发依本地计数逻辑）结束；`root_height_below_minimum(minimum_height=0.2)`在世界根z<0.2 m失败；`bad_orientation(limit_angle=0.8)`以机体重力方向计算倾角，超过0.8 rad失败。阈值的等号边界按源码比较运算，不把0.8 rad误当0.8°。

每步先终止、再奖励；结束副本自动reset，返回的观测通常已经是新回合首帧。`terminated`与`truncated`保留本次步的结束信息。RSL-RL通过timeout信息处理价值估计的截断边界；物理失败不应冒充时间截断。若开启末帧观测相关配置，官方环境在reset前保存终态，检查该配置再消费`info`，不要把返回的新初态当失败状态。

## 检查与练习

问题：奖励求和能否与返回值一致？固定状态或首步小动作，读回19项率值，求和乘step_dt；对选定高度/速度项手算。问题：失败与时间截断是否独立？先用配置覆盖把episode缩为0.1 s验证truncated，再在工作记录工具中设置低根高度/倾角检查对应函数，不修改教程默认值。有限检查只能证明接口与算式。

练习：解释clearance静止为何为1；给出一个提高总奖励却降低速度跟踪的可能状态；说明增大控制频率后为什么要重新看动作变化项。\n'''
CONTENT[10] = '''本章让同一个G1环境在不同物理参数、初态和外部扰动下运行。目标是分清“何时采样、采谁、怎么写回、是否持续”，并读回状态与质量；不把随机参数列表当作已经获得鲁棒策略的证据。

## 三类时机与不同随机源

`EventTermCfg`选择函数、时机和参数，`EventManager`在生命周期对应位置调用。startup在场景/资产可用后做一次物理属性初始化；reset只对结束或显式重置的副本操作；interval按环境时间推进定时器，对到期副本操作。本章保留前章完整奖励与失败，新增[events_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/events_cfg.py)中的全部G1参照事件，课程在下一章才打开。

命令采样改变目标；观测噪声改变输入；初态随机化改变回合起点；材质/质量改变物理参数；推扰改变运行中的速度。这些随机源不同，PPO动作高斯分布又是另一层。它们使用环境种子42管理的随机序列，CPU材质采样和设备张量采样可来自不同生成路径；相同种子不保证跨设备/后端逐位一致。

## startup：材质和质量

| 事件 | 采样、对象与操作 | 生效与默认区别 |
| --- | --- | --- |
| `material` | 全部机器人刚体的碰撞形状；64组材质桶，静摩擦U(0.3,1.0)、动摩擦U(0.3,1.0)、恢复系数恒0；每副本每形状随机选择桶 | startup一次，reset不重采样；不是每仿真步连续采一个新摩擦 |
| `torso_mass` | 每副本`torso_link`一个U(-1,3) kg增量，operation=`add` | 相对于首次保存的默认质量，最小1e-6 kg，startup一次；不是最终质量可为-1 kg |

材质`make_consistent=False`不强制动摩擦≤静摩擦。桶是先采出的有限集合，形状选择桶后可以共享材质，因此不能说每个形状的最终参数彼此完全独立连续采样。`num_buckets=64`用于控制唯一材质数量，不是64个副本。地面材质仍为静/动摩擦1.0，组合模式multiply；外观颜色不会改变这些参数。

质量函数支持`add`（默认量+采样量）、`scale`（默认量×采样量）和`abs`（采样量替换，字段名不是replace）。本例只用add。每次调用以首次记录的默认质量为基准，不在上次随机结果上累积。`recompute_inertia=True`使惯量按新/旧质量比缩放，采用几何不变、密度均匀变化的假设；它不是重新识别机器人真实质心和复杂惯量分布。质量/惯量写回使用官方资产接口，CPU属性路径宜放startup，不能无理由移到高频interval。

## reset：起点和物理参数的区别

`external_wrench`对torso的力与力矩范围都是(0,0)，用于清零重置时的外部wrench，不能称为随机推力训练。非零wrench默认坐标/持续方式需查官方函数与`set_external_force_and_torque`实现；本例为零，没有方向与持续冲量可讨论。

`reset_root_state_uniform`对本次env_ids采样x/y各U(-0.5,0.5) m，加到默认根位置与该副本环境原点；yaw U(-3.14,3.14) rad，roll/pitch未提供按0处理，z未提供保留默认0.8 m加地形原点高度。根速度六分量给(0,0)，相对默认速度加零，因此本例复位后静止。姿态使用3.0的xyzw四元数；不要直接把yaw数值当四元数。它直接写物理根状态，不是在下一步给策略一个移动指令。

`reset_joints_by_scale`对本次副本的每关节分别采位置倍率U(1,1)、速度倍率U(-1,1)，乘各自默认状态，再将位置裁剪到soft_joint_pos_limits、速度裁剪到±soft_joint_vel_limits，最后分别写关节位置和速度。位置倍率恒1，所以本例不随机关节角；默认关节速度全为0，0乘任意倍率仍为0，最终速度不是U(-1,1) rad/s。这个配置虽然包含随机采样，并没有产生非零初始关节速度。需要加性速度随机应另选offset函数并论证，不能悄悄改参照语义。

reset只改状态，材质/质量不随之恢复或重采样。显式`env.reset()`通常复位全部副本；环境自动reset只传入结束副本。避免把未结束副本一起手动重置，从而破坏并行回合统计。

## interval：实际是世界速度增量

`push_by_setting_velocity`名称和docstring可能使人误以为替换速度；本地源码明确执行`vel_w += sample`，再`write_root_velocity_to_sim_index`。本例每副本每5 s到期一次，x、y各采U(-0.5,0.5) m/s增量，世界坐标；未给z/roll/pitch/yaw的增量为0，相应已有速度保持。不是机体前向推，不是把最终速度限制在±0.5 m/s。

例如原世界vx=0.8、采样Δvx=-0.2，写回vx=0.6 m/s。它在事件发生时瞬时改变根速度，没有持续施力时长；受扰后的速度如何演化由PD、接触和物理决定。interval_range_s=(5,5)固定，各副本有自己的定时器，重置/全局时间配置及当前计时状态影响实际触发；本例未启用全局共享时钟，不能用墙钟每5秒理解。

## 读回与对照

脚本输出全部刚体质量`body_mass_kg_0`，按`robot.body_names`定位torso；也输出世界根速度。运行至少251步（5.02 s）才覆盖第一次5 s区间，并看具体事件计时；无训练输入可能提前失败，单凭相邻低频打印的速度差不能准确恢复采样Δv，因为期间还发生物理、自动reset和命令更新。要证明增量而非替换，应在工作记录的隔离检查中固定输入、直接调用事件并立即读回写入状态，控制中间物理步为零。

对照问题：同一环境reset前后材质/质量是否相同，根xy/yaw是否变化，关节速度是否仍0？一次只改reset时机，保留seed与资产。脚本`--reset_at 10`给出一个全量reset观测点；它不会自动验证局部副本和摩擦桶粒度。核对材质要读取物理碰撞形状材质接口，不能只打印配置范围就宣称采样成功。

练习：区分质量add与根速度add各自基准；计算默认0.3 rad膝关节在倍率1下的初态；说明把推扰改为世界恒力时还必须指定哪些持续与坐标参数。\n'''
CONTENT[11] = '''本章根据进展调整速度范围与地形等级。目标是解释评分、严格阈值、更新时机、范围上限和边界；“课程配置存在”和“已经学会复杂地形”分别验收。本章组合07—10全部机制，并启用G1参照的两项课程，最终任务功能语义与独立G1参照一致。

## 随机化与课程

随机化在给定分布内提供变化，课程根据历史表现改变任务范围。`CurriculumTermCfg`保存函数及参数，`CurriculumManager`在需要重置副本前调用；本例课程读上一回合奖励和位移，再由事件复位身体、命令管理器重新采样。因此必须先使用当前回合数据评分，不能先清奖励再计算课程。

[curriculum_cfg.py](../PACKAGE/src/PACKAGE/tasks/velocity/config/g1/curriculum_cfg.py)把官方`terrain_levels_vel`和本例[lin_vel_cmd_levels](../PACKAGE/src/PACKAGE/tasks/velocity/mdp/curricula.py)交给管理器。`env_cfg.py`根据地形课程项是否为空，将地形生成器`curriculum`设True。函数返回标量张量作为日志状态；它们的主要副作用分别是修改命令配置和场景原点。

## 线速度课程的实际规则

该函数输入env、正在reset的env_ids、命令名、奖励名、threshold和increment。它读取`reward_manager._episode_sums["track_linear"]`中本次reset批的累计（已经含weight×dt），对这些副本取均值，再除最长回合20 s，得到score。它不是全4096副本长期滑动平均，也不是实际存活时长归一化。

只有同时满足以下两条件才扩展x、y速度范围：

```text
common_step_counter % max_episode_length == 0
score > reward_cfg.weight × 0.8
```

本例20/0.02=1000步；成绩严格大于0.8才更新，等于不更新；非1000步边界即使成绩高也不更新。提前结束回合因累计短且仍除20 s，成绩可能较低。各副本在同一总步边界结束的批次决定该次成绩，不能把它描述成“每个回合成功就升级”。读取`_episode_sums`是参照保留的内部字段依赖，框架升级时必须复核。

每次更新把x、y下界各减0.1、上界各加0.1 m/s，再逐元素clamp到自己的limit_ranges。初值x/y都是[-0.1,0.1]；第一次成功扩展到[-0.2,0.2]；x最终[-0.5,1.0]，y最终[-0.3,0.3]。它们在全环境共享一份命令配置中更新，影响下一次命令采样，不立即把已缓存的所有命令改掉。返回x上界用于记录。yaw训练范围始终[-0.1,0.1] rad/s，没有偏航课程，不能因limit yaw为[-0.2,0.2]就声称训练会自动达到它。

`play_mode()`按参照让ranges直接等于limit_ranges，因此play使用更宽yaw和完整xy上限；这是显式模式选择，不是课程已经学到上限的证据。训练与play不能只按任务ID相同就假定命令分布完全一致。

## 地形课程的评分和边界

官方`terrain_levels_vel`对本次env_ids计算根世界xy与对应场景原点xy的距离d，和“命令水平速度模长×最长20 s”的距离期望。升降规则为：

```text
move_up   = d > terrain_size_x / 2 = 4 m
move_down = d < ||command_xy|| × 20 × 0.5，并且没有move_up
```

距离恰好4 m不会因升档规则升级；降档也用严格小于。升档优先。函数使用最后一次缓存命令，并没有积分整回合变化命令，因此10 s重采样情形的期望距离是参照近似，不应重述为真实命令积分。课程按副本调整terrain_levels和env_origins，不改变机器人几何。

本例9行×21列，每块8×8 m，初始最大等级8。等级最低夹到0；超过最高行时，官方`update_env_origins`会重新随机分配到合法等级，而不是无限增加或永远停在8。地形列分配和合法原点由TerrainImporter保存。函数返回的是所有副本等级均值，虽然本次只更新env_ids；不要把该标量看作单个副本等级。

当前生成器只有MeshPlaneTerrainCfg平面，difficulty_range虽然为(0,1)，各等级仍为平地。等级变化只移动到其他平面原点，不产生台阶、坡地或坑洼。因此本课程能演示难度更新接口，不能作为崎岖地形训练结论。以后换复杂子地形应另行设计资产/高度奖励/观测和安全边界。

## 验收设计

先做不用GPU的阈值测试：固定总步边界1000，给score=0.8和0.81，确认前者不变、后者扩0.1；score=0.81但总步999也不变；在上限再给高分确认clamp；确认yaw未变。详细隔离测试位于工作记录，直接执行本例课程函数，不在学习工程增加一套课程统计或测试CLI。

真实有限步运行只负责读回课程注册、命令范围、终止与课程日志。未训练机器人短跑数十步几乎不能证明成功课程会触发；更不能拿课程名称或平均等级曲线声称策略学会了复杂地形。要看真实训练进展，专题12继续读取分项奖励、速度误差、失败和课程范围；专题13用相同命令条件和每副本相同完整回合配额做评价。

练习：手算从初始范围到最终x/y上限至少各需几次成功更新；解释不在1000步边界结束的高分回合为何不扩范围；给出移动4.1 m但目标期望距离更长时实际升降结果。\n'''
for number, topic, package, task_id, title in CHAPTERS:
    intro = f'# {number:02d} {title}\n\n'
    body = CONTENT[number].replace('PACKAGE', package)
    runtime = f'''\n## 从工作区根目录运行

本章的`scripts/inspect_task.py`是教学有限步脚本，先按任务ID加载配置，再调用官方`launch_simulation`启动所需运行时，最后由`instantiate(cfg)`调用`cfg.class_type(cfg)`构造`ManagerBasedRLEnv`。配置类与torch在文件头部导入，运行对象在launch后创建；没有另写物理后端循环。`--viz`由官方启动器提供，`none`关闭显示，`viser`开启官方默认浏览器查看器；两种选择共用同一环境和步进流程。

首次接入本章包做可编辑安装；已安装后源码修改直接生效。`--no-deps`复用现有依赖和构建工具，不升级仿真环境。`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`CUDA_VISIBLE_DEVICES=7`选择物理GPU7，进程内`cuda:0`对应这张卡。运行前先检查GPU负载；不要因本次验收临时选卡改变教程习惯。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/{topic}/{package}
python topics/{topic}/{package}/scripts/inspect_task.py --help
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/{topic}/{package}/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --action_amplitude 0 --viz none physics=isaacsim_physx
```

`--num_envs`是副本数，`--steps`是本脚本最多环境步数；20步=0.4 s仿真时间。`--action_amplitude`是全部关节同一正弦raw动作的幅值，默认0.1，频率1 Hz；这是接口实验输入。`--reset_at 10`在第10环境步之前额外全量reset一次，省略为-1不额外reset；自动终止复位仍由环境执行。`--no_corruption`在管理器构造前关policy噪声。末尾`physics=isaacsim_physx`是官方配置覆盖语法，指定本机PhysX后端。脚本打印首步、每50步及末步数据，然后关闭环境并退出；不保留本次查看器服务。

可视化时把同一命令的`--viz none`改为`--viz viser`，给足例如`--steps 1000`以留浏览器连接时间；服务器终端给出监听地址。端口转发沿环境章说明，Ctrl+C退出会执行清理。不能用0.4 s短脚本未连接上浏览器就判定Viser不工作。

训练和回放入口分别为[train.py](../{package}/scripts/train.py)、[play.py](../{package}/scripts/play.py)，仅转交官方`run_train_cli`/`run_play_cli`；不会在本章重复构造wrapper、runner或learn。可以先用`python topics/{topic}/{package}/scripts/train.py --help`查看官方选项，任务选`--task {task_id}`，`--rl_library rsl_rl`。PPO学习、权重兼容与回放契约到12/13展开；本章检查不要求训练。

## 源码入口与验证范围

配置组合见[env_cfg.py](../{package}/src/{package}/tasks/velocity/config/g1/env_cfg.py)，注册见[config/g1/__init__.py](../{package}/src/{package}/tasks/velocity/config/g1/__init__.py)。Python包名负责模块寻址，任务ID负责Gym注册查找，目录名仅用于组织。模型及相对依赖、来源与哈希清单见[assets/data](../{package}/src/{package}/assets/data/g1_29dof/来源说明.md)，与其他章节无运行时导入关系。

具体接口以本地v3.0.0源码为准：[ManagerBasedRLEnv](../../../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py)、[管理器](../../../IsaacLab/source/isaaclab/isaaclab/managers/)、[官方MDP](../../../IsaacLab/source/isaaclab/isaaclab/envs/mdp/)。本章新增机制的核对入口在下表。

| 本章重点 | 本地源码 |
| --- | --- |
'''
    sources={7:[('速度采样','envs/mdp/commands/velocity_command.py'),('动作处理','envs/mdp/actions/joint_actions.py')],8:[('观测顺序与历史','managers/observation_manager.py'),('历史缓冲','utils/buffers/circular_buffer.py')],9:[('奖励dt与累计','managers/reward_manager.py'),('官方公式','envs/mdp/rewards.py'),('失败与超时','envs/mdp/terminations.py')],10:[('事件与推扰/重置','envs/mdp/events.py'),('时机调度','managers/event_manager.py')],11:[('课程调度','managers/curriculum_manager.py'),('原点与等级边界','terrains/terrain_importer.py')]}
    for label, path in sources[number]:
        runtime += f'| {label} | [源码](../../../IsaacLab/source/isaaclab/isaaclab/{path}) |\n'
    runtime += '\n当前交付先完成教程和实现，再进行语法、配置与有限物理验收。实际运行结论由统一验收回填；未记录日志前不把预期维度或公式推导写成实测值。有限步通过也不代表策略已学会行走，章末练习需读者独立完成。\n'
    (ROOT / 'topics' / topic / 'docs' / f'{title}.md').write_text(intro+body+runtime)
print('Wrote 5 complete chapter tutorials')
