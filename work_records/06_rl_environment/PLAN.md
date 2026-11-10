# 专题06：Manager-based G1站立环境实施计划

> 按既定专题规划与用户本轮授权实施，inline执行，最后独立只读复核。不创建提交；计划、验收工具、原始日志在本目录。

**目标**：把05场景组织为真正的ManagerBasedRLEnv，tasks中明确写出动作、观测、奖励、终止、重置与小扰动。学习实际执行机制，验证零/随机动作和自动局部重置，不提前PPO训练。

**依据**：[专题规划](../topic_projects/专题规划.md)专题06、[编写规范](../../topics/专题编写规范.md)及用户本轮实施要求。

**结构**：`topics/06_rl_environment/docs/把G1站立写成强化学习环境.md`与官方External/Blank工程g1_standing_env并列。assets/g1.py + data放独立本地浮动G1；tasks/standing/config/g1/env_cfg.py放场景与管理器配置；tasks/standing/mdp/standing.py放本例重置、推扰动和水平速度奖励函数；scripts/check_env.py显式cfg→launch→instantiate→reset→step→close。任务注册是可选查找入口，不用它掩盖主线构造。

**技术**：本地v3.0.0、已有Conda isaaclab-3.0 / Isaac Sim6.2 PhysX、GPU7/cuda:0，官方Viser。复制已核验四层USD，哈希保持；仅本包--no-deps可编辑安装。

## 任务契约（实现选择）

- 浮动根、初始pelvis z=.8m，微蹲默认关节姿态参考同源Unitree配置：髋pitch-.1、膝.3、踝pitch-.2，肩pitch.3、左右roll±.25、肘.97、腕roll±.15，其余0。使用隐式PD，所有关节明确配置增益，保留USD力矩/速度限制；不复制05的演示增重。
- 动作12维：按明确顺序左右各hip_pitch/roll/yaw、knee、ankle_pitch/roll，默认位置+0.25×raw_action；使用官方JointPositionActionCfg，clip是转换后rad目标限幅，不能说成raw动作归一化。其余17关节由reset写入默认PD目标。
- 观测policy共80维，固定顺序：高度1、机体COM线速度3、机体角速度3、归一化重力方向3、全29关节相对默认角度29、速度29、上一步动作12。无噪声、拼接，单位/缩放逐项交代。
- sim.dt=.005，decimation=4，环境步.02s；episode_length_s=10。render_interval=4。主循环只env.step，环境内部做动作管理、物理子步、终止、奖励、局部复位、interval事件和观测。
- 奖励：存活+1；倾斜平方-2；高度误差平方-20（目标.8m）；水平速度平方-.5；角速度xy平方-.1；动作变化平方-.01；终止-10。RewardManager返回sum(weight*term)*step_dt，不能漏时间缩放。权重是本节初始任务设计，不宣称已调优。
- 终止：根低于.5m或倾斜>0.7rad；超时为独立time_out项，10s。Same-Step autoreset，返回done行观测属于新回合；compute_final_obs=True保留本步旧终态观测，必须结合done掩码读取。
- 自定义reset事件显式恢复根世界位姿（默认局部位置+env_origins）、COM速度、全关节状态与三类目标，root xy±.02m采样。小扰动每副本2–4秒采样给COM世界xy速度加uniform±.25m/s，不称真实力/冲量施加。
- 注册唯一ID G1StandingEnv-Stand-G1，未添加算法配置；primary入口直接导入配置并instantiate，注册只作可选发现。

## 全局约束

所有导入在头部；运行实现用官方class_type/instantiate在启动后加载，TYPE_CHECKING类型注解，不提前USD或ManagerBasedRLEnv运行导入。一个场景与流程可选Viser。保留.runtime，不重建setup，不改旧工作区/官方源码/前章运行代码，独立模型及配置，不跨专题运行导入。详细验证日志不放学习目录。

## 任务与验收

- [x] 保存依赖快照，编写真实环境机制验收（未实现时失败），官方生成Blank并复制模型/来源。
- [x] 实现资产、任务配置/函数、可选注册与check_env入口。先完成概念→职责→接口→调用链→命令的教程，再GPU运行。
- [x] 零动作、随机动作各4副本300环境步：实际floating、动作12/观测80，数据有限，物理步=环境步×4、正确清理，不把零动作当无驱动或已学站立。
- [x] 定向机制验收：大raw动作按处理后clip生效；非策略17关节目标保持默认；公开管理器读取逐项奖励率并重建dt缩放奖励；强制env0跌倒+env1超时，核对terminated/truncated、自动重置及其他行计数不被清零、返回终态/新回合观测；EventManager触发interval时核对速度命令增量（速度增量单位，不称力）。
- [x] 注册发现、帮助/非法参数、语法/源码路径/链接/模型哈希/依赖不变检查；独立复核实际源码机制。
- [x] Viser8081验证多副本模型/位姿与环境交互、中断释放，只停本次服务；补真实结果/局限与导航。

## 审查重点

观测与动作顺序、单位和数据shape；未控制关节初始化目标；clip作用位置；奖励dt与终止先后；Same-Step返回观测属于新回合；partial reset必须写根origin和速度与目标，不能只scene.reset；归一化重力方向不是9.81加速度；注册不自动训练。旧Unitree配置仅只读参考，不导入其模块或修改旧目录。

## 交付结果

全部验收已完成，见[VALIDATION.md](VALIDATION.md)。两组300环境步均正常退出；默认PD各副本失败5次，未宣称策略有效。定向失败/超时局部重置、终态观测、奖励dt和速度扰动通过；官方Viser二进制网格/位姿与SIGINT清理通过。独立复核发现的Blank注册测试已修复，使用现有Python直接调用通过。静态检查13个Python文件、15个框架引用、64个文档链接；新增包仅g1_standing_env，296个原有包版本不变。
