# 专题09验证记录

2026-11-09，已有Conda/Python3.12、IsaacLab本地v3.0.0、IsaacSim6.2/PhysX、RSL-RL5.5.1。开始时所有GPU空闲；本次测试GPU7/cuda:0。

## 生成与实现

官方External/Blank生成，独立复制前章必要模型与实现，仅--no-deps接入新包。不跨专题运行导入，不修改旧工作区/官方源码/.runtime，不创建setup。缺少09训练入口时before.log明确失败。

新增UniformVelocityCommand、85维观测、ContactSensor及跟踪/双足单支撑奖励。保持原机器人和12维动作；关闭外推扰以限定前向任务。训练范围.2–.3m/s，10%停止；评估显式固定0/.2/.3m/s。

首次smoke因SceneEntityCfg中slice不能JSON序列化失败，保留smoke_slice_failure.log。增加仅针对slice的显式记录，未知类型仍报错，随后smoke3轮通过、actor参数确实变化，保存model_2.pt。

## 机制检查

mechanisms.log：实际观测(4,85)、动作12；左右足名left/right_ankle_roll_link，力张量(4,2,3)；20步零动作后四副本双脚接触，二值观测与力范数>1N一致。命令观测列与CommandManager相等；官方速度核与手算exp(-error²/.15²)一致。只更新/重采样命令不改变根COM实际速度。

## 复核与CPU边界

独立只读复核确认接口/维度/时序与本地实现一致，发现两项P2并修复：回放手动Reset不一定提供final_obs，故play不采集正式回合统计；正式评估检测done中非自然reset_buf行即作废。更换seed续训可能错用新随机网络作为原始基线，故run.json保存并继承initial_policy_seed，评估使用其重建初始策略。

cpu_final.log检查不同完成频率仍等回合配额、done行使用旧final_obs速度与接触、平均速度/RMSE/单脚比例、旧80维契约拒绝、非法参数与帮助。新增手动Reset和原始seed传承回归包含在同一CPU工具中。

## 正式训练与评估

500轮训练已完成，train_500.log与trained_result.json保留完整路径，共3,072,000条交互。learning_analysis.log检查actor/critic张量及500轮损失/学习率/std有限；learning_summary.json与learning_curve.png记录趋势：回报前20/后20=0.7482/35.6256，回合秒数1.0840/9.9607，官方XY平均误差.2767/.0395。

正式evaluation_results.json：每种速度0/.2/.3、每种控制器initial/pd/trained分别独立进程，16副本各2回合。全部quota严格相等。训练策略：

| vx命令 | 平均vx | RMSE_x | RMSE_y | RMSE_yaw | 单脚比例 | 超时/失败 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | .000579 | .019272 | .013590 | .064123 | 0 | 32/0 |
| .2 | .217236 | .023743 | .014225 | .250400 | .370125 | 32/0 |
| .3 | .291202 | .022362 | .015847 | .233097 | .496563 | 32/0 |

initial/PD三目标均32失败，平均1.14–1.16秒；其前向速度来自短暂跌倒过程，不是完成命令。前向RMSE范围.369–.551。原始eval_*.log及各工程reports保留逐回合记录。当前结果证明有限条件下前向分量改善，并有接触阶段切换；残余偏航.23–.25rad/s、未测累计heading和足滑，不能宣称完美直行/标准步态或长期、实机鲁棒性。

resume.log：从smoke的model_2再训2轮（编号3、4），环境seed7，optimizer_restored=true，run.json.initial_policy_seed=42。cpu_final.log另有原始seed谱系测试。

viser_checks.log：实际HTTP200、36形状节点、4实例世界分布与实际二进制位姿变化；发送真实Reset Episode GUI消息后继续回放，无final_obs错误。SIGINT退出0，8081释放。训练none不启动服务。

静态结果见static.log，最终源代码/契约、完整回合、权重、指标与进程/端口检查见final_checks.log和cleanup.log。仅新增g1_velocity_tracking包，299个已有包版本保持，四层USD与源字节一致，官方源码与旧模型工作树保持干净。
