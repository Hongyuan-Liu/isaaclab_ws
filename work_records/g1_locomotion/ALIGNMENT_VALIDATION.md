# 功能基准修正与验收

> 历史验收记录：以下描述验收当时的实现。当前架构与运行状态见[STATE](STATE.md)；旧代码备份和过时验证产物已按用户要求清理，保留日志用于核查当时结论。

用户澄清：不合理实现指架构/代码组织/职责，功能以宇树为准。此次只恢复已有G1训练/play语义并适配相关工具，不增加MuJoCo或实机部署。工程位置保持pro/g1_locomotion。

## 实现与基准

- 参考unitree_rl_lab提交4960b84的G1配置、实际MDP函数、资产、PPO和训练入口；额外只读检查旧工作区isaaclab/VERSION=2.3.0及其官方事件/观测/奖励源码。旧工作区未写入。
- 恢复原摆脚exp(-sum(error²*tanh(2*speed))/.05)、原步态三分量命令norm门控与相位计算顺序；保持19项及权重。
- 恢复scale重置，默认零关节速度仍零；make_consistent=False；root yaw±3.14；零外力事件及原刚体阻尼/速度参数。两版push_by_setting_velocity源码均为叠加随机速度增量，修正了先前“绝对速度设置”的错误解释及验收断言。
- 恢复默认仿真关节顺序、动作与目标不额外裁剪；部署文件另列SDK映射。保持实际机械限位、软限位奖励、电机和PD。
- 恢复按global_step整除max_episode_length检查当前reset批的线速度课程，不累积异步窗口；公开累计分数替代私有reward_buffer访问，数值规则不改。
- 恢复9×21、8m×8m平地生成器与地形原点/等级课程、高度扫描器；扫描仍不进入观测。play改为2×10/默认32副本/完整上限，训练init_at_random_ep_len=True。
- 简单地面颜色/天空外观保留本地配置，不新增在线贴图；当前策略没有相机输入。评估、统计和检查点校验为外围工具，不更改训练规则。
- 删除不再使用的额外reset事件文件、裁剪常量与异步窗口逻辑；现有模块边界保留。AGENTS追加长期要求。

## 先失败后修正

- alignment_red.log：5项明确失败，复现原公式、命令门控、零默认速度、课程、动作/play差异；修正后alignment_green及完整unittest通过。
- 完整旧测试曾有2失败/7接口错误，均因保留了已撤销设计的断言。按新基准更新，未隐藏；alignment_suite_initial.log保留原输出。
- 独立只读审核发现地形生成器会原地把子地形size解析为8×8，以及InteractiveScene会写terrain.num_envs/env_spacing，原生snapshot因此被误拒。alignment_snapshot_red.log复现；显式固定实际子地形尺寸、只归一化scene托管字段，并允许play的地图行列变化。geometry/material/sensor/robot/action/network继续严格检查。
- 独立审核还指出评估wz范围未覆盖play上限及无用裁剪常量，均已修正。没有再次启动重复审核。

## 当前验证

- alignment_unit.log：23项unittest通过。alignment_pytest.log记录已有环境没有pytest，未安装依赖，改用本项目完整unittest发现。Ruff和Python编译另验。
- alignment_differential.json：从宇树实际源码提取两纯张量奖励，1000输入，摆脚/步态maxerror均0。
- alignment_inspect/alignment_mechanisms.log：GPU6，浮动G1、29关节，480/495观测；材料/躯干质量随机、自碰撞、PD/电机限制；重置qd=0；90步、5次重置，ray_hit_shape(4,187,3)，历史5.364e-7；raw±100目标不额外裁剪，真实末步快照，速度增量在±.5m/s。
- alignment_train_final.log：GPU7，128×24×10=30720环境转换；checkpoint为2026-11-09_10-27-55_upstream_baseline/model_9.pt。
- alignment_validation/alignment_resume.log：原生续训iter9→10，优化器step200→240，32副本2轮。
- alignment_evaluate/alignment_results.json：4副本各1完整回合，initial/pd/trained分别独立进程，同条件/seed。平均存活1.295/1.205/1.140秒，各4失败，没有通过站立或行走验收。
- alignment_viser_training_check/alignment_viser_play_check.log：官方train/play分别16/4副本，HTTP200，36机器人网格、动态姿态/世界分布；实际Reset继续步进，SIGINT0，端口8082/8081释放。
- alignment_export.log：480样本/8重置，history4.768e-7、JIT7.451e-8、ONNX1.192e-7、target0；exports/20261109T103259_274925Z。网络与接口按训练顺序，SDK映射单列，schema2。
- alignment_old_checkpoint_rejected.txt：旧自改功能配置的model99被明确拒绝，避免误当成当前基准。

## 交付边界

训练配置及核心公式以宇树为准；不声称不同Isaac Sim/PhysX/RSL-RL版本逐位相同，不承诺旧版RSL-RL权重格式兼容，不把当前短验证当训练成功。sim2sim、实机、遥控与部署状态机未新增。模型、框架、旧工作区和既有环境保持原范围。

最终检查：23项unittest通过，Ruff/编译通过，37本地链接无断链，导出当前源码/网络哈希及训练/SDK映射核对通过，4层USD与来源逐字节相同；301既有包版本不变，仅原有新工程包，框架v3.0.0工作树干净。.runtime保留，setup不存在。所有本次测试服务退出，GPU均1MiB/0%。初次机制检查曾以绝对速度误断言推扰失败，查明两版官方源码均用增量后更正验收并通过；不是修改训练推扰功能。
