# 专题07 PPO训练、日志与续训实施计划

> 按已批准专题路线和用户本轮实施要求，使用executing-plans在当前工作区逐项执行，最后做独立复核。不创建提交；所有工作记录在本目录。

**Goal:** 创建独立g1_standing_training工程，接入真实RSL-RL PPO，解释并验证采样、网络更新、日志、检查点与兼容续训。

**Architecture:** 官方External/Blank生成，独立复制06的模型、资产与任务。scripts/train.py显式展示cfg→launch→instantiate→RslRlVecEnvWrapper→OnPolicyRunner→load/learn。agents/rsl_rl_ppo_cfg.py定义网络和优化参数；experiment.py集中处理运行目录、配置快照和任务契约，不包装物理或训练循环。

**Tech Stack:** 本地IsaacLab v3.0.0、已有Conda isaaclab-3.0、IsaacSim6.2/PhysX、RSL-RL5.5.1、PyTorch、官方Viser。GPU7/cuda:0；开始时全部GPU空闲、8080/8081均空闲。

**Spec:** [专题规划](../topic_projects/专题规划.md)第07项；[专题编写规范](../../topics/专题编写规范.md)；06现有12动作/80观测/10s浮动G1任务。只推进07，不创建08。

## 全局约束

独立工程topics/07_ppo_training/g1_standing_training与docs并列，不跨专题运行导入。模型字节/来源沿用，不恢复已删除本地来源路径句。只--no-deps安装新包。所有导入在头部，配置的class_type/instantiate延迟构造运行类，不提前导入USD。复用官方任务、wrapper、runner实现，无自编PPO/后端/重复物理流程。一个训练入口可选Viser。原有环境与进程保留，.runtime保留、setup不创建、旧工作区不修改。按中国时区写运行时间目录，日志在工程内部logs/；验证日志在work_records/。

## 关键选择与审查点

- 保持06环境、默认PD、奖励和扰动一致；训练参数默认128副本、24采样步、300轮，actor/critic各128×128 ELU，actor高斯初始std=.5、观测归一化，PPO学习率1e-3/epoch5/minibatch4。raw动作经wrapper裁到±1，再由动作项转换/限制rad目标。具体值在首次训练前记录，可按证据修改但不能静默改变任务。
- 不经注册隐藏构造；可选ID G1StandingTraining-Stand-G1登记环境及RSL配置。train直接导入两份配置；文件头部安全导入RSL runner/wrapper，实际环境通过instantiate在launch后创建。
- 固定seed42；init_at_random_ep_len=False，避免首批统计混入虚构回合时长。观察日志不等于严格评估；学习检查另用每副本相同完整回合配额，初始策略/训练策略/零动作PD三组条件一致。
- 保存env/agent配置快照、模型哈希、运行元数据、任务/网络契约及源代码快照。续训先校验父目录契约，再strict加载actor/critic/optimizer和iteration。仅允许副本数/设备/seed/本次轮数/显示/日志位置变化；修改任务或网络应新实验。完整目录随检查点保留，不支持裸外部权重冒充续训。
- 本地runner检查点iter是最后完成的0基索引。load后加1，learn参数表示本次额外训练轮数，新增运行目录不覆盖旧实验；例如3轮ckpt iter2，再续2轮从3到4。
- 检查点不保存物理现场、随机数完整状态或采样缓存；重启环境继续优化，不宣称逐比特恢复。Ctrl+C保留最近已完成的周期检查点，不把半轮状态保存成完成。

## Task1 工程、训练入口、教程

- [x] 保存依赖快照，先写实际训练/续训验收并运行，确认缺少入口时失败。
- [x] 官方生成Blank工程并独立复制06所需模型/任务，唯一包名和任务ID。
- [x] 实现PPO配置、实验记录/契约与显式train.py；注释按“参数含义+本例值+效果”适度书写并对齐。
- [x] 先写教程：总体职责→环境/算法配置→采样更新→wrapper/runner/learn调用→日志→检查点与续训→命令；再GPU验证。

## Task2 真实验证与学习检查

- [x] 小规模新训练：16副本3轮×24步，actor权重确实变化，TensorBoard有有限损失、日志和model_2.pt；新训练完成轮数3。
- [x] 从model_2.pt续2轮：optimizer状态/学习率加载、起始轮次3、结束4，模型变化、原文件不被覆盖；任务或网络契约不匹配及缺失元数据时在启动前拒绝。
- [x] 有意义训练：默认规模至少300轮，核查回报/回合长度与有限性；若未显示学习据实分析，不仅交付短管线。
- [x] 每副本相同完整回合配额比较初始网络、训练后网络、零动作PD，记录均值与边界，不用不等配额平均或仅奖励曲线宣称学会。
- [x] 同一训练入口Viser8081检查HTTP/真实网格与位姿/训练更新/关闭清理；none不启动服务。

## Task3 交付

- [x] 发现任务、帮助与非法参数、Python/Bash/文档链接、模型哈希、仅新增包及源码不改检查。
- [x] 独立只读复核，修正重要问题；真实结果补教程，更新导航/06下一章链接/规划状态。
- [x] 停止本次测试进程和服务，保留训练结果，完成VALIDATION与计划勾选。

## 决策记录

Ruling: 本工作区根不是Git仓库，各专题为独立生成工程；按用户指定位置实施，不另开工作树或提交。技能默认计划路径由用户work_records要求覆盖。路线与本轮实现授权已明确，不重复请求审批。

Ruling: 首次续训验收暴露JSON列表与内存tuple比较不相等；统一build_contract返回为JSON规范表示，保留失败日志并重跑匹配/拒绝/真实续训。

## 完成结果

真实3+2轮续训、128×300轮训练及等配额三组完整回合检查通过；训练后平均9.8075s，28/32达到10秒上限，仍有4次失败。Viser/TensorBoard真实HTTP与数据检查及关闭通过。详见[VALIDATION.md](VALIDATION.md)。源代码复核发现的契约序列化P1已修复并复测。
