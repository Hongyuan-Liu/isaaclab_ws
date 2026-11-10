# 专题07实施与验证记录

日期：2026-11-09（Asia/Shanghai）。入口：[用PPO训练G1站立并保存实验](../../topics/07_ppo_training/docs/用PPO训练G1站立并保存实验.md)。

## 环境与范围

本地官方v3.0.0，已有Conda isaaclab-3.0 / Isaac Sim6.2 PhysX / RSL-RL5.5.1。开始时GPU0–7均仅1MiB、0%负载，8080/8081空闲；本次全部GPU验证使用物理GPU7，进程内cuda:0。

官方External/Blank创建g1_standing_training，见[generation.log](generation.log)；只安装新包--no-deps，见[install.log](install.log)。独立复制06模型、资产与任务，不跨专题运行导入、不修改旧工作区/框架。保持06的80观测、12动作、PD、奖励、扰动与10s回合，PPO wrapper新增raw动作±1裁剪。

## 先失败再验证

[check_training.py](check_training.py)先在缺少train.py时失败，见[training_before.log](training_before.log)。完成教程与实现后，真实3轮新训练通过，但首次续训被契约比较误拒：内存tuple经过JSON落盘变为list。该问题也被独立只读复核确认；保存[training_contract_failure.log](training_contract_failure.log)、[resume_contract_failure.log](resume_contract_failure.log)，在build_contract中统一JSON表示后重跑通过。

复核对照本地RSL-RL源码，确认load恢复模型、归一化、优化器和learning_rate，检查点iter为已完成0基编号，下一轮应加1，learn参数表示本次额外轮数。未发现其他阻止交付的问题。详细规划见[PLAN.md](PLAN.md)。

## 小规模训练与续训

[training_checks.log](training_checks.log)、[smoke_results.json](smoke_results.json)：16副本、24采样步，先新训练3轮，再从model_2.pt继续2轮。实际结果：

| 项目 | 新训练 | 续训 |
| --- | --- | --- |
| start_iteration | 0 | 3 |
| last_iteration | 2 | 4 |
| completed_iterations | 3 | 2 |
| actor_changed | true | true |
| optimizer_restored | false | true |
| 检查点 | model_2.pt | model_4.pt |

actor参数确实变化且有限；保存的optimizer状态非空。TensorBoard中Loss/value、Loss/surrogate、Loss/learning_rate、Policy/mean_std各有3轮有限数据。新建续训运行目录，原检查点保留。实际自适应学习率在小规模训练后为1.5e-5，续训READY日志恢复该值，而非重新采用1e-3。

原始[smoke.log](smoke.log)、[resume.log](resume.log)。这一步只证明管线，不代表任务能力。

## CPU检查与日志网页

[cli_contract.log](cli_contract.log)：帮助、8种非法参数均在Kit启动前退出；相同契约接受，修改seed/设备/副本数/本次轮数接受；修改奖励或网络结构拒绝，缺少contract.json拒绝。项目唯一注册测试函数通过，官方list_envs找到G1StandingTraining-Stand-G1及rsl_rl配置。

[check_tensorboard.py](check_tensorboard.py)在6007端口启动真实TensorBoard，HTTP200、scalar plugin实际返回Loss/value等标签；停止后退出码0且释放6007，见[tensorboard_checks.log](tensorboard_checks.log)。TensorBoard是日志查看服务，不是仿真串流。

## 学习与可视化

128副本300轮、24环境步/轮，共921600条交互数据，约7分15秒学习循环（不含启动）。正常保存model_299.pt；actor/critic张量与300轮Loss/value、Loss/surrogate、Loss/learning_rate、Policy/mean_std全部有限。见[standing_300.log](standing_300.log)、[learning_analysis.log](learning_analysis.log)、[learning_summary.json](learning_summary.json)。

训练前20个已记录回合统计点/最后20点：平均回报0.150343→4.131646，平均回合时长1.12575s→5.50725s。诊断图[learning_curve.png](learning_curve.png)，原始[learning_scalars.csv](learning_scalars.csv)，由[analyze_training.py](analyze_training.py)生成。

[check_learning_runtime.py](check_learning_runtime.py)在三个独立进程中调用同一个[check_policy.py](check_policy.py)，每组测试seed2026、16副本各2个完整回合，原速度扰动开启，初始网络与训练网络使用确定性输出。初始网络通过与生产入口相同的seed42重建，网络构造前重设torch种子，消除环境副本数消耗随机数数量的影响；归一化随训练检查点加载。

| 控制 | 回合数 | 均值回报 | 均值时长 | 超时 | 失败 |
| --- | --- | --- | --- | --- | --- |
| initial | 32 | 0.450344 | 1.18s | 0 | 32 |
| pd | 32 | 0.435756 | 1.16s | 0 | 32 |
| trained | 32 | 9.046075 | 9.8075s | 28 | 4 |

每个副本只取前2个完成回合，完成配额后不继续贡献统计；不是把先结束的副本过量计入。原始[eval_initial.log](eval_initial.log)、[eval_pd.log](eval_pd.log)、[eval_trained.log](eval_trained.log)，汇总[eval_results.json](eval_results.json)、[learning_checks.log](learning_checks.log)。

结论：当前任务条件下有明确策略收益，已超出短管线检查；但仍有4/32失败，仅一个测试seed、10秒上限和当前扰动范围，不能宣称普遍稳定站立、长期抗扰或实机有效。训练日志使用探索与滑动回合统计，确定性等配额检查数值不同是预期的。

## Viser真实训练

[check_viser.py](check_viser.py)以4副本在8081端口启动同一train.py，通过HTTP200与WebSocket读取36个形状节点，确认1/4实例批次、四副本世界位置分布与实际位姿二进制变化；随后确认PPO已更新到iteration1。配置大轮数仅用于保证验证期间持续运行，本次在两轮后SIGINT停止，未进行百万轮训练。

[viser_checks.log](viser_checks.log)、[viser.log](viser.log)：退出码0，记录status=interrupted，最近周期model_0.pt保留，无半轮最终检查点，服务器及SimulationContext清理、8081释放。无显示训练未启动Viser服务。

## 静态与依赖

[check_static.py](check_static.py)检查当前工程Python语法（排除日志中的旧源码快照）、15个本地框架引用、文档/Bash、四层USD哈希与源字节、可编辑路径和官方源码/源模型干净状态。见[static.log](static.log)。已有297个包版本保持，仅新增g1_standing_training0.1.0；.runtime保留、setup未创建。测试没有修改旧工作区。

最后核对训练产物对应的源代码AST与当前工程一致、3组回合配额正确、续训学习率恢复、任务/网络不匹配拒绝；完整结果及服务清理见final_checks.log和cleanup.log。TensorBoard与Viser测试都已停止。

日志仍可能包含无显示设备、Protobuf重复注册、CUDA_VISIBLE_DEVICES以及Viser批量透明度支持等运行时提示；本次以实际数据、HTTP/位姿、训练状态与正常退出验收。没有修改安装环境去消除这些提示。
