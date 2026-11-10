# 官方run_train_cli训练入口验证

## 范围与实现

2026-11-09，按用户“要用”统一07、09、10的scripts/train.py，直接调用isaaclab_rl.entrypoints.run_train_cli；不自行创建环境、wrapper、runner或learn。训练脚本只处理参数转发、按启动目录绝对化本地检查点，以及日志工作目录定位。官方参数采用--task、--rl_library、--num_envs、--max_iterations、--run_name、--checkpoint。

框架固定v3.0.0，沿用Conda isaaclab-3.0、IsaacSim6.2/PhysX和RSL-RL5.5.1，未安装或升级依赖，未编辑框架、旧工作区、USD和已训练权重。07不再使用自建experiment模块，删除其无消费者的文件；09/10保留仅用于评估的检查点核对，08同步支持官方快照。

## 实测

- 启动前8张RTX3090均1MiB/0%。官方训练、续训和回放/导出使用GPU7（进程内cuda:0）；官方训练Viser使用空闲GPU6，8082。
- native_probe.log：直接调用官方入口完成高度任务一轮，确认官方run.json、params/env.yaml、params/agent.yaml和model_0.pt。
- smokes.log、smokes.json：07/09/10各8副本2轮，保存model_1.pt；每个检查点再用4副本续训额外2轮，保存model_2.pt。actor/critic值有限，优化器step由40接续到80。官方入口直接恢复iter，不手动+1；不把输出编号误认为累计学习次数。
- entry_before.log先确认原入口不调用run_train_cli，修改后entry_after.log三入口均通过。
- native_before.log先复现原核对模块拒绝官方快照，修改后native_after.log兼容且拒绝改变的奖励配置。
- compatibility.log：08读取07原生训练与续训模型；09、10读取各自原生模型。三者拒绝任务/网络/物理配置变化；07/09/10原完整训练检查点的旧审计记录仍可通过核对。
- forwarding.log：三入口参数及退出码原样传递，支持本地文件/目录、--checkpoint=等号写法、缺失本地路径、./latest与官方latest选择器区分、空值及远程URL；工作目录指向本工程。forwarding_before_fix.log、forwarding_selector_before.log保留对应失败回归。
- evaluations.log：官方新07检查点经08、原生09和10检查点各自经过trained/initial/pd控制方式实际推进12步。这里只验证加载与运行，不把两轮模型当作任务能力结论；既有完整训练能力报告不变。
- export.log：新07模型经08导出JIT/ONNX，160个真实观测样本对照，JIT最大绝对误差0，ONNX约9.54e-7；沿用已有运行库。
- viser_training_checks.log：官方训练使用单个ViserVisualizerCfg（本地SimulationCfg明确支持该类型），命令覆盖env.sim.visualizer_cfgs.port=8082；网页200、36网格、16实例、真实位姿更新、实际Reset Episode按钮、一次Ctrl+C退出码0及端口释放。
- viser_play_checks.log：官方新高度检查点回放，网页/36网格/4实例/状态更新/Reset/一次Ctrl+C及8081释放全部通过。

## 审核与修复

独立review_official_training_cli只读审核发现：

1. 相对检查点不存在时仍保留相对路径，切换目录后可能错误匹配工程内另一文件。先写失败断言，再将所有本地路径按启动目录绝对化；选择器和URL保持原意；补测./latest与空值，全部通过。
2. 原生记录只核对入口父目录内四USD，未检查实际usd_path。check_usd_entry.py使用存在的模型检查点、四正确USD和另一个错误入口文件复现，再增加实际入口文件存在性与内容SHA256校验，回归及全部兼容性测试通过。
3. 教程把恢复检查点归到runner工厂内部。已明确工厂只创建runner，后端随后调用runner.load。

另补check_missing_checkpoint.py先失败后修复，原生检查点缺失时在评估启动GPU前拒绝。

首次尝试env.sim.visualizer_cfgs.0.port被本地配置标量覆盖器拒绝（不支持list数字索引）；改用SimulationCfg官方允许的单个VisualizerCfg及env.sim.visualizer_cfgs.port，真实训练显示已通过。该问题仅影响当时的测试命令，不修改框架。

## 教程与能力边界

07沿官方dispatch、任务注册、resolve_task_config、launch_simulation、gym.make、wrapper、runner工厂、load和learn讲解。08/09/10的命令、记录格式及基线类型同步更新。规范与AGENTS.md记入后续统一使用run_train_cli的要求。

官方参数快照记录函数引用，不含项目源码、模型文件字节或精确初始网络状态。新记录的未学习网络是按训练seed构造的同结构参考基线，JSON明确initial_policy_reference=reconstructed_untrained；不声称精确恢复训练启动时参数。官方续训入口不执行本工程旧自定义源码哈希审计，需保留匹配任务/模型/网络/代码版本；评估的原生兼容核对不伪装具有快照未保存的历史信息。

静态与清理结果见static.log、cleanup.log；所有本次服务在交付前停止。

最终清理检查曾因自动审批服务用量限制未执行；用户要求继续后于UTC06:17重试成功，端口8081/8082及本次进程均释放，8张GPU均1MiB/0%。静态检查66个Python文件、84个文档链接及全部301个包版本通过。
