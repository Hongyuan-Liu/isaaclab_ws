# 专题 10 验证记录

## 环境与约束

2026-11-09；本地 Isaac Lab v3.0.0、Conda isaaclab-3.0、Isaac Sim 6.2/PhysX、RSL-RL 5.5.1。运行前8张RTX3090均1MiB/0%，实际训练GPU7（进程内cuda:0）。不修改旧工作区和框架；模型字节独立复制，全部运行代码在本专题。

## 已验证

- `before.log`：缺少训练入口时断言失败；`task.log`：高度奖励随目标变化，唯一注册通过。
- `generation.log`：本地官方 External/Blank生成g1_height_tracking。
- `install.log`：--no-deps可编辑安装，仅新包进入已有环境。最初--no-build-isolation因环境未安装uv_build失败，改用模板默认隔离构建；不在运行环境安装构建后端。
- `smoke.log`：16副本3轮，81维观测、12维动作，参数确实改变，检查点model_2.pt。
- `mechanisms.log`：4个真实浮动基座副本，命令范围与观测一致、奖励公式一致；重采样改变目标但不改变根/关节状态；局部重置只修改选中副本的目标。
- `cpu.log`：终态与推进前目标、不同结束速度下等配额、缺失稳定期、正式评估拒绝手动Reset/回放允许Reset、5种契约变化拒绝、7种非法输入、2种help及任务注册通过。CPU进程中的Warp无GPU提示不影响这些无仿真检查。
- 只读独立审核：review_topic10核对本地源码，未发现实质缺陷；未启动额外GPU测试。

## 完整训练与正式验收

- `train_500.log`、`trained_result.json`：256副本500轮完成，3,072,000条状态转移，model_499.pt保留在12-02-53_height_validation运行目录。`learning_analysis.log`检查500轮损失/学习率/std及actor/critic参数均有限；平均回合长度前20轮0.749s，后20轮10.0s。
- `evaluation_results.json`：三个目标×三个控制器，共288个完整回合；各控制器/目标16副本×2等配额。学习后策略96回合均10s超时、0失败；0.72/0.76/0.80m全程RMSE为5.855/3.944/10.363mm，第1秒后1.230/3.108/10.406mm。实际平均高度0.7192/0.7633/0.7896m，平均机体xy速度0.0082/0.0058/0.0086m/s。
- 初始策略及默认PD在各目标均32/32失败，前者平均1.10s、后者1.16s；PD固定姿态不能替代条件高度控制。
- `resume.log`：从model_2.pt恢复优化器、归一化、学习率及轮次，运行3..4两轮；环境seed改7，run.json仍记录initial_policy_seed=42。
- `viser_training_checks.log`：GPU6、8082，16副本真实训练，网页200、36网格、batch16姿态刷新、实际Reset按钮、Ctrl+C退出码0及端口释放。
- `viser_checks.log`：GPU7、8081，4副本策略回放，同样通过网页、网格、batch4状态、Reset及清理。
- 回放初测失败保留于`viser_interrupt_failure*.log`：Ctrl+C恰落在Warp array析构，KeyboardInterrupt被第三方析构忽略，等待20s后才由清理中的第二次中断退出。不是模型加载或回放失败。用`check_stop.py`先复现缺少安全中断处理（`stop_before.log`），再将evaluate.py信号回调改为只记录退出请求，循环边界显式抛中断；`stop_after.log`通过，真实Viser重测一次中断正常退出。该修正仅影响评估/回放中断路径，不改任务、训练配置或检查点契约。
- `check_results.py`基于实际完整回合检查存活、不同目标实际高度变化和优于PD的误差，全部通过；`results_checks.log`保留完整摘要。
- `static.log`：源码、Bash、文档相对链接、四USD哈希、15个官方本地源码引用、可编辑路径、原有300个包版本、v3.0.0框架干净工作树、旧模型无改动、.runtime保留/setup缺省。
- `cleanup.log`：本次训练和评估进程已退出，8081/8082释放；最终8张GPU均1MiB/0%。

## 结论与边界

新的一维命令真实进入观测和奖励，机器人根据不同高度目标改变真实姿态，并能完成上述10s回合。此结论覆盖一个训练种子、一个测试种子、三固定目标及默认物理平地小初态随机化。训练有3–5s重采样，未单独验证命令阶跃响应；无复杂地形、外推目标、外力或实机能力结论。关闭自碰撞的模型设置沿用既有主线。
