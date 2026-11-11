# 专题02验收

## 交付范围

教程位于topics/02_environment/docs/搭建与检查IsaacLab环境.md，当前仅讲安装及基本命令检查。原有元数据和PhysX检查工具已归档到本记录目录的environment_check/，不再作为教学内容。下方“实际检查”和“审阅与修正”保留归档前的验证经过。

## 2026-11-11：收敛为安装教程

按用户要求，删除教程中的自编工具用法与实现、仿真步进、Kit/Viser连接操作及工具测试表。保留组件职责、系统前提、首次安装顺序、基本命令检查和常见安装问题；正文不引用其他专题或工作记录。

两个工具从topics/02_environment/environment_check/迁至本目录的environment_check/，同步修正test_exit_status.py中的路径。元数据工具的工作区推导层数不变。导航和编写规范同步明确安装专题范围。

本次实际执行现有环境的解释器查询、pip show及isaaclab --help，确认Python 3.12.16、Isaac Sim 6.2.0.0、核心Isaac Lab 28.0.0、PhysX 8.0.0、RL 1.5.1、PyTorch 2.11.0+cu130、TorchVision 0.26.0+cu130和RSL-RL 5.5.1，三处可编辑源码路径指向当前工作区。未重装依赖，也未重新运行GPU/仿真；教程CUDA命令保留既有检查方式。

## 实际检查

- 当前Conda解释器：Python3.12、7包版本、3处源码路径与固定Git提交通过。系统Python3.10对照返回1；负数steps返回2。
- 测试前检查8张GPU负载，选择物理GPU7（RTX3090，当时约7.5GiB显存占用、0%利用率）。不改教程GPU7习惯，也不停止其他GPU任务。
- GPU7 CUDA张量计算输出PyTorch2.11.0+cu130、CUDA13.0、RTX3090及1.0。
- 同一脚本--viz none完成10/10物理步、0.050秒仿真时间，退出0；未加载机器人或验证接触。
- --viz viser --steps0：HTTP200、WebSocket初始消息1514字节；对本次Python子进程发送SIGINT，退出130，主动中断不计为运行失败。Kit桌面窗口未人工验证。

Viser日志有Protobuf重复注册、无X显示、Ujitso接口版本及Fabric变换更新回退CPU等提示；未逐项定位，不把连接检查当成人工画面或所有同步正确的证明。详细运行日志为physics_none.log与physics_viser.log。

## 审阅与修正

第一次独立审阅因该模型使用限额在产生结果前失败，后使用当前可用模型完成一次只读审阅。发现限定步数失败判断原先在launch_simulation上下文之外，Kit快速退出可能使其无法执行。

已核对sim_launcher.py捕获SystemExit退出码及KitLauncher.close传递给SimulationApp的行为，在上下文内判断未完成并抛出SystemExit(1)。test_exit_status.py在不加载GPU/仿真的条件下模拟快速退出：旧代码的“提前停止”用例期望1实际0，修正后三项通过，覆盖提前停止、完整步数、持续模式正常关闭。红色结果见exit_status_red.log。修正后再次执行真实无显示10步，退出0。

最终语法、链接、Ruff、环境与进程清理结果见verification.json。没有在新机器完整重装、人工查看Kit窗口或验证G1策略能力。

最终检查：32份文档的83个本地链接/锚点、61个Bash块语法、3份Python的Ruff检查与格式通过。293个已安装包及版本与检查前一致，当前G1的5个现存模型/检查点二进制哈希不变，G1源码和官方框架工作树未改。本次进程退出，8080端口释放。
