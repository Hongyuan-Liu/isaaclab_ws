# 专题04—14统一验收

日期：2026-11-11。时间戳日志使用UTC，北京时间为UTC+8。继续使用Conda isaaclab-3.0、Python3.12、Isaac Lab官方v3.0.0和Isaac Sim6.2/PhysX。GPU验证均串行运行在物理GPU7（RTX3090），小副本规模；未执行长训练。

## 交付范围

- 04—14各有独立External/src工程、主题教程与入口README；官方生成器建立骨架，各章包名和任务ID独立，不跨专题导入实现。
- 05—14使用工程包内已审计的G1 USD模型及相对依赖，asset/config与任务配置分工明确。
- 07—11按命令/动作、观测、奖励/终止、事件、课程递进。11的核心配置与MDP在消除包名后对齐参照，不修改参照工程功能。
- 12—14训练/回放使用官方run_train_cli/run_play_cli；13另有专项公平评估；14实际注册新增Standing任务和默认姿态奖励。
- 附录介绍官方Kit/Viser/录制及Direct与Manager-based对照。源代码和接口依据均来自固定的本地源码。

## 静态、配置及模型

- 11个专题包已通过`pip install --no-deps -e`安装，构建依赖使用pip隔离目录，不升级既有仿真依赖。日志：[install.log](install.log)。
- [10个任务配置](configs.json)完成解析和validate：Cartpole、07—13各速度任务、14速度与站立。05/06是资产和场景实验，没有假建RL任务。
- [04—06](../course_04_06/VALIDATION.md)、[07—11](../course_07_11/VALIDATION.md)、[12—14](../course_12_14/VALIDATION.md)保存本组语法、模型SHA256、相对路径、功能递进及真实函数检查。
- 13统计与兼容检查的6项CPU回归由主代理重新执行通过：[evaluation_unit.log](evaluation_unit.log)。覆盖完整回合配额、拒绝残缺回合、关节重排、运行时路径展开，以及新增的观测项/动作项声明顺序检查。

## 有限物理运行

[smokes.json](smokes.json)保存19类串行检查的精确命令、退出码、耗时和GPU，全部退出0。不同轮次的复测覆盖同一项目的记录，以最终执行为准。

| 内容 | 实际规模与结果 | 可证明的范围 |
| --- | --- | --- |
| 04官方zero_agent | 2副本20环境步 | 注册、配置加载、环境与动作接口可用 |
| 05固定/浮动基座 | 2副本20/40物理步，已复测新target_command接口 | 29关节/30刚体、初态、驱动与状态可读；不作两次运行性能对比 |
| 06场景 | 2副本40物理步；单副本X平移断言通过 | 接触力(2,30,3)、历史(2,3,30,3)、射线(2,187,3)；全射线命中平面 |
| 07动作 | 2副本8环境步 | actor96/critic99；动作变换有限且与配置一致 |
| 08观测 | 2副本8环境步 | actor480/critic495；五步按项历史接口可用 |
| 09奖励/终止 | 2副本8环境步 | 19项评分、失败/超时管理器可执行 |
| 10事件 | 2副本260环境步；第5步前显式reset | 初始化与重置可用，不能仅凭运行时长认定推扰已触发 |
| 11课程 | 2副本8环境步 | 地形与速度课程接入；未凭短跑认定学会升级 |
| 14速度任务 | 2副本8环境步 | 原速度任务可独立创建运行 |
| Direct对照 | 两个官方Cartpole任务各2副本20环境步 | 显式PhysX下两种工作流均可执行，不证明训练效果相同 |

04最初zero检查的命令与exit0来自主代理工具执行，原始输出为[topic04_zero.log](topic04_zero.log)；其他有限运行精确数组见smokes.json。

## 真实管理器关系检查

[probe_managers.py](probe_managers.py)在4副本真实G1环境中完成以下断言，输出[manager_probes.json](manager_probes.json)：

- 原始动作0.4成为相对默认角增加0.1 rad的目标；观测为(4,480)/(4,495)。
- 19项加权奖励率之和乘0.02 s等于环境返回奖励。
- 仅对副本0调用固定区间推扰，读回世界速度增量X+0.2、Y−0.1 m/s，其余副本不变。
- 真实EventManager以人为给定dt=5s推进间隔调度，4个副本都收到范围内的非零XY增量，Z与角速度不变；这不是声称机器人已耐受推扰。
- 默认关节速度0乘随机倍率仍为0；超时只在设置到回合上限的副本触发。
- 构造课程成绩：等于阈值不扩张；高于阈值按规则扩张并钳制到X[-0.5,1.0]、Y[-0.3,0.3] m/s。
- `--viz none`后实际无active visualizers；不以启动前摘要打印的配置默认值代替运行状态。

这是人为构造输入验证公式/触发边界，不是机器人实际训练成绩。首次验证工具误写终止项time_out（实际字段timeout），修正工具后全部通过，未改任务实现。

## 训练、续训与评估

- 04模板8副本2轮训练退出0。
- 12、13速度任务和14Standing各8副本2轮退出0；每轮192条转移、总384条，每副本48环境步。已保存model_1.pt，iter1，含actor、critic与优化器，见[checkpoints.json](checkpoints.json)。
- 12从model_1继续训练2轮退出0，新运行目录生成model_2.pt；需结合保存编号与实际执行轮数解释，不能把编号差直接当作轮数。
- 13 PD、随机初始网络、短训练后网络均完成2副本×每副本2完整回合，种子42、命令(0.3,0,0)、回合上限2s。固定默认初态、关闭观测噪声/启动随机化/推扰/课程，仅用于验证公平统计链。

报告：[PD](evaluation_pd.json)、[初始网络](evaluation_untrained.json)、[短训练网络](evaluation_trained.json)。三组均发生失败，短训练不能据此宣称学会走路。还应结合平均回合时长、失败率和误差，不把更快摔倒后更短的误差统计当成能力提升。正式验收使用教程规定的20s回合和更充分的训练预算。

主代理随后将13评估及14姿态函数改为显式`.torch`访问，并重跑三组评估和Standing短训练通过，避免新增代码依赖已弃用的ProxyArray隐式转换。

[learning_artifacts.json](learning_artifacts.json)进一步确认：续训前后iter为1/2、9个actor张量改变、优化器状态存在。TensorBoard能读取原训练和续训事件，各39项标量。临时16006端口的页面及标量标签HTTP检查通过，随后停止测试服务并释放端口，见[tensorboard.json](tensorboard.json)。它不依赖安装TensorFlow。

## 可视化、导出及录制

普通训练使用`--viz none`；启动前摘要可能打印配置默认值Viser，应以CLI数组和实际启动行为判断。

MP4可选依赖隔离在.runtime/video-python：MoviePy1.0.3、Decorator4.4.2、Proglog0.1.12、Imageio-ffmpeg0.6.0。没有降级原Conda的Decorator5/IPython；仅录制进程设置PYTHONPATH。合成RGB的8帧H264编码/解码已通过，见[video_codec.json](video_codec.json)。

真实场景验证使用[play_recording_probe.py](play_recording_probe.py)仅在验收进程替换为Kit离屏配置，仍通过官方run_play_cli创建同一G1任务、加载检查点并推理，未改生产工程的默认查看器。退出0；VideoRecorder写出24帧320×180、50fps、0.48s的MP4。独立解码与帧数检查通过；JIT以(1,480)输入得到有限的(1,29)动作，ONNX checker通过，见[play_artifacts.json](play_artifacts.json)。

已查看保存的代表帧：包含机器人轮廓和地面，但采样噪声明显。日志仍有NGX、Optix降噪等错误/提示，未在本任务中解决；不能称作高画质验收。Kit远程桌面窗口与本地浏览器的人工画面仍需使用者确认。

05资产和13策略分别进行了Viser服务/几何传输检查，HTTP200，接收5/4个WebSocket包（约4.2/4.3MB），含BatchedGlb/Mesh数据；资产完成10000物理步自然退出，策略主动中断后退出0，两个测试均释放8080。精确命令与消息类型见[viser.json](viser.json)。这是服务器侧网络和几何通路，不代表已经验证用户电脑的SSH隧道或人工画面；其他专题没有逐一人工检查Viser画面。

首次验证工具遗漏Viser版本子协议及初始相机消息，修正协议后复测通过；工具原先直接运行TensorBoard缺少Conda激活钩子的EGL路径，改为通过Conda运行后通过。失败试验的临时进程也已清理，没有修改官方后端来绕过检查。

## 最终一致性与边界

独立总审发现并修复了观测项顺序检查漏洞：新增两个保序回归先失败、修复后6项全部通过，并复测兼容检查点加载。模型检查的历史边界也已明确：评估时读取当前USD/manifest不能证明训练时身份，正式实验应归档训练时清单/哈希与代码版本；本课程不新增一套训练契约框架。审阅与修正摘要见[review.json](review.json)。

[final_consistency.json](final_consistency.json)确认原293个包名称/版本全部保留，只新增11个0.1.0专题包；参照工程49个文件哈希均未变，IsaacLab工作树干净，.runtime保留且setup不存在。没有修改旧Unitree工作区，没有自动提交或推送。文档链接、Shell语法及Python解析的最终数量见[document_checks.json](document_checks.json)。原始.log、视频和训练权重仅保留在本机并被Git忽略，结构化JSON摘要随仓库保存。

最后重跑6项CPU回归、12—14配置/模型检查及Ruff的E9/F基础错误检查通过。[cleanup.json](cleanup.json)确认8080与16006已释放，未发现本工作区课程测试脚本遗留进程。各章与总目录已补齐前后导航。

所有短检查只证明实现与数据关系可运行。稳定站立、完整20s速度跟踪、推扰恢复和新机器人实机效果均不在本次短验证的达标结论中。
