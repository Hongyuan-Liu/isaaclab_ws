# 专题07—11验收记录

## 范围与实际命令

2026-11-11接续已有五章实现，未重新生成工程。环境为既有`isaaclab-3.0`，依据本地Isaac Lab v3.0.0。接续审核自身未安装或更新Conda依赖；后续安装与GPU运行由主任务统一执行。全部检查从工作区根目录执行：

```bash
conda activate isaaclab-3.0
CUDA_VISIBLE_DEVICES='' python work_records/course_07_11/validate_cpu.py
```

本次工具实际解释器为`/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python`；CPU检查用空`CUDA_VISIBLE_DEVICES`隐藏全部GPU，未启动Kit、物理环境或查看器。退出码0，输出见本机`cpu_validation.log`。Warp在初始化CPU数组支持时仍尝试探测CUDA，输出`no CUDA-capable device`提示；全部断言随后通过，未把该提示解释为GPU检查成功。

## 已验证的结果

| 检查 | 证据与边界 |
| --- | --- |
| 五章任务配置 | 实际导入各自包，`parse_env_cfg`构造成功；dt=0.005 s、decimation=4、20 s回合、位置动作scale=0.25/default offset/无clip |
| 逐章递进 | 07单帧，08起五帧；奖励3/3/19/19/19项，终止1/1/3/3/3项，事件2/2/2/6/6项，课程0/0/0/0/2项 |
| 源文件与模型 | Python逐文件AST编译，无跨本组章节运行导入；每章4个USD逐字节SHA256和大小均符合包内manifest；UV相对源码路径、教程及工程README链接存在 |
| 末章与功能参照 | 11章资产1个、MDP函数2个及配置9个文件，在包名前缀替换后AST与`projects/g1_locomotion`相等；PPO实验名按章节独立，不纳入任务函数比较 |
| 动作变换 | 调用真实`JointPositionAction.process_actions`，raw×0.25+offset之后clip到绝对rad目标；用raw±1、offset±0.3和clip±0.5得到±0.5 |
| 观测顺序 | 构造真实`ObservationManager`，固定0.9输入、+0.2噪声、clip±1、scale0.2，得到0.2并回填五帧；证明noise→clip→scale→history |
| 历史局部复位 | 真实`CircularBuffer`在CPU两副本五帧，reset第一行后首帧99回填五槽，第二行仍按11…15排列 |
| 推扰与零wrench | 真实官方push函数对vx=0.8加固定-0.2，直接写回0.6；未配置轴保持原值。写接口用内存stub捕获，不推进物理。零范围wrench函数直接返回，无主动清零写操作 |
| 线速度课程 | 直接调用本章函数，score=0.8不扩，0.81在999步不扩、1000步扩0.1；仅本次reset批参与均值；反复成功后xy夹到上限，yaw不变 |
| 地形课程 | 真实官方评分与`TerrainImporter.update_env_origins`：d=4不升级，4.1升级优先；等级不低于0，超过8随机回合法0…8；返回全环境均值，未选副本不变 |

以上stub检查验证函数的数据变换和写接口参数，不验证PhysX是否实际接受写入、碰撞材质桶是否真实生效、控制响应或行走能力。下述GPU运行另行读回真实环境shape。

## 审核修复

- 删除五工程`.gitattributes`中的Git LFS过滤，沿用根仓库普通Git二进制约定。
- 修正生成模板`[tool.uv.sources]`的相对路径为`../../../IsaacLab`。
- 复现并修正教程命令的未声明`physics=isaacsim_physx`预设选择器；本例已直接构造`PhysxCfg`，无须额外选择器。
- 五个教学脚本保留同一`ManagerBasedRLEnv`构造/步进流程，补每步finite检查、查看器提前关闭时的非零退出、完整步数报告；异常在`launch_simulation`上下文内抛出，避免Kit清理覆盖退出码。
- 连续审读五篇文档，修正零wrench无操作、reset后raw清零而processed保留、interval默认reset重新计时、接触合力术语、timeout精确步数。保留参照奖励与事件语义。

`build_chapters.py`、`write_docs.py`、`write_inspect.py`保留为初次生成实施记录，接续审核后不应重新运行它们覆盖当前文件。

## 安装与GPU实际验收

主任务已统一用`python -m pip install --no-deps -e <工程路径>`安装本组五包。默认隔离构建环境提供`uv_build`，`--no-deps`保留既有仿真运行依赖；Conda未预装`uv_build`，不使用`--no-build-isolation`。初次实现中该选项造成的构建工具缺失已经纠正，未通过升级运行依赖解决。

主任务检查负载后，在物理GPU7（进程`cuda:0`）、Isaac Sim 6.2/PhysX、`--viz none`完成下列有限步运行。本组只解析这些已产生日志，不重复启动GPU或pip。命令/退出码/耗时见[smokes.json](../course_completion/smokes.json)，原始日志位于本机`work_records/course_completion/<检查名>.log`。`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。

| 检查名 | 副本与环境步 | 真实读回及结论 | 退出码/现实耗时 |
| --- | --- | --- | --- |
| `07_actions` | 2副本×8步，0.16 s | policy `(2,96)`、critic `(2,99)`；末步29维processed与raw×0.25+default最大差1.68e-8 rad | 0 / 12.65 s |
| `08_observations` | 2副本×8步，0.16 s | policy `(2,480)`、critic `(2,495)`；默认policy噪声开启 | 0 / 12.60 s |
| `09_rewards` | 2副本×8步，0.16 s | 19项奖励；打印副本0的加权率之和×0.02与reward最大差1.83e-9；policy/critic为480/495 | 0 / 13.50 s |
| `10_events` | 2副本×260步，5.2 s；第5步前显式reset | startup/reset/interval共6项；打印副本0的torso质量始终10.120466 kg，包含显式reset之后；policy/critic为480/495 | 0 / 24.38 s |
| `11_curriculum` | 2副本×8步，0.16 s | terrain/velocity两项已注册，末次日志为5.0和0.10000000149；19项奖励，policy/critic为480/495 | 0 / 12.91 s |

五项末尾均输出期望`completed_steps`及`finite=true`。各次打印的全部奖励率求和检查中，五章最大浮点残差小于5e-9。07末步raw首分量0.077051334、默认角-0.1000000015 rad、processed=-0.0807371661 rad，支持本章动作仿射变换说明。

下面是与记录参数一致的直接Python调用；主任务实际由`conda run --no-capture-output -n isaaclab-3.0`调用同一环境解释器：

```bash
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/07_commands_actions/g1_command_control/scripts/inspect_task.py --num_envs 2 --steps 8 --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/08_observations/g1_observation_lab/scripts/inspect_task.py --num_envs 2 --steps 8 --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/09_rewards_terminations/g1_reward_design/scripts/inspect_task.py --num_envs 2 --steps 8 --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/10_events_randomization/g1_randomization/scripts/inspect_task.py --num_envs 2 --steps 260 --reset_at 5 --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/11_curriculum/g1_curriculum/scripts/inspect_task.py --num_envs 2 --steps 8 --device cuda:0 --viz none
```

08的无噪声物理对照、09的专门失败/超时边界、10的材质桶读回及推扰触发值隔离、11的训练成功升级均不在上述逐章有限运行结论内。10即使总步数达到260，也可能因副本提前失败而重置5 s计时；该次日志未隔离记录推扰采样值，因此不据此宣称发生过推扰。后续真实环境专项检查单列如下。

## 真实环境机制专项检查

主任务另运行[probe_managers.py](../course_completion/probe_managers.py)，使用专题11真实`ManagerBasedRLEnv`和4个副本，地形暂缩为1行1列。核对更新后的[manager_probes.json](../course_completion/manager_probes.json)，下列断言均通过；本组此次仅补文档，没有再运行GPU。

| 机制 | 受控输入与实际结果 |
| --- | --- |
| 无显示与观测 | `--viz none`时`has_active_visualizers()`为False；policy/critic读回`(4,480)`/`(4,495)`，没有把逐章Viser画面验证作为结论 |
| 动作 | 全部raw=0.4，经真实ActionManager处理，29维目标等于默认关节角+0.1 rad |
| 奖励 | 19项奖励加权率求和×step_dt=0.02 s，与实际`env.step`返回reward逐副本一致 |
| 指定副本速度推扰 | 只选env0，固定世界Δvx=+0.2、Δvy=-0.1 m/s；立即读回旧速度+增量，其他副本不变 |
| interval调度 | `EventManager.apply(mode="interval", dt=5.0)`使计时到期；四副本世界xy增量分别约(-0.2783,-0.4378)、(-0.2137,-0.0022)、(-0.0722,-0.3709)、(0.3160,0.2755) m/s，均非零且位于±0.5内，其他速度分量不变 |
| 关节reset | 直接对env0执行配置中的reset函数，默认零关节速度乘随机倍率后仍为零 |
| 超时 | 仅env0回合步数设为上限，其余置0，timeout返回`[True,False,False,False]` |
| 线速度课程 | 在回合总步边界人为设置奖励累计；等于阈值时不扩张，高于阈值反复调用后夹到x[-0.5,1.0]、y[-0.3,0.3] m/s |

该专项中，事件计时的`dt=5.0`是人为交给管理器的时间增量，没有额外积分5 s物理；课程分数和超时计数也是人为构造的边界输入，不能作为策略学习成绩、自然存活20 s或自然触发课程升级的证据。实际速度写回比CPU stub更直接核对运行时状态；材质桶、低高度/倾斜失败和训练表现仍不在上述断言范围内。

07—11各章Viser画面仍待单独验收：在同一命令上用`--viz viser --steps 1000`，确认浏览器连接并在测试后结束服务。主任务05/13的公共可视化集成结果不表示本组五章均已逐一人工检查画面。有限物理运行不等于策略已经学会站立或行走。
