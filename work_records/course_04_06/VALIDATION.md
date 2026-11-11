# 专题04—06验证记录

检查日期：2026-11-11，使用已有Conda `isaaclab-3.0`。本组不重新安装框架、不重复运行生成器；pip和GPU运行由主代理串行执行。静态检查不替代物理、显示或训练验收。

## 实现与检查范围

- 04：保留已生成External Cartpole任务，ID `CartpoleProject-Balance-Cartpole`，默认PhysX预设；train/play继续调用官方`run_train_cli/run_play_cli`，日志归本工程。
- 05：29DOF G1资产、独立模型、驱动与状态读回；固定/浮动开关共用一个场景和物理循环，报告原点与xyzw根位姿。
- 06：独立G1平面场景、单副本位置写入检查、法向接触力/历史/计时、187条地形射线；`lazy_sensor_update=False`按到期周期刷新。
- 两个实验在`launch_simulation`内构造运行对象，场景通过官方`instantiate(scene_cfg)`解析`class_type`；函数内没有临时导入。循环提前关闭在with内部报错，只有完成配额才打印`completed_steps`。
- position目标使用`robot.actuators.target_command.set_position_index(value=...)`。本地源码`actuator_collection.py`签名为关键字`value`，默认全部环境/关节、`full_data=False`，写目标缓冲后由scene统一写后端。
- README改为当前Conda工程入口；USD使用普通Git二进制，工程`.gitattributes`无LFS过滤器。

## 无GPU检查

运行工具：[static_audit.py](static_audit.py)，结果：[static_audit.json](static_audit.json)。

```bash
conda activate isaaclab-3.0
python work_records/course_04_06/static_audit.py
```

| 检查 | 实际结果 |
| --- | --- |
| Python编译及函数内导入检查 | 31个文件通过 |
| Gym注册及环境配置 | 正确ID、ManagerBasedRLEnv入口、dt=1/120、decimation=2、默认PhysxCfg |
| 原生成器注册测试断言 | 3个测试函数直接执行通过；环境没有pytest，因此未声称pytest套件通过 |
| 场景配置validate | 05/06必填项完整，num_envs=4、env_spacing=3.0可构造 |
| 接触/射线配置 | 周期0.005/0.02 s、3帧历史、阈值1 N；官方grid_pattern在CPU生成187条向下射线 |
| 电机正则分组 | 5、4、16、4个关节，共29个；互斥且覆盖清单，PD字典均可按名称解析 |
| 模型清单与独立路径 | 两工程路径不同，8个USD文件的大小与SHA256逐项一致，清单29关节匹配 |
| uv相对路径 | 45条../../../IsaacLab路径存在；pip --no-deps不消费uv.sources |
| 教程与README | 6篇文档、50个本地链接存在，9个bash代码块通过bash -n |
| 两个inspect脚本帮助 | --help均退出0，固定开关、偏移选项及官方--device/--viz可见；当前工具沙箱无CUDA，Warp提示没有设备，未启动物理 |

安装由主代理以`python -m pip install --no-deps -e ...`完成，见[安装日志](../course_completion/install.log)。当前Conda缺少模板要求的uv_build，默认构建隔离只准备构建工具；不能在教程中要求未满足前提的`--no-build-isolation`。本组没有另行运行pip或改变运行依赖。

## GPU有限步数结果

主代理在物理GPU7执行，进程内`cuda:0`，显示`--viz none`。[退出码及实际命令](../course_completion/smokes.json)与原始日志属于统一验收目录。

| 检查 | 实际配额与读回 | 结论边界 |
| --- | --- | --- |
| [04模板无权重运行](../course_completion/topic04_zero.log) | 2副本20环境步=1/3 s，统一执行退出0；policy观测(2,4)，动作(2,1) | 创建/注册/环境推进通过；没有训练或回放能力结论 |
| [04官方训练](../course_completion/04_train.log) | 8副本、2轮PPO，官方run_train_cli入口，退出0；含启动与加载耗时约16.91 s | 训练管线可运行，不代表策略已掌握平衡；未在04检查实际权重回放 |
| [05固定](../course_completion/05_fixed.log) | 2副本，20物理步=0.1 s，退出0；29关节、30刚体，报告张量有限，根位移为0 | 模型/固定基座/驱动接口可运行，不能代表浮动站立 |
| [05浮动](../course_completion/05_floating.log) | 2副本，40物理步=0.2 s，退出0；根位移和姿态为有限值 | 浮动模型能推进；短时默认PD响应不是站立或行走能力验收 |
| [06场景](../course_completion/06_scene.log) | 2副本，40物理步=0.2 s，退出0；力(2,30,3)，历史(2,3,30,3)，射线(2,187,3)，有效比例1.0；命中Z约[-1.91e-6,3.82e-6] m，选中副本+0.25 m断言通过 | 当前平面中的副本写入与传感器管线可运行；未验证复杂地形、长期接触计时或策略能力 |

最终复测已使用`actuators.target_command.set_position_index(value=...)`，05固定/浮动/06场景分别完成20/40/40步，退出码全部0，现实耗时分别约12.05/11.80/13.15 s。当前统一日志已覆盖为新接口版本，没有旧位置setter的弃用警告。现实耗时包含启动与加载，不作为仿真时间。

## 05 Viser服务与几何传输

实际命令及结构化结果见[viser.json的asset项](../course_completion/viser.json)，物理完成配额见[viser_asset.log](../course_completion/viser_asset.log)。检查日期为2026-11-11，物理GPU7、进程内cuda:0，固定基座1副本，官方默认Viser后端。

- HTTP状态200；WebSocket收到5个数据包，总计4219324字节（约4.2 MB）。
- 消息包含1条`BatchedGlbMessage`、6条`BatchedMeshesMessage`及场景节点信息，证明模型几何已通过服务传输。
- 完整完成10000个物理步=50 s仿真，打印`completed_steps=10000`后退出0；测试后8080端口释放。
- 未人工确认浏览器渲染画面，也未确认远程桌面中的Kit窗口。不能用服务/几何传输结果代替上述画面验收。
- 06仍只有无显示有限步检查，未将05的Viser结果外推为06显示验证。

## 复现短验证命令

以下为与统一运行配额一致的命令；所有路径从工作区根目录出发。`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。

```bash
conda activate isaaclab-3.0
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/04_project_basics/cartpole_project/scripts/train.py --task CartpoleProject-Balance-Cartpole --rl_library rsl_rl --num_envs 8 --max_iterations 2 --run_name course_check --device cuda:0 --viz none physics=isaacsim_physx
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 2 --steps 20 --fixed-base --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 2 --steps 40 --no-fixed-base --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/06_scene_sensors/g1_scene_basics/scripts/inspect_scene.py --num_envs 2 --steps 40 --no-fixed-base --offset-env 0 --offset-x 0.25 --device cuda:0 --viz none
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 1 --steps 10000 --fixed-base --device cuda:0 --viz viser
```

## 未完成的运行验收

专题05资产配置补讲：按用户要求，逐项说明g1.py中的ArticulationCfg、UsdFileCfg、PhysxRigidBodyCfg、PhysxArticulationCfg、InitialStateCfg与ImplicitActuatorCfg。补充模型属性/加载覆盖/脚本覆盖的来源与时机、关节分组正则、None与必填未设置值、软限位计算及常用继承默认值；实际g1.py增加注释，保留已有空行和配置数值。

本地PhysxRigidBodyCfg定义max_angular_velocity单位为deg/s，原文1000 rad/s已纠正为1000 deg/s（约17.45 rad/s）；关节joint_velocity_limit仍用rad/s。检查基于本地schemas_cfg.py、actuator_base_cfg.py、articulation_cfg.py和加载配置定义。新增注释前后AST完全相同，文档覆盖实际构造调用中的30种关键字，Python摘录、Bash语法和git diff --check通过。本次不涉及运行行为修改，未新增GPU或显示测试。

2026-11-11专题05全文整理：正文按模型获取、资产配置、初态与驱动、场景、状态读写、运行观察组织。保留PD参数、单位、数据形状和固定/浮动差别，删除跨专题预告、本地源码跳转、审计经过和WebSocket包数等日志细节；接口说明加入3段实际代码摘录，运行命令保持原有GPU和实验参数。模型及运行代码未修改。

本次3个Python摘录和4个Bash块语法检查通过；接口及输出名称与inspect_robot.py核对一致，链接只指向宇树模型库和Isaac Lab官方仓库。脚本--help在既有Conda环境退出0，沙箱内模块导入提示Warp未发现CUDA设备；未据此运行GPU、仿真或重新验证显示效果。git diff --check通过。已有物理和显示验证边界保持不变。

2026-11-11文档整理：专题04删除跨专题预告、其他目录及本地源码跳转，保留当前工程的文件职责、配置参数、任务加载链和运行方法。策略演示示例改为`--viz none`，不在本章引入浏览器连接操作。按用户要求删除仅包装官方命令的`scripts/list_envs.py`；任务发现统一用`isaaclab list_envs`。未调整任务和训练实现。

本次在现有Conda环境重新执行生成器帮助、CartpoleProject任务查询、zero_agent帮助、工程train.py/play.py帮助，5条命令均退出0，任务查询包含`CartpoleProject-Balance-Cartpole`。命令块语法、正文独立性、官方链接、脚本删除及git diff --check通过。未重新生成工程、安装依赖、运行仿真或训练；下方保留已有运行验收边界。

04的实际权重回放和显示，05的人工浏览器画面与Kit窗口，以及06的Viser/Kit显示和连接仍待独立验收。06本次0.2 s读数只能验证短数据链，不替代默认240步、更多副本或长期行为验证。05固定与浮动检查配额分别20/40步，不作为严格控制变量的跟踪性能比较；Viser固定根10000步也不代表浮动基座能力。教程默认命令与实际验收配额分开列出，不为尚未执行的浮动240步填入通过结论。
