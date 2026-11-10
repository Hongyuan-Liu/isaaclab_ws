# 专题05验证记录

日期：2026-11-07。先完成教程/实现，再运行检查并补结论。仅实现本专题，不提前增加06任务。

## 环境和工程

- 官方v3.0.0 External / Blank生成g1_parallel_scene，见 [generation.log](generation.log)。本包assets、scenes和scripts独立，无跨专题运行导入。
- 四层USD及来源记录从04复制；原模型来源Unitree模型库提交323e350252b9c3aee9c40acbfdad84f6ce46a5ac。源文件与哈希未改，运行时质量覆盖不保存回模型文件。
- 仅--no-deps可编辑安装本包，[install.log](install.log)。原环境Conda isaaclab-3.0，Python3.12/Isaac Sim6.2；无重新安装底层依赖。
- 宿主机GPU7/进程cuda:0，运行前已有Python低负载占约2404MiB，8080被已有服务占用；本次Viser选8081，仅停止本次创建的服务。

## 检查与结果

| 检查 | 证据与结论 |
| --- | --- |
| 初始无实现 | 失败“尚未实现run_parallel_scene.py”，[runtime_before.log](runtime_before.log) |
| 4副本1200步 | 返回0、6秒仿真、两次局部重置、根漂移0、状态有限；[check_runtime.py](check_runtime.py)、[runtime_4.log](runtime_4.log)、[none_4.log](none_4.log) |
| 2副本600步 | 返回0、3秒仿真、1次局部重置，证明未硬编码4副本；[runtime_2.log](runtime_2.log)、[none_2.log](none_2.log) |
| 环境坐标与形状 | (4,29)/(4,2)及(2,29)/(2,2)正确；4副本原点为(1,-1),(1,1),(-1,-1),(-1,1)，根局部位置均(0,0,1)，没有重复加原点 |
| 控制与局部复位 | 左肘目标.15/.30/.45/.60，右肘负一半；仅env1复位，选中q/qd/三命令归零，未选行q/qd/位置目标即时差0；随后env1零目标持续，其他目标保留 |
| 物理属性 | 仅最后副本pelvis质量3.814→4.5768kg，完整惯性×1.2，其他副本不变；末尾物理步后再次读质量/惯性仍一致，排除仅写局部副本张量 |
| 材质属性 | 运行时Stage读取生成后的USD材质，静/动摩擦.8/.6、恢复0；只证明authoring与绑定流程，不宣称测量接触有效摩擦 |
| Viser | 模型网格、多实例批次、世界分布和实际二进制位姿变化，跨局部重置，SIGINT返回0、8081释放；[check_viser.py](check_viser.py)、[viser_checks.log](viser_checks.log)、[viser.log](viser.log) |
| 帮助和非法参数 | 帮助及5个非法num-envs/steps/端口用例在启动前检查；[check_cli.py](check_cli.py)、[cli.log](cli.log) |
| 静态与依赖 | 语法、链接、Bash、15框架引用、模型SHA256、仅新增本包与源码版本；[check_static.py](check_static.py)、[static.log](static.log) |

## 启动问题与修复证据

第一轮脚本直接在头部导入pxr.UsdPhysics，Kit报告USD在SimulationApp前加载，随后缺少libusd_usdUtils.so并出现ABI符号错误，退出127，未到场景构造。删除该导入后，直接头部导入InteractiveScene运行类仍通过其依赖提前加载USD，第二轮同类失败。原始日志保留为none_4_usd_import_first.log、none_4_scene_import_second.log及对应runtime文件。

对照本地官方create_scene.py：头部仅导入配置和instantiate，InteractiveScene类型放TYPE_CHECKING块，运行时启动后instantiate(scene_cfg)按class_type加载实际构造器。材质读取直接用已创建的sim.stage.GetPrimAtPath/GetAttribute，不单独提前加载USD。随后4副本和2副本检查均通过，没有安装/卸载底层库。教程解释真实构造链，规范中加入这一顺序约定。

## 结论与局限

- 场景配置确实承担实体声明、创建、复制、批量提交及更新；脚本仍负责目标与实验时序。尚未引入Manager-based任务、奖励或回合终止，tasks从06开始承载这些内容。
- 局部重置比较在同一时刻完成；之后其他副本正常运动，不要求其永远不变。
- 物理参数示例只证明按副本选择写入与读回。质量/惯性同比缩放保持原几何、质心和惯性坐标定义；不当作真实附加负载标定，也不把固定pelvis质量差异解释为关节控制性能原因。
- 最大采样肘角误差约.04790rad，继承04有限刚度与负载下的控制边界；没有开展控制器调优。
- Viser协议检测包括模型位置批次数量、横纵向世界分布及变化的实际位姿载荷；不将压缩消息占位索引变化当作运动，也不声称人工视觉验收或Kit材质完整复现。已有透明度更新限制保留。
- 启动仍有Protobuf重复注册、无X显示、Ujitso、部分插件/颜色替换等提示，最终运行完成并返回0，不保证对所有任务都无影响。
- 默认地面仍使用官方资源与缓存，G1模型为本地资源；未宣称全工程完全离线、自由站立或训练有效。

## 独立复核

只读复核未发现运行阻断或API/数据语义错误，确认partial形状、字段构造、复位顺序、原点和质量/惯性后续读取。补充了configclass生成构造器、继承字段及无标注配置字段处理的教学解释。复核未修改文件、运行GPU或安装依赖。

## 最终交付核对

9个Python文件、15个官方源码引用、58个文档链接及Bash语法通过，四模型文件哈希与源字节保持。仅新增g1_parallel_scene 0.1.0，原295个包名称/版本未变；框架v3.0.0工作树干净，旧模型干净，.runtime保留，setup未创建。

Viser最终449步/2.245秒，检查实际二进制数组而非元数据占位索引：模型实例批次为1和4，35组批次覆盖横纵向世界分布，位姿载荷变化；viser_reset_check.log另核对选中状态与继续控制目标。最终cleanup.log确认8081释放、8080已有服务及GPU7原有任务保留。
