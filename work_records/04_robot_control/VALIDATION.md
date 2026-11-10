# 专题04验证记录

日期：2026-11-07。先写教程和实现，运行后将实际观察与结论补入教程。

## 来源、环境与范围

- 官方v3.0.0 External / Blank工程，生成结果见 [generation.log](generation.log)。入口 [control_joints.py](../../topics/04_robot_control/g1_joint_control/scripts/control_joints.py)，配置为本包assets/g1.py。
- 四层G1 USD及来源记录从03复制，不跨专题导入运行代码；逐文件SHA256保持，经核验的原模型来自Unitree模型库提交323e350252b9c3aee9c40acbfdad84f6ce46a5ac，质量33.341142 kg。
- 仅新增本工程可编辑安装，--no-deps，构建后端在临时隔离环境，不升级现有运行依赖。[install.log](install.log)。
- 已有Conda isaaclab-3.0、Python3.12、Isaac Sim6.2，宿主机GPU7 / 进程cuda:0。测试前GPU7已有低负载Python约2404MiB，8080已有服务；未停止其他进程，Viser使用8081。
- 固定基座与原USD驱动延续03，运行时仅将两肘Kp写为40、Kd写为2，保留25N·m限制。四阶段每200步，800步一轮，两轮1600步。

## 实际验证

| 检查 | 结果与证据 |
| --- | --- |
| 初始缺少实现 | 验收明确失败“尚未实现control_joints.py”，[runtime_before.log](runtime_before.log) |
| 无显示两轮控制 | 返回0，1600步/8秒、两次复位、根漂移0、状态有限；[check_runtime.py](check_runtime.py)、[runtime_after.log](runtime_after.log)、[none.log](none.log) |
| 关节选择、增益和限制 | 运行时左右肘索引21、22，按名称解析；实际Kp40/Kd2、力矩限25，目标均在源限位内 |
| 目标/状态分离 | 8次阶段切换时set_position前后q差为0，首次非零目标与当时状态不同，首个物理步也未瞬移到目标 |
| 方向与终点 | 正目标实际约(0.63606,0.34369)，负目标约(-0.25243,-0.10271)，最大阶段末误差0.0475737rad；全部阶段终点误差小于0.1rad的教学验收阈值 |
| 周期复位 | 第0、800步关节q/qd及三类目标归零；本次两轮左肘逐样本最大差0，未将此推为跨设备确定性保证 |
| CSV与曲线 | 1600条数据均有限，步前估计力矩均在±25Nm内；[joint_response.csv](joint_response.csv)、[plot_response.py](plot_response.py)、[joint_response.png](joint_response.png) |
| Viser几何与运动 | HTTP200+HTML，35条BatchedMeshes和1条BatchedGlb、36个模型形状节点，多个节点位姿更新不同；跨正向阶段后主动中断，返回0、8081释放；[check_viser.py](check_viser.py)、[viser_checks.log](viser_checks.log)、[viser.log](viser.log) |
| CLI与非法输入 | 帮助和4个非法steps/端口用例在启动Kit前通过检查；[check_cli.py](check_cli.py)、[cli.log](cli.log) |
| 源码、链接、模型与依赖 | 静态核对结果见 [check_static.py](check_static.py)、[static.log](static.log) |

## 可解释的结论与局限

1. 正反方向跟踪与重复复位通过；当前位置不能由设置目标立即改变，只有推进物理才产生控制响应。
2. 零目标也出现约0.047rad偏差，正负目标都有偏差。有限刚度在静态负载下需位置误差产生力矩；本次验证教学控制流程，没有进行控制器优化或单因素重力实验。
3. 隐式actuators.applied_effort为步前近似PD估计，不能当求解器真实力矩。CSV同一行的q/qd为步后状态，列名effort_est_start_Nm明确时刻。
4. 本次左肘反向目标切换估计达到-25Nm限制，只能据此说明遥测限幅，不能推断求解器实际瞬时力矩轨迹。
5. Viser自动客户端检查的是几何与变化的位姿消息，未声称人工浏览器视觉验收。现有组合报告batched_opacities/opacity updates不支持，透明度更新受限。另有既有Protobuf、无X、Ujitso、Newton颜色替换及usdrt等提示；程序完成预期行为并返回0，未修改底层依赖。
6. 未实现纯速度/纯力矩运行模式，仅通过实际清零接口及教程对照说明控制项关系。未训练策略、未验证浮动站立或实机效果。
7. 默认地面沿用官方资源与缓存，不声称工程完全离线启动。周期按仿真时间控制，不承诺浏览器按相同现实秒数播放。

## 复核与清理

独立只读复核完成，无阻断或需要修改的实质性API问题。已核对局部关节顺序、物理状态/内部状态/三类命令复位、运行时增益与隐式执行器实时绑定、步进缓存顺序、估计力矩与步后状态的时刻、根坐标及单位。复核未修改文件、未运行GPU或安装依赖。测试服务只停止本次创建的进程组，不影响已有8080或其他GPU任务。

交付检查通过：7个Python文件、15个源码引用、65个文档链接与Bash语法、四层模型哈希均正确；仅新增g1_joint_control 0.1.0，原有294个包不变。源模型及框架v3.0.0保持干净，.runtime保留，setup未创建。最终cleanup.log确认8081释放，8080与GPU7已有任务保留。
