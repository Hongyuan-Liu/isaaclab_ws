# 专题 03 验证记录

日期：2026-11-07。主线教程和实现完成后运行检查，再将结果补回教程。

## 工程与来源

- 官方 v3.0.0 生成器创建 External / Blank：工程 `topics/03_robot_asset/g1_asset_inspection`，见 [generation.log](generation.log)。未生成或实现后续专题。
- 模型只读复制自用户指定的旧工作区。实际模型为独立嵌套仓库 `unitreerobotics/unitree_model`，提交 `323e350252b9c3aee9c40acbfdad84f6ce46a5ac`，区别于父仓库 Unitree RL Lab 的提交。
- 四 USD 文件逐字节与原始文件相同，并校验对应上游 Git blob / LFS oid；完整相对依赖未改变。[audit_asset.py](audit_asset.py) 和 [asset_audit.json](asset_audit.json) 记录来源、网格、质量、惯性、关节限位及原始驱动数值。
- 离线 USD 审计：单位米、Z向上，29转动关节、30刚体、50实例网格，质量合计33.341142 kg；质量和主惯性均正且有限，全部关节零位在原始限位内。
- 无外置mesh/纹理依赖，四个USD层本地齐全。OmniPBR.mdl 是材质运行时依赖，离线扫描未解析；未删除材质节点或编造替代文件，运行时未报告该模型几何缺失。
- 仅 `pip install --no-deps -e` 接入本工程。uv_build 在临时构建隔离环境中使用，不改写 Conda 运行依赖。见 [install.log](install.log)。

## 实际运行

已有环境：Conda isaaclab-3.0，Python3.12 / Isaac Sim6.2。实际设备为宿主机 GPU7、进程 cuda:0。测试前发现 GPU7 有其他 Python 进程，约2392 MiB，负载较低；仅运行本章小规模测试，没有停止其他进程。8080 为已有服务占用，因此本次 Viser 使用新增选项 `--viser-port 8081`。

| 检查 | 结果与证据 |
| --- | --- |
| 缺少实现的初始验收 | 明确失败“尚未实现 inspect_robot.py”，[runtime_before.log](runtime_before.log) |
| 资产加载与120步物理 | 通过，返回0：1实例/29关节/30刚体、fixed_base=True、张量(1,29)、质量约33.34114 kg；120步推进0.6秒、状态有限、根漂移0；见 [runtime_after.log](runtime_after.log)、[none.log](none.log) |
| 运行属性与源USD对照 | 按实际关节名称而非索引猜测，核对质量、角度限位、原有增益与力矩上限；角度及驱动的度/弧度换算后数值一致；工具 [check_runtime.py](check_runtime.py) |
| Viser模型与更新 | HTTP 200 + HTML；收到35条BatchedMeshesMessage、1条BatchedGlbMessage、36个shape节点和SceneNodeUpdateMessage，足以区别于只收到地面或空网页；[viser_checks.log](viser_checks.log) |
| Viser持续运行与退出 | 未设steps时持续运行，SIGINT后返回0；本次225步、1.125秒、根漂移0；Viser停止、SimulationContext清理、8081释放；[viser.log](viser.log) |
| CLI与参数 | 帮助和4个非法steps/端口用例在启动仿真前通过检查；[cli.log](cli.log)、[check_cli.py](check_cli.py) |
| 静态与依赖 | 7个Python文件、57个文档链接、Bash命令、15个源码引用与模型哈希通过；仅新增本工程0.1.0，原293个包未变；[static.log](static.log)、[check_static.py](check_static.py) |

正式命令从工作区根目录执行，沿用已有环境；详细启动环境在检查工具中记录，未手动修改用户已有服务配置。

## 结果解释与局限

- 固定基座由后端实际布尔值及根位置漂移共同检查；不把固定基座不倒当作自由站立能力。
- 无显示120步中最大关节目标偏差约0.00206 rad，说明固定根不等于固定全部关节，也不等于精确跟踪。没有进行控制器调参或训练。
- 本模型原始USD角度驱动使用度，运行时张量使用弧度；例如左髋pitch原始刚度约24.84493，运行时约1423.50952 N·m/rad，阻尼也按180/pi换算。None保持资产驱动不表示两个单位下打印数字应相同。
- 50个源网格与36个Viser消息形状节点不是同一计数定义，显示器存在几何分组/合批。自动客户端验证几何与状态传输，未声称人工浏览器视觉验收或完全复原Kit材质。
- 当前Viser依赖组合报告 batched_opacities / batched opacity updates 不支持，透明度更新存在限制；未为此修改依赖或官方后端。另有Newton颜色替换FutureWarning及既有Protobuf、无X、Ujitso、usdrt.population提示；运行仍完成预期步骤并返回0，不保证这些提示对其他任务都无影响。
- 官方地面从已有远程资产缓存读取，G1本身只依赖本地四层模型；不声称整个工程已验证完全离线启动。
- 未验证浮动基座、站立、训练或桌面Kit窗口。只核对源惯性正值与运行数据有限性，不代表已实机标定。

## 验收工具调整与独立复核

8080端口预检正确阻止测试抢占，见 [viser_port_preflight.log](viser_port_preflight.log)，随后使用8081。首次几何检查错误假设节点名含mesh，而官方实际为 `/model/shapes/shape_N`；当时已收到大量几何与状态，见 [viser_checks_first.log](viser_checks_first.log)。按实际命名修正工具，没有更改机器人实现以迁就测试；最终检查通过。

独立只读复核未发现阻断问题，确认xyzw、None增益、状态/目标区分、ReplicateSession登记和CLI关闭覆盖均与源码一致。复核建议补充刚度/阻尼单位，避免“等待浏览器”被理解为暂停物理，均已修正。复核本身未运行GPU或修改文件，运行结论来自上述工具。

属性对照工具曾用数字开头识别关节行，误把日志时间戳算入关节数量，见 runtime_parser_first.log。按两位索引后紧跟空格的实际格式修正，机器人物理运行本身已成功；最终重跑后再核对数值。

最终清理检查见 cleanup.log：GPU7保留既有任务约2404MiB，8080仍占用，测试8081空闲。没有遗留本次仿真服务。
