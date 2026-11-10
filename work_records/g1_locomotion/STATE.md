# G1工程当前状态

工程位于projects/g1_locomotion，采用本地Isaac Lab v3.0.0、Isaac Sim 6.2/PhysX、Conda isaaclab-3.0。以宇树G1实际训练/play行为为功能基准；目录组织与可视化用法以工程README为准。

## 实现与运行

src/g1_locomotion以assets/tasks为核心；场景、命令、动作、观测、奖励、事件、终止和课程各放一个配置文件，由config/g1/env_cfg.py的G1VelocityEnvCfg组合。agents保存PPO配置，mdp只保留必要任务函数。scripts保留官方train.py/play.py及对应Shell命令，不恢复自建CLI、部署框架或重复统计层。

Shell默认物理GPU7：train4096副本、50000轮、关闭显示；play4副本、latest检查点、Viser。参数追加透传官方CLI，检查点使用绝对路径。工程已可编辑安装到现有环境，普通源码修改无需重装。

README统一说明安装、训练/续训、回放、远程桌面Kit、浏览器Viser和MP4录制。录制参数沿用官方接口；当前未安装moviepy，Kit远程窗口和MP4尚无实际显示/编码验收结论。

## 保留的验证证据

- ALIGNMENT_VALIDATION.md及alignment_*日志/结果：历史宇树功能对照，包含两奖励1000输入比较。该记录中的旧架构不是当前运行入口。
- simplification/VALIDATION.md：真实32副本×3轮训练、从检查点续训、Viser网格/动态姿态/Reset检查；短验证权重在工程logs/rsl_rl/g1_velocity/2026-11-10_07-25-54_lean_structure/model_2.pt。
- config_split/VALIDATION.md：训练/play/PPO配置拆分前后快照一致，5项核心测试及静态检查通过。
- projects_rename/VALIDATION.md：目录改名后可编辑安装、既有权重保持，GPU7、16副本原生续训1轮，优化器60→80。
- readme_cleanup/VALIDATION.md：当前README整理，官方帮助、默认值、示例参数与链接核对；没有实际生成MP4。

目前仅证明流程可运行，没有稳定站立或行走能力验收结论。

## 记录清理

2026-11-10按用户要求删除已废弃实现的代码备份、旧验证权重/导出文件、失效工具及重复文档过程记录。保留当前工程中的模型和全部权重、功能对照日志及当前验收证据。历史日志中的pro路径代表当时位置，不作为当前运行命令。清理范围和导航见../README.md。

工程现由工作区根Git仓库统一管理，原子工程Git元数据保存在本机.git_backups/projects/g1_locomotion/；官方IsaacLab是唯一子模块，工程源码与模型仍在原目录。此次未修改任务或训练行为。
