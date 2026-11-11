# 专题12—14验收记录

日期：2026-11-11。环境：既有Conda `isaaclab-3.0`，Python 3.12，本地Isaac Lab v3.0.0，RSL-RL 5.5.1。CPU检查与GPU运行分别记录；GPU、安装和可视化由主代理串行执行。本组未修改IsaacLab、旧Unitree或独立参考工程，没有自动提交/推送。

## CPU与静态检查

从工作区根目录、激活现有环境后：

```bash
python -m compileall -q topics/12_training topics/13_policy_playback topics/14_task_extension
python -m unittest discover -s work_records/course_12_14/tests -v
python work_records/course_12_14/check_configs.py
python topics/14_task_extension/g1_task_extension/scripts/check_model.py
for script in topics/{12_training/g1_ppo_training,13_policy_playback/g1_policy_playback,14_task_extension/g1_task_extension}/scripts/*.sh; do
  bash -n "$script"
done
```

本组CPU执行器实际为`/home/liuhongyuan/miniconda3/envs/isaaclab-3.0/bin/python`。结果：

- Python编译、6个Shell分别语法检查、训练/play/评估帮助均exit 0；帮助输出在`train_help.txt`、`play_help.txt`、`evaluate_help.txt`。
- 初版[4项CPU回归](cpu_tests.log)通过。最终总审发现普通字典相等不检查项的声明顺序，主代理增加动作项/观测项重排回归，[修改前两项失败](../course_completion/review_regression_red.log)，补充显式保序比较后**6项全部通过**。最终[测试源码](tests/test_evaluation_stats.py)保留对应回归；兼容的trained检查点也完成GPU复测exit 0。
- [配置与模型核对](config_model_check.json)exit 0：3个速度任务解析到ManagerBasedRLEnv，默认4096副本、0.02 s控制周期、actor隐藏层512/256/128；每包4个USD大小/SHA256与当前manifest一致。Standing命令和上限为零，play后仍为零，gait/clearance关闭，姿态项权重-0.2，独立实验名正确。
- [离线USD结构](model_structure.json)exit 0：米制、Z上轴、29个转动关节、30个刚体，ArticulationRoot在pelvis，依赖层可打开。USD遍历顺序不等于实际仿真关节顺序，离线属性不等于运行时驱动响应。
- [本地链接与Shell检查](link_check.json)通过；三工程pyproject相对源码路径为`../../../IsaacLab`，生成器LFS过滤已移除，USD按根仓库约定使用普通Git二进制。

TorchScript和RigidBodyMaterialCfg弃用提示不视为本次失败。主代理将13评估和14姿态函数改为显式`.torch`读取，避免依赖ProxyArray隐式转换；三组评估及Standing的GPU复测均exit 0。

## 模型身份边界

当前模型文件与当前manifest一致，可以检查文件完整性，但不是检查点训练时模型身份的不可变证据。评估器在评估时读取保存路径下当前USD/manifest，若训练后两者同时替换，不能据此证明训练时使用的模型；旧路径不存在也会停止。正式实验应随检查点归档训练开始时的模型清单/SHA256和代码版本。13文档明确此边界，trained报告含`model_identity_scope`，本组没有把它描述成完整自动兼容证明。

## GPU训练与续训

[smokes.json](../course_completion/smokes.json)记录实际命令、退出码、现实耗时及物理GPU7。任务显式配置PhysxCfg，没有注册physics预设，运行时不追加`physics=isaacsim_physx`。三任务官方train均使用`--num_envs 8 --max_iterations 2 --run_name course_check --device cuda:0 --viz none`。

| 任务 | 日志 | 退出码 | 检查点 |
| --- | --- | --- | --- |
| G1PpoTraining-Velocity-G1 | [12_train.log](../course_completion/12_train.log) | 0 | model_1.pt |
| G1PolicyPlayback-Velocity-G1 | [13_train.log](../course_completion/13_train.log) | 0 | model_1.pt |
| G1TaskExtension-Standing-G1 | [14_standing_train.log](../course_completion/14_standing_train.log) | 0 | model_1.pt |

[checkpoints.json](../course_completion/checkpoints.json)记录绝对路径。三检查点保存iter 1，含actor_state_dict、critic_state_dict、optimizer_state_dict、iter、infos。Standing日志出现新standing_posture项，不含关闭的gait/clearance。每轮8×24=192条状态转移，2轮共384条，每副本48环境步；只证明采样、更新和落盘可执行。

12从`model_1.pt`追加2轮，`--run_name course_resume`，exit 0，现实耗时18.61 s，新运行目录保存`model_2.pt`，见[续训日志](../course_completion/12_resume.log)与smokes实际参数。RSL-RL从保存编号1开始执行1、2两轮，因此不能把最终编号差1误读为只执行1轮，也不代表恢复了中断时的全部环境状态。

## 三种控制方式的完整回合配额

三组均为物理GPU7、2副本×每副本2个完整回合，seed42，机体系命令`(0.3,0,0)`，单位m/s、m/s、rad/s，回合上限2 s。固定默认初态，关闭观测噪声、启动材质/质量随机化、推扰和课程。三组均exit 0，`episodes_per_env=[2,2]`。

| 控制 | 线速度误差 m/s | 偏航误差 rad/s | 平均回合 s | 失败比例 |
| --- | --- | --- | --- | --- |
| [默认PD](../course_completion/evaluation_pd.json) | 0.2814 | 0.0053 | 1.22 | 100% |
| [初始化网络](../course_completion/evaluation_untrained.json) | 0.2797 | 0.0121 | 1.30 | 100% |
| [2轮训练网络](../course_completion/evaluation_trained.json) | 0.2892 | 0.0307 | 1.18 | 100% |

误差在步前采样，先取回合均值，再对等额完整回合等权平均。三组全部失败，且回合长度不同；更早失败只统计更短一段状态，因此较小误差不能单独解释为能力改善。这里仅验证控制模式、等配额统计和报告执行，不宣称学会走路。教程正式示例使用每副本5回合、20 s上限和0.5 m/s目标，与这次短验证明确区分。

13评估器固定Velocity任务；Standing权重不能直接当成其站立评估，完整站立能力仍需对应任务与姿态指标的等配额验收。

## 显示、录制与导出

录制可选依赖隔离于`.runtime/video-python`：MoviePy1.0.3、Decorator4.4.2、Proglog0.1.12、Imageio-ffmpeg0.6.0，没有降级原Conda包。仅录制进程加`PYTHONPATH="$PWD/.runtime/video-python${PYTHONPATH:+:$PYTHONPATH}"`。安装专题包使用`python -m pip install --no-deps -e <工程>`，由pip临时隔离构建后端，保留运行依赖。

[play_recording_probe.py](../course_completion/play_recording_probe.py)使用同一官方run_play_cli，进程内配置Kit离屏查看器和24步录制器，没有修改安装包/持久注册，也没有另写物理循环。结果见[play_artifacts.json](../course_completion/play_artifacts.json)：

- MP4含24帧、320×180、50 fps，时长0.48 s，完成实际场景捕获、编码和解码。
- 官方play自动导出JIT/ONNX；JIT零输入输出动作形状`(1,29)`，ONNX checker通过结构检查。没有据此宣称ONNX实际推理或实机部署通过。
- 保存帧经查看有明显渲染采样噪声；[录制日志](../course_completion/play_recording.log)中NGX/Optix降噪错误尚未解决。因此只判定短片/导出管线通过，不称高画质，也不称Kit桌面窗口已确认。

[viser.json](../course_completion/viser.json)中policy项记录：官方play选`--viz viser --real-time`，HTTP200，4个WebSocket包共4288233字节，含8条BatchedMeshesMessage；Ctrl+C后exit 0，端口释放。已验证页面服务与场景消息通路，没有人工本地浏览器或远程桌面画面确认。

## 源码与教学结论

12沿官方分发、配置解析、launch、gym.make、wrapper、runner和真实learn消费者解释训练，核对批次/PPO更新/恢复编号。13区分普通play与控制条件固定的专项评估，明确等配额、步前采样及短回合偏差。14逐项说明Standing新增目标及继承机制，区分离线USD、固定基座响应与浮动基座能力。

已通过的短检查只证明管线和数据关系。长期稳定站立、20 s速度跟踪、多种子泛化、推扰恢复、新机器人及实机效果均不在本次达标结论内。人工浏览器/桌面窗口确认与NGX/Optix降噪问题仍未完成。
