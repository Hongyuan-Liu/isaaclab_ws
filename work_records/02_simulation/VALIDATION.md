# 专题 02 验证记录

日期：2026-11-07。最终教程与实现先完成，再实际验证并补回结论。

## 来源与实现

- 环境沿用 `isaaclab-3.0`，Python 3.12 / Isaac Sim 6.2；未安装或升级包。
- 框架标签 `v3.0.0`，提交 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`，源码未改。
- 官方生成器创建 External / Blank，生成结果见 [generation.log](generation.log)。
- 生成命令：`isaaclab --new --non_interactive --task_type external --project_path /mnt/data2/home/liuhongyuan/workspace/isaaclab_ws/topics/02_simulation --name simulation_basics --author liuhongyuan --initial_content blank`。
- 最终脚本为 [run_simulation.py](../../topics/02_simulation/simulation_basics/scripts/run_simulation.py)，空场景、同一循环可选 Viser，全部导入位于文件头部。
- 不注册任务、不调用 PPO、不安装当前 Blank 包；直接脚本只使用已有框架与标准库。

## 检查及实际结果

测试前 GPU 均为 1 MiB / 0%，8080 未占用。最终检查所有 GPU 恢复 1 MiB / 0%，8080 已释放。实际选择宿主机 GPU 7，进程内 `cuda:0`。

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| CLI 帮助与非法参数 | 帮助返回 0；steps=0/-1、dt=0/nan/inf、render-every=0 均返回 2，且未启动 Kit | [check_cli.py](check_cli.py)、[cli_final.log](cli_final.log) |
| 无显示，120 步、dt=0.01 | 返回 0；计数 120，仿真时间 1.2 秒，正式循环现实耗时 0.083617 秒，清理完成 | [none_final.log](none_final.log) |
| Viser，间隔 2，不设 steps | HTTP 200/HTML；WebSocket 收到 WorldAxes、GUI、相机消息；无模型网格符合空场景 | [check_viser.py](check_viser.py)、[viser_checks.log](viser_checks.log) |
| 持续运行和退出 | 连接后持续运行，SIGINT 后返回 0；记录 2464 步、24.64 秒仿真时间；Viser 停止、SimulationContext 清理、8080 释放 | [viser.log](viser.log)、[viser_checks.log](viser_checks.log) |
| 语法、链接、依赖与框架 | 6 个 Python 文件、15 个源码路径、52 个文档链接及 Bash 语法通过；293 个安装包名称/版本未变；框架干净 | [check_static.py](check_static.py)、[static.log](static.log) |

正式无显示命令：

```bash
CUDA_VISIBLE_DEVICES=7 OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 python topics/02_simulation/simulation_basics/scripts/run_simulation.py --device cuda:0 --steps 120 --dt 0.01 --viz none
```

其中线程数与无缓冲设置用于本次测试，用户教程保留简明命令；`OMNI_KIT_ACCEPT_EULA=yes` 表示接受 NVIDIA 软件许可。Viser 命令在验证工具内显式记录，并由工具对本次启动的独立进程组发送 SIGINT，异常时也负责清理自身子进程。

## 源码复核与范围

- `SimulationContext.step` 不依据 render_interval 自动取模。脚本显式在第 N 个物理步满足取模条件时传入 render=True，并配置相同的 render_interval。
- 无显示仅证明空场景生命周期、步数与时间统计可运行；不证明接触、机器人控制或步长精度。
- Viser 自动客户端仅验证空视图初始化、通信和退出；未声称人工浏览器视觉验收，未测试桌面 Kit 窗口，也未验证资产网格显示。
- 默认 Viser 的坐标参照不属于物理碰撞对象。本章没有地面。
- 运行时启动器尚在构造、未进入 with 主体之前的中断，不能由主体的 finally 保证清理；文档已按复核意见限定保证范围。
- 最终空场景设 use_fabric=False：无需 Fabric 高速状态同步，物理计算仍在 GPU 7。最终日志未再出现反复 GPU 变换更新回退警告。

启动仍出现 Protobuf health.proto 重复注册、无 X 显示、Ujitso 接口版本、carb 插件及 usdrt.population 提示。两种最终测试均完成预期流程并返回 0；没有修改底层依赖，也不认定这些提示对其他任务必然无影响。

## 初版诊断与复核

初版曾直接生成 USD 地面，见 [实施计划与调整](PLAN.md)。协议诊断只有 WorldAxes、ambient_light 和 GUI/相机，没有模型节点，见 [诊断输出](viser_checks_diagnostic.log)。本地 create_newton_builder 在非 Newton 物理下返回空 builder；ViserVisualizer 使用该 builder 的已登记模型，没有遍历整个 USD 自动补齐形状。本章收敛为空场景，资产接入留到对应专题，未修改官方框架或增加自制后端。

初版日志保留为 `none.log`、`viser_attempt2.log`、`viser_diagnostic.log`，与最终 `none_final.log`、`viser.log` 区分。

独立只读复核确认最终脚本与教程对空场景、use_fabric、设备、刷新、初始化及清理的描述一致，没有阻断问题。复核未运行 GPU、未修改文件；实际运行证据由以上测试日志提供。
