# 专题06实施与验证记录

日期：2026-11-07。学习入口：[把G1站立写成强化学习环境](../../topics/06_rl_environment/docs/把G1站立写成强化学习环境.md)。

## 范围与环境

采用已授权路线中的专题06；本地官方v3.0.0生成External/Blank工程g1_standing_env，独立包、模型和任务。不跨专题导入运行代码，不提前接入PPO，不改旧工作区。

已有Conda isaaclab-3.0 / Python3.12 / Isaac Sim6.2 PhysX。测试前GPU7已有用户进程约2404MiB、2%负载，原Viser8080服务PID1768946；保留它们。此次使用GPU7，进程内cuda:0，测试Viser端口8081。

生成命令与输出见[generation.log](generation.log)。仅执行本工程`pip install --no-deps -e`，见[install.log](install.log)，不更新现有仿真依赖。

## 实现与回归

- 任务配置实际构造ManagerBasedRLEnv；Action/Observation/Reward/Termination/EventManager执行对应职责。12腿关节动作、80维观测，浮动基座本地G1；全29关节保持显式PD默认目标。默认姿态参考只读同源Unitree配置。
- 物理dt=.005，环境decimation=4，step_dt=.02，回合上限10s。奖励按官方管理器积分；同时保留失败、超时和终态观测语义。
- 先写[机制验收工具](check_mechanisms.py)，缺少实现时明确失败，见[mechanisms_before.log](mechanisms_before.log)；完成教程与代码后运行真实环境，见[mechanisms_after.log](mechanisms_after.log)。
- 独立只读复核对照了本地框架源码，发现Blank模板测试仍断言本包没有任务。用现有Python直接调用测试函数复现AssertionError（[registration_before.log](registration_before.log)），改为校验实际任务ID、构造器及配置路径；再次调用通过，见[registration_after.log](registration_after.log)。已有环境未安装pytest，使用标准库runpy调用同一个断言函数，未新增测试依赖。

## 真实交互

用[check_runtime.py](check_runtime.py)分别执行教程零/随机动作入口。4副本、seed42，每次300环境步、1200物理步、6s仿真时间，正常退出。实际环境类ManagerBasedRLEnv，fixed_base=False，观测(4,80)、动作(4,12)，奖励7项、终止3项、reset/interval事件各1项。无NaN/Inf，无Viser服务启动。

| 输入 | 每副本失败次数 | 每副本超时次数 | 原始日志/验收 |
| --- | --- | --- | --- |
| zero | [5,5,5,5] | [0,0,0,0] | [none_zero.log](none_zero.log)、[runtime_zero.log](runtime_zero.log) |
| random [-.5,.5] | [5,5,5,5] | [0,0,0,0] | [none_random.log](none_random.log)、[runtime_random.log](runtime_random.log) |

结论：输入、管理器、物理和自动重置可以连续运行；默认PD不能维持站立。失败次数相同不代表两个输入效果相同；不是完整回合配额的策略评估，没有训练收益结论。

## 定向机制验收

全部通过，详见[mechanisms_after.log](mechanisms_after.log)：

1. 全关节顺序与12动作preserve_order匹配；非策略17关节目标等于默认值。
2. raw=100仅进入process_actions，处理后目标为每侧[1.2,.45,1,1.6,.4,.2]rad；未向物理施加该大动作。
3. env0各加权奖励率求和×.02=0.0190596719，与env.step奖励相同。
4. 在同一步前把env0根z写到.3m、env1计数设到上限前一步。terminated=[T,F,F,F]、truncated=[F,T,F,F]；返回计数[0,0,6,6]。前两行关节状态与目标恢复默认，其余行继续。
5. env0的final_obs根高度<.5m；返回policy中前两行根高度=.8m，证实Same-Step返回新初态。
6. 通过EventManager.apply(interval,dt=5)推进事件计时使其到期；4副本xy增量在±.25m/s内且非零，其余根COM速度分量不变。此干预仅检查调用和速度变化，不是物理扰动恢复能力评估。

自然运行6s且很快失败，未用它声称覆盖10s超时或自然扰动；超时和扰动用上述定向检查覆盖。

## Viser

[check_viser.py](check_viser.py)启动同一check_env入口，--viz viser --viser-port8081，不给--steps。HTTP200且HTML有效；解码真实WebSocket二进制位姿，收到36个模型形状节点、1/4实例批次，35批具有四副本世界坐标跨度，多节点位姿持续变化。环境发生失败和自动复位；无步数上限时持续运行。

向本次独立进程组SIGINT，返回码0；环境、服务器清理，8081释放。原始[viser.log](viser.log)、[viser_checks.log](viser_checks.log)。SIGINT可能在物理子步之间打断：本次完成59环境步但累计239物理步，不能把中断运行也要求为完整环境步的4倍；有界完整运行满足300×4=1200。

## 辅助检查与边界

- [cli.log](cli.log)：帮助与7种非法参数通过，均未启动Kit。
- [discovery.log](discovery.log)：isaaclab list_envs找到唯一ID G1StandingEnv-Stand-G1，RL Libraries=(none)，本章未加算法配置。
- 最终静态检查涵盖Python/Bash语法、文档链接、15个本地框架引用、模型哈希与旧来源字节、可编辑路径、包版本不变、官方源码与源模型干净、.runtime保留及setup缺失；结果记录[static.log](static.log)。
- 运行时原有Protobuf重复注册、CUDA_VISIBLE_DEVICES提示，以及Viser不支持批量透明度的警告仍可出现；本次关键数据与退出检查通过，不把日志没有警告作为验收标准。

本章只完成环境。未训练策略，未验证长期站立、扰动恢复、实机控制或其他仿真后端。
