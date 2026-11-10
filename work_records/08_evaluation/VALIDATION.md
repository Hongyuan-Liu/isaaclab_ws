# 专题08验证记录

本地v3.0.0、已有Conda isaaclab-3.0 / RSL-RL5.5.1 / PhysX，2026-11-09。测试前全部GPU空闲，本次物理GPU7、进程cuda:0。沿用已有ONNX/ONNX Runtime，不新增运行库。

官方External/Blank生成并--no-deps安装，独立复制07模型/任务/网络配置，无跨专题运行导入。初次验收在缺少evaluate.py时实际触发AssertionError，随后完成教程与实现再仿真。

## 评估与回放

首轮在同一环境中reset比较，已记录compare.log；正式实现改为每组独立进程创建新物理环境，避免warm-start缓存影响。最终日志compare_final.log为交付依据。每组16副本、每副本2回合、测试seed2026、扰动保持开启。

play.log：单控制器trained、4副本、200环境步，正常退出。有限回放不作为完整评估。

## 导出

export.log：使用官方RSL-RL方法，JIT和ONNX实际写出并重新加载。80条真实观测+80条随机输入，总160条；JIT对照误差0，ONNX Runtime CPU对照最大误差1.9073486328125e-6，allclose atol/rtol=1e-5通过。ONNX固定batch1逐行检查；JIT批量检查。输出含归一化及确定性raw动作，不含wrapper裁剪/PD目标转换。

## CPU与复核

cpu.log：2个help、6种非法参数、匹配跨包契约、奖励/网络不匹配拒绝、登记测试函数通过。

独立只读复核发现实际usd_path可能与固定目录哈希脱节。已添加仅允许包内审计入口的路径检查，path_guard.log验证替换成另一USD时在启动前拒绝。其余actor-only加载、eval归一化、配额统计与导出接口与本地源码一致。

## 最终记录

正式compare_final.log结果：initial均值回报0.450344/时长1.18s/32失败；pd为0.435756/1.16s/32失败；trained为9.046075/9.8075s/28超时4失败。每组counts均为16行全2，与07独立进程结果一致。Viser的HTTP/实际二进制几何位姿与中断关闭见viser_checks.log；语法、链接、模型哈希及包版本见static.log，最终进程与端口状态见cleanup.log。原始日志与工具均在本目录，学习入口见[教程](../../topics/08_evaluation/docs/评估回放与导出G1策略.md)。
