# projects目录改名验证

pro/已整体移动为projects/，g1_locomotion通过pip install --no-deps -e重新接入。框架与旧工作区未修改。

原有7个权重哈希、302个包名称及版本、工程Git状态保持不变。5项核心测试与官方train/play帮助通过，35个文档链接无失效，相对框架依赖路径有效。

使用GPU 7（RTX 3090）、16副本，从lean_structure/model_2.pt恢复并追加1轮训练。日志正常结束并清理SimulationContext，优化器步数60→80。输出位于2026-11-10_08-13-29_projects_path_check/model_2.pt，证明新路径可加载原有检查点继续更新；不代表已学会稳定行走。

未启动可视化服务；检查无本工程训练或回放Python进程残留。历史训练快照和历史工作记录中的pro路径保留。详细核验见verification.json及resume.log。
