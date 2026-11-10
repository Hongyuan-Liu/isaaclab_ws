# 专题08实施计划

依据既定路线，inline执行；不另建工作树/提交。沿用现有环境，所有API以本地v3.0.0与RSL-RL5.5.1为准。

目标：独立g1_policy_evaluation工程，等配额比较初始/PD/训练策略，确定性回放、Viser、TorchScript/ONNX导出与数值验证。

- [x] 依赖快照、缺少评估入口时失败的验收；官方External/Blank生成，独立复制07的资产、任务、PPO配置，不复制训练入口或导入07运行代码。
- [x] 契约独立实现：同样按USD哈希/配置/任务函数AST核对；仅规范化明确的07/08包名前缀。检查点配套config/contract.json必须保留；初始网络取训练seed。动作顺序、全关节顺序、观测顺序见配置与导出manifest。
- [x] evaluate.py显式启动环境/wrapper/runner；比较使用同一任务和独立完整reset，同一测试seed，每副本同样回合配额；多余回合不计入。默认扰动保持；play单控制器可指定步数或持续运行，可选Viser。
- [x] export.py复用RSL官方JIT/ONNX方法，加载actor及归一化、eval模式；真实观测与随机输入核对原模型/JIT/ONNX输出。导出是80维观测到12维raw动作，不含物理/动作缩放/奖励。不承诺实机部署。
- [x] 先教程与实现，再GPU7验证：3组评估、加载拒绝、有限回放、导出数值、Viser真实几何/位姿与停止、语法链接/仅新增包/模型哈希；独立复核并补结果/导航/清理。

产物放工程内reports/、exports/，详细工具与日志放本目录。保留.runtime，不建setup，不改旧工作区或07。按参数含义+本例取值风格注释，行尾按段对齐。

Ruling: 正式compare各控制器改用独立进程和全新物理环境，复用同一入口与交互函数，避免reset未清理求解器缓存的影响。复核发现实际usd_path与固定模型哈希可脱节，增加仅允许包内已审计入口路径的校验。

全部完成，见VALIDATION.md、final_checks.log、static.log和cleanup.log。
