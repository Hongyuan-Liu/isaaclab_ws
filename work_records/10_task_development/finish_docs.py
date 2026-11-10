"""只在正式验收通过后，将真实指标、产物与导航写入教程。"""
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[2]
records=root/'work_records/10_task_development'
assert 'PASS 多目标实际高度' in (records/'results_checks.log').read_text()
trained=json.loads((records/'trained_result.json').read_text())
reports=json.loads((records/'evaluation_results.json').read_text())
summary=json.loads((records/'learning_summary.json').read_text())
doc=root/'topics/10_task_development/docs/独立开发G1目标高度跟踪任务.md'
rows=[]
for entry in reports:
    report=entry['report']
    result=next(item for item in report['results'] if item['mode']=='trained')
    rows.append(f"| {report['height']:.2f} | {result['mean_height']:.4f} | {result['height_rmse']*1000:.1f} | {result['settled_height_rmse']*1000:.1f} | {result['mean_horizontal_speed']:.4f} | {result['timeouts']}/32；失败{result['failures']} |")
initial_pd=[]
for mode in ('initial','pd'):
    results=[next(item for item in entry['report']['results'] if item['mode']==mode) for entry in reports]
    initial_pd.append(f"{'未学习网络' if mode=='initial' else '默认姿态PD'}：三个目标下全程高度RMSE为"+'、'.join(f"{r['height_rmse']*1000:.1f}mm" for r in results)+f"；平均回合时长范围{min(r['mean_seconds'] for r in results):.2f}–{max(r['mean_seconds'] for r in results):.2f}s，总失败{sum(r['failures'] for r in results)}/96回合。")
links='、'.join(f"[目标{entry['report']['height']:.2f}m完整报告]({os.path.relpath(entry['path'],doc.parent)})" for entry in reports)
content='''## 7. 实际验证与结论

2026-11-09在RTX3090物理GPU7上训练256副本、500轮（3,072,000条状态转移），策略参数确实更新，actor/critic及训练损失均为有限值。正式评估固定seed=2026，每目标、每控制器16副本×2完整回合，各组独立进程。以下是学习后策略：

| 目标高度m | 全程平均实际高度m | 全程高度RMSE mm | 第1秒后RMSE mm | 平均机体xy速度m/s | 10s超时/失败 |
| --- | --- | --- | --- | --- | --- |
'''+ '\n'.join(rows)+'\n\n'+'\n\n'.join(initial_pd)+'''

**结论：**学习后策略能根据目标改变真实根高度，并保持10秒直立；三个目标的全程高度误差均优于默认PD和未学习策略。默认PD不是“不会执行关节控制”，它只是维持同一组默认关节目标；此处的改善来自策略根据状态与目标调整腿部控制。高度仍有残余误差，低目标的起始调整也确实计入了全程指标。

这组结果只证明本训练种子与测试种子、三个固定高度、默认物理和平地条件下的效果。训练中包含目标切换，但本次正式报告没有单独测阶跃响应时间，不能据此声称任意切换、外力或地形都已验证。

'''+links+'''。模型与网络契约、配置、源代码快照、TensorBoard事件和model_499.pt保留在同一运行目录；不要只复制权重文件后丢掉元数据。

![训练回报与回合长度](../../../work_records/10_task_development/learning_curve.png)

训练曲线用于诊断是否收敛，任务能力结论来自上面的完整回合误差与生存对照。另已通过3轮短训练、2轮续训（恢复优化器和下一轮编号，改采样seed仍保留原策略初始化seed）、训练和策略回放两条入口的Viser网页/真实G1网格及姿态刷新、实际Reset按钮和Ctrl+C清理。中间策略诊断及训练显示验收使用空闲GPU6；正式训练与完整评估均为GPU7。所有本次服务均已停止。

详细证据见[验证记录](../../../work_records/10_task_development/VALIDATION.md)，不需要运行验证工具才能学习本章。

'''
s=doc.read_text()
a=s.index('## 7. 实际验证与结论');b=s.index('## 8. 独立开发时怎样排查问题',a)
s=s[:a]+content+s[b:]
checkpoint=Path(trained['checkpoint']).relative_to(root)
s=s.replace('CHECKPOINT=/把这里替换为本次运行输出的完整路径/model_499.pt',f'CHECKPOINT={checkpoint}')
s=s.replace('把实际输出的检查点设为后续变量；需保留相邻contract.json、config.json和run.json：','以下变量指向本章已验证的检查点；自己重新训练后，改为新输出的路径。需保留相邻contract.json、config.json和run.json：')
doc.write_text(s)
p=root/'topics/README.md';s=p.read_text().replace('专题 01–09 已完成并验证，可从下表进入各章，后续专题逐章实施。','专题 01–10 已完成并验证，可从下表进入各章。').replace('| 10 独立开发与验证一个新任务 |','| [10 独立开发与验证一个新任务](10_task_development/docs/独立开发G1目标高度跟踪任务.md) |').replace('先完成站立与小扰动恢复，再扩展到平地速度跟踪。','先完成站立与小扰动恢复，再扩展到平地速度跟踪和目标高度跟踪。');p.write_text(s)
p=root/'README.md';s=p.read_text().replace('最终完成 G1 站立和速度跟踪任务。','最终完成 G1 站立、速度跟踪和自行开发的目标高度跟踪任务。');p.write_text(s)
p=root/'work_records/topic_projects/专题规划.md';s=p.read_text().replace('专题 01–09 已完成并验证，其余专题逐章推进。','专题 01–10 已完成并验证；附录按学习需要补充。');p.write_text(s)
p=root/'topics/09_locomotion/docs/从站立扩展到前向速度跟踪.md';s=p.read_text().replace('下一专题结合这些模块自行完成新任务，见[专题目录](../../README.md)。','接着在[专题10：独立开发G1目标高度跟踪任务](../../10_task_development/docs/独立开发G1目标高度跟踪任务.md)中，结合这些模块自行完成新需求。');p.write_text(s)
print('PASS 教程已补入真实结果、产物、边界及完整导航')
