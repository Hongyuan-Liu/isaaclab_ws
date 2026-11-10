"""根据真实完整回合判断任务能力，而不是用训练回报替代验收。"""
import json
from pathlib import Path

records=Path('work_records/10_task_development')
reports=json.loads((records/'evaluation_results.json').read_text())
trained=[]
for entry in reports:
    report=entry['report']
    by_mode={result['mode']:result for result in report['results']}
    assert set(by_mode)=={'initial','pd','trained'}
    for result in by_mode.values():
        assert result['counts']==[2]*16 and len(result['episodes'])==32
        assert result['timeouts']+result['failures']>=32
    result=by_mode['trained']
    trained.append((report['height'],result))
    print(json.dumps({'target':report['height'],**{key:value for key,value in result.items() if key not in ('episodes','counts')}},indent=2))
    assert result['mean_seconds'] >= 9.5, '未达到稳定存活示例要求，应如实报告并继续排查'
    assert result['height_rmse'] < by_mode['pd']['height_rmse'], '没有超过默认PD的全程误差'
    assert result['height_rmse'] < .04, '高度跟踪误差仍大，不能宣称完成能力示例'
assert trained[-1][1]['mean_height']-trained[0][1]['mean_height']>.04, '不同目标未引起足够的实际高度变化'
print('PASS 多目标实际高度有变化，误差优于PD，完整回合存活达标')
