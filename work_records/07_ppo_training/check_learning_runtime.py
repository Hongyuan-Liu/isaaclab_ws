"""同条件、等回合配额的初始/PD/训练策略检查；不复用另一个专题的代码。"""

import json
import os
from pathlib import Path
import subprocess
import sys


record_dir = Path('work_records/07_ppo_training')
summary = json.loads((record_dir / 'learning_summary.json').read_text())
checkpoint = summary['result']['checkpoint']
results = {}
for mode in ('initial', 'pd', 'trained'):
    with (record_dir / f'eval_{mode}.log').open('w') as output:
        result = subprocess.run([sys.executable, 'work_records/07_ppo_training/check_policy.py',
                                 '--mode', mode, '--checkpoint', checkpoint], stdout=output,
                                stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, (mode, result.returncode)
    record = [json.loads(line.removeprefix('[EVAL] ')) for line in (record_dir / f'eval_{mode}.log').read_text().splitlines()
              if line.startswith('[EVAL] ')][0]
    assert len(record['episodes']) == 32
    assert all(sum(item['env'] == index for item in record['episodes']) == 2 for index in range(16))
    results[mode] = record
    print(mode, {key: value for key, value in record.items() if key != 'episodes'}, flush=True)
(record_dir / 'eval_results.json').write_text(json.dumps(results, indent=2) + '\n')
