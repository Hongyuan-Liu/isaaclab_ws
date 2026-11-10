"""等待本次完整训练结束，再串行执行正式验收，避免与训练争用GPU。"""
from pathlib import Path
import subprocess
import sys
import time

records=Path('work_records/10_task_development')
deadline=time.monotonic()+1800
while '[RESULT] ' not in (records/'train_500.log').read_text():
    content=(records/'train_500.log').read_text()
    if 'Traceback (most recent call last)' in content:
        raise RuntimeError(content[-4000:])
    assert time.monotonic()<deadline, '等待训练超过30min'
    time.sleep(5)
for script,log in [('run_validation.py','validation_checks.log'),('analyze_learning.py','learning_analysis.log'),('check_results.py','results_checks.log')]:
    with (records/log).open('w') as output:
        result=subprocess.run([sys.executable,str(records/script)],stdout=output,stderr=subprocess.STDOUT,timeout=1200)
    print(script,result.returncode,flush=True)
    assert result.returncode==0,(script,(records/log).read_text()[-2500:])
