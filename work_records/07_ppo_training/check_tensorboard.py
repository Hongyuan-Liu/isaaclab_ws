"""确认已有训练事件能被真实TensorBoard HTTP服务读取，并清理本次服务。"""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


with socket.socket() as probe:
    assert probe.connect_ex(('127.0.0.1', 6007)) != 0
log = Path('work_records/07_ppo_training/tensorboard.log')
with log.open('w') as output:
    process = subprocess.Popen([
        'tensorboard', '--logdir', 'topics/07_ppo_training/g1_standing_training/logs/rsl_rl/g1_standing',
        '--host', '127.0.0.1', '--port', '6007', '--load_fast=false',
    ], stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 50
        while True:
            assert process.poll() is None, log.read_text()
            try:
                with urllib.request.urlopen('http://127.0.0.1:6007/', timeout=2) as response:
                    assert response.status == 200
                with urllib.request.urlopen('http://127.0.0.1:6007/data/plugin/scalars/tags', timeout=2) as response:
                    tags = json.load(response)
                runs = [name for name, values in tags.items() if 'Loss/value' in values]
                if runs:
                    print(f'TensorBoard HTTP200, scalar plugin, Loss/value in {len(runs)} runs: passed', flush=True)
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            assert time.monotonic() < deadline, log.read_text()
            time.sleep(0.5)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
with socket.socket() as probe:
    assert probe.connect_ex(('127.0.0.1', 6007)) != 0
print(f'TensorBoard stopped and port6007 released, code={process.returncode}: passed', flush=True)
