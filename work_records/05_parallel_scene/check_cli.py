"""检查脚本帮助和非法参数在启动仿真前退出。"""

from pathlib import Path
import subprocess
import sys


script = Path('topics/05_parallel_scene/g1_parallel_scene/scripts/run_parallel_scene.py')
assert script.is_file(), '尚未实现 run_simulation.py'
help_result = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True, timeout=60)
assert help_result.returncode == 0, help_result.stderr
for option in ('--steps', '--viser-port', '--num-envs', '--device', '--viz'):
    assert option in help_result.stdout, option
assert 'KitLauncher initialization complete' not in help_result.stdout + help_result.stderr

for arguments in (
    ['--steps', '0'], ['--num-envs', '0'], ['--num-envs', '1'], ['--viser-port', '0'], ['--viser-port', '65536'],
):
    result = subprocess.run([sys.executable, str(script), *arguments], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, (arguments, result.returncode, result.stderr)
    assert 'error:' in result.stderr, (arguments, result.stderr)
    assert 'KitLauncher initialization complete' not in result.stdout + result.stderr
print('Help and 5 invalid-argument cases passed without starting Kit')
