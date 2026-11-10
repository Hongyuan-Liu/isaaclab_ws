"""专题 01 的静态、安装和注册验收，不启动仿真。"""

import ast
from importlib import metadata
import json
from pathlib import Path
import re
import runpy
import subprocess
import tomllib
from urllib.parse import unquote

import gymnasium as gym

from isaaclab.cli import load_external_tasks


root = Path.cwd().resolve()
project = root / 'topics/01_project/cartpole_basics'
documents = [root / name for name in (
    'README.md', 'AGENTS.md', 'topics/README.md', 'topics/专题编写规范.md',
    'topics/01_project/docs/创建工程并运行第一个任务.md',
    'topics/01_project/cartpole_basics/README.md',
)]
link_count = block_count = 0
for path in documents:
    content = path.read_text()
    assert 'topic01_project' not in content, path
    for target in re.findall(r'\]\(([^)]+)\)', content):
        if '://' in target or target.startswith('#'):
            continue
        assert (path.parent / unquote(target.split('#')[0].strip('<>'))).exists(), (path, target)
        link_count += 1
    for language, code in re.findall(r'```(bash|python)\n(.*?)```', content, re.S):
        if language == 'bash':
            result = subprocess.run(['bash', '-n'], input=code, text=True, capture_output=True)
            assert result.returncode == 0, (path, result.stderr)
        else:
            ast.parse(code)
        block_count += 1

python_files = list(project.rglob('*.py'))
for path in python_files:
    ast.parse(path.read_text(), filename=str(path))
config = tomllib.loads((project / 'pyproject.toml').read_text())
assert config['project']['name'] == 'cartpole_basics'
assert config['project']['entry-points']['isaaclab.tasks'] == {'cartpole_basics': 'cartpole_basics.tasks'}
sources = [(project / source['path']).resolve() for source in config['tool']['uv']['sources'].values() if 'path' in source]
assert len(sources) == 15
assert all(path.exists() and path.is_relative_to(root / 'IsaacLab') for path in sources)

entries = metadata.entry_points(group='isaaclab.tasks')
assert not any(entry.name in ('topic01_project', 'isaaclab_demo') for entry in entries)
own_entries = [entry for entry in entries if entry.name == 'cartpole_basics']
assert len(own_entries) == 1
module = own_entries[0].load()
assert Path(module.__file__).resolve() == project / 'src/cartpole_basics/tasks/__init__.py'
load_external_tasks()
assert 'Topic01Project-Balance-Cartpole' not in gym.registry
assert 'IsaaclabDemo-Balance-Cartpole' not in gym.registry
namespace = runpy.run_path(str(project / 'tests/test_registration.py'))
namespace['test_task_registrations']()
spec = gym.spec('CartpoleBasics-Balance-Cartpole')

before = json.loads((root / 'work_records/01_project/packages_before.json').read_text())
after = {dist.metadata['Name']: dist.version for dist in metadata.distributions()}
removed = {name: version for name, version in before.items() if name not in after}
added = {name: version for name, version in after.items() if name not in before}
changed = {name: (version, after[name]) for name, version in before.items() if name in after and after[name] != version}
assert removed == {'topic01_project': '0.1.0'}, removed
assert added == {'cartpole_basics': '0.1.0'}, added
assert not changed, changed
(root / 'work_records/01_project/packages_after.json').write_text(json.dumps(after, indent=2, sort_keys=True))
assert (root / '.runtime').is_dir() and not (root / 'setup').exists()
assert {path.name for path in (root / 'topics/01_project').iterdir()} == {'docs', 'cartpole_basics'}
assert not (root / 'topics/topic01_project').exists()
assert subprocess.check_output(['git', '-C', 'IsaacLab', 'describe', '--tags', '--exact-match', 'HEAD'], text=True).strip() == 'v3.0.0'
assert not subprocess.check_output(['git', '-C', 'IsaacLab', 'status', '--porcelain'], text=True)

print(f'Documents: {len(documents)}, valid local links: {link_count}, valid code blocks: {block_count}')
print(f'Python files: {len(python_files)}, valid framework source paths: {len(sources)}')
print(f'Installed project source: {module.__file__}')
print(f'Task registration passed: {spec.id}, {spec.entry_point}')
print(f'Package delta: removed {removed}, added {added}; existing versions unchanged')
print('Framework clean at v3.0.0; .runtime preserved; setup absent')
