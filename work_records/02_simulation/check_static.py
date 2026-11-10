"""专题交付检查；不启动仿真，不修改运行环境。"""

import ast
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote


root = Path(__file__).resolve().parents[2]
topic = root / 'topics/02_simulation'
project = topic / 'simulation_basics'
python_files = list(project.rglob('*.py'))
for path in python_files:
    if '.git' not in path.parts:
        ast.parse(path.read_text(), filename=str(path))
print(f'Python syntax: {len(python_files)} files passed')

with (project / 'pyproject.toml').open('rb') as stream:
    config = tomllib.load(stream)
source_paths = [value['path'] for value in config['tool']['uv']['sources'].values() if 'path' in value]
for value in source_paths:
    assert (project / value).exists(), value
print(f'Official template local source paths: {len(source_paths)} passed')

documents = [
    topic / 'docs/让一个仿真世界运行起来.md',
    project / 'README.md',
    root / 'topics/README.md',
    root / 'topics/01_project/docs/创建工程并运行第一个任务.md',
    root / 'work_records/02_simulation/VALIDATION.md',
]
link_count = 0
for document in documents:
    for command in re.findall(r'```bash\n(.*?)```', document.read_text(), re.DOTALL):
        subprocess.run(['bash', '-n'], input=command, text=True, check=True)
    for value in re.findall(r'\]\(([^)]+)\)', document.read_text()):
        if value.startswith(('https://', 'http://', '#', 'mailto:')):
            continue
        target = unquote(value.split('#', 1)[0])
        assert (document.parent / target).exists(), (document, target)
        link_count += 1
print(f'Document file links: {link_count} passed')
print('Document Bash command syntax: passed')

packages = dict(sorted((item.metadata['Name'], item.version) for item in metadata.distributions()))
before = json.loads((root / 'work_records/02_simulation/packages_before.json').read_text())
assert packages == before, {
    key: (before.get(key), packages.get(key))
    for key in before.keys() | packages.keys()
    if before.get(key) != packages.get(key)
}
(root / 'work_records/02_simulation/packages_after.json').write_text(
    json.dumps(packages, indent=2, ensure_ascii=False) + '\n'
)
print(f'Installed package names and versions unchanged: {len(packages)} distributions')

assert (root / '.runtime').is_dir()
assert not (root / 'setup').exists()
tag = subprocess.check_output(['git', '-C', str(root / 'IsaacLab'), 'describe', '--tags', '--exact-match', 'HEAD'], text=True)
assert tag.strip() == 'v3.0.0', tag
assert not subprocess.check_output(['git', '-C', str(root / 'IsaacLab'), 'status', '--porcelain'], text=True)
print('Framework clean at v3.0.0; .runtime retained; setup absent')
