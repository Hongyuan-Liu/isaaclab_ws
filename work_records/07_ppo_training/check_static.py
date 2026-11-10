"""交付检查：语法、命令、文档链接、模型哈希、框架与安装包变化。"""

import ast
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote


root = Path(__file__).resolve().parents[2]
topic = root / 'topics/07_ppo_training'
project = topic / 'g1_standing_training'
files = [path for path in project.rglob('*.py') if 'logs' not in path.relative_to(project).parts]
for file in files:
    ast.parse(file.read_text(), filename=str(file))
print(f'Python syntax: {len(files)} files passed')
with (project / 'pyproject.toml').open('rb') as stream:
    config = tomllib.load(stream)
sources = [item['path'] for item in config['tool']['uv']['sources'].values() if 'path' in item]
for source in sources:
    assert (project / source).exists(), source
print(f'Official framework local paths: {len(sources)} passed')

documents = [topic / 'docs/用PPO训练G1站立并保存实验.md', project / 'README.md',
             project / 'src/g1_standing_training/assets/data/g1_29dof/来源说明.md',
             root / 'topics/README.md', root / 'topics/06_rl_environment/docs/把G1站立写成强化学习环境.md',
             root / 'work_records/07_ppo_training/VALIDATION.md']
count = 0
for document in documents:
    for command in re.findall(r'```bash\n(.*?)```', document.read_text(), re.DOTALL):
        subprocess.run(['bash', '-n'], input=command, text=True, check=True)
    for link in re.findall(r'\]\(([^)]+)\)', document.read_text()):
        if link.startswith(('https://', 'http://', '#', 'mailto:')):
            continue
        assert (document.parent / unquote(link.split('#', 1)[0])).exists(), (document, link)
        count += 1
print(f'Document links: {count} passed; Bash syntax passed')

model_dir = project / 'src/g1_standing_training/assets/data/g1_29dof'
audit = json.loads((model_dir / 'manifest.json').read_text())
source_dir = Path(audit['source_local_path'])
for relative, entry in audit['files'].items():
    content = (model_dir / relative).read_bytes()
    assert hashlib.sha256(content).hexdigest() == entry['sha256']
    assert content == (source_dir / relative).read_bytes()
print('Four model USD hashes and source bytes unchanged')

packages = dict(sorted((item.metadata['Name'], item.version) for item in metadata.distributions()))
before = json.loads((root / 'work_records/07_ppo_training/packages_before.json').read_text())
added = {name: version for name, version in packages.items() if name not in before}
assert added == {'g1_standing_training': '0.1.0'}, added
assert all(packages.get(name) == version for name, version in before.items())
(root / 'work_records/07_ppo_training/packages_after.json').write_text(json.dumps(packages, indent=2) + '\n')
print(f'Only installed package addition: {added}; {len(before)} existing packages unchanged')
imported = metadata.distribution('g1_standing_training')
url = json.loads(imported.read_text('direct_url.json'))
assert url['dir_info']['editable'] is True and url['url'].endswith('/topics/07_ppo_training/g1_standing_training')
assert (root / '.runtime').is_dir() and not (root / 'setup').exists()
assert subprocess.check_output(['git', '-C', str(root / 'IsaacLab'), 'describe', '--tags', '--exact-match', 'HEAD'], text=True).strip() == 'v3.0.0'
assert not subprocess.check_output(['git', '-C', str(root / 'IsaacLab'), 'status', '--porcelain'], text=True)
assert not subprocess.check_output(['git', '-C', str(source_dir.parents[3]), 'status', '--porcelain', '--', 'G1/29dof'], text=True)
print('Editable project path correct; framework clean at v3.0.0; source models clean; .runtime retained; setup absent')
