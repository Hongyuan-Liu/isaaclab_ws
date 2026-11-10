"""回归：同目录四个正确USD不能替代对实际入口USD的校验。"""
import json
from pathlib import Path
import shutil
import tempfile
import yaml
from isaaclab_rl.rsl_rl import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
from g1_height_tracking.experiment import build_contract,SnapshotLoader,validate_native_checkpoint
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg
from g1_height_tracking.tasks.height.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

checkpoint=Path(json.loads(Path('work_records/official_training_cli/smokes.json').read_text())[-1]['checkpoint'])
current=build_contract(G1HeightEnvCfg(),handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version()))
with tempfile.TemporaryDirectory() as folder:
 directory=Path(folder)
 (directory/'params').mkdir()
 (directory/'model.pt').touch()
 for filename in ('run.json','params/agent.yaml'):
  shutil.copy2(checkpoint.parent/filename,directory/filename)
 with (checkpoint.parent/'params/env.yaml').open() as stream: environment=yaml.load(stream,Loader=SnapshotLoader)
 source=Path(environment['scene']['robot']['spawn']['usd_path']).parent
 shutil.copytree(source,directory/'model')
 (directory/'model/other.usd').write_text('not the audited robot')
 environment['scene']['robot']['spawn']['usd_path']=str(directory/'model/other.usd')
 (directory/'params/env.yaml').write_text(yaml.dump(environment))
 try: validate_native_checkpoint(directory/'model.pt',current)
 except ValueError as error: print('PASS 错误入口USD被拒绝',error)
 else: raise AssertionError('错误放行与四层审计模型不同的实际USD入口')
