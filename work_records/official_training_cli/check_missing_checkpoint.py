"""读取配置前应拒绝缺失的原生检查点，而不是到GPU加载阶段才发现。"""
import json
from pathlib import Path
from isaaclab_rl.rsl_rl import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
from g1_height_tracking.experiment import build_contract,validate_native_checkpoint
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg
from g1_height_tracking.tasks.height.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

checkpoint=Path(json.loads(Path('work_records/official_training_cli/smokes.json').read_text())[-1]['checkpoint']).with_name('missing.pt')
contract=build_contract(G1HeightEnvCfg(),handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version()))
try:validate_native_checkpoint(checkpoint,contract)
except ValueError:print('PASS 缺失检查点在GPU启动前被拒绝')
else:raise AssertionError('配置通过但模型文件根本不存在')
