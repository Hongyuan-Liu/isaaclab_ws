"""新官方检查点与原有评估入口兼容，同时拒绝修改后的任务。"""
from pathlib import Path
from isaaclab_rl.rsl_rl import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
from g1_height_tracking.experiment import build_contract,validate_resume,saved_initial_seed
from g1_height_tracking.tasks.height.config.g1.env_cfg import G1HeightEnvCfg
from g1_height_tracking.tasks.height.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg

folder=next(Path('topics/10_task_development/g1_height_tracking/logs/rsl_rl/g1_height').glob('*native_probe'))
checkpoint=folder/'model_0.pt'
cfg=G1HeightEnvCfg();agent=handle_deprecated_rsl_rl_cfg(PPORunnerCfg(),check_rsl_rl_version())
validate_resume(checkpoint,build_contract(cfg,agent))
assert saved_initial_seed(checkpoint)==42
cfg.rewards.height_tracking.weight=4.
try: validate_resume(checkpoint,build_contract(cfg,agent))
except ValueError: pass
else: raise AssertionError('错误接受改变奖励的任务')
print('PASS 官方检查点兼容，改变奖励被拒绝')
