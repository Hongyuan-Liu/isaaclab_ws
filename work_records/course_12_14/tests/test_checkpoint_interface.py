"""CPU回归：配置在环境构造后展开路径，不应错误拒绝同一机器人。"""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / 'topics/13_policy_playback/g1_policy_playback/scripts'
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent / 'src')]
spec = importlib.util.spec_from_file_location('evaluate', SCRIPTS / 'evaluate.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from isaaclab.utils import to_dict
from g1_policy_playback.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg
from g1_policy_playback.tasks.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1PPORunnerCfg
from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg


class CheckpointInterfaceTests(unittest.TestCase):
    def test_expanded_spawn_paths_are_not_policy_interface_changes(self):
        cfg, agent = G1VelocityEnvCfg(), G1PPORunnerCfg()
        agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
        current = module.interface(to_dict(cfg), to_dict(agent))
        saved_cfg = to_dict(cfg)
        saved_cfg['scene']['robot']['prim_path'] = '/World/envs/env_[^/]+/Robot'
        saved_cfg['scene']['robot']['spawn']['spawn_path'] = '/World/envs/env_0/Robot'
        constructed = module.interface(saved_cfg, to_dict(agent))
        module.assert_same_interface(current, constructed)
