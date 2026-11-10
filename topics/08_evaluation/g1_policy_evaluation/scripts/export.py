"""导出含观测归一化的确定性actor，并对照原策略检查JIT/ONNX推理结果。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import onnxruntime as ort
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationContext
from isaaclab.utils import instantiate
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

from g1_policy_evaluation.checkpoint import PROJECT_DIR, build_contract, validate_checkpoint
from g1_policy_evaluation.tasks.standing.config.g1.env_cfg import G1StandingEnvCfg, LEG_JOINT_NAMES
from g1_policy_evaluation.tasks.standing.config.g1.agents.rsl_rl_ppo_cfg import PPORunnerCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    cfg = G1StandingEnvCfg()
    cfg.scene.num_envs = 4
    cfg.sim.device = 'cuda:0'
    agent = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
    agent.device = cfg.sim.device
    training_seed = validate_checkpoint(args.checkpoint, cfg, agent)
    contract = build_contract(cfg, agent)
    env = None
    with launch_simulation(cfg, {'device': cfg.sim.device, 'visualizer': []}):
        try:
            env = instantiate(cfg)
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            torch.manual_seed(training_seed)
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint), load_cfg={'actor': True}, strict=True, map_location=agent.device)
            policy = runner.get_inference_policy()
            samples = []
            with torch.inference_mode():
                for _ in range(20):
                    obs = wrapped.get_observations()
                    samples.append(obs['policy'].clone())
                    wrapped.step(policy(obs))
            data = torch.cat(samples).cpu()
            # 再加入随机输入检查导出算子；随机输入不代表有效机器人状态。
            data = torch.cat([data, torch.randn_like(data)])
            policy = runner.get_inference_policy(device='cpu')
            output = PROJECT_DIR / 'exports' / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
            runner.export_policy_to_jit(str(output))
            runner.export_policy_to_onnx(str(output))
            jit = torch.jit.load(str(output / 'policy.pt')).eval()
            session = ort.InferenceSession(str(output / 'policy.onnx'), providers=['CPUExecutionProvider'])
            with torch.inference_mode():
                reference = policy(TensorDict({'policy': data}, batch_size=[len(data)]))
                scripted = jit(data)
            # 官方ONNX接口固定batch=1，因此逐行验证，不宣称支持任意batch。
            exported = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None].numpy()})[0]
                                       for row in data], axis=0)
            jit_error = (reference - scripted).abs().max().item()
            onnx_error = float(np.max(np.abs(reference.numpy() - exported)))
            assert torch.allclose(reference, scripted, atol=1e-5, rtol=1e-5)
            assert np.allclose(reference.numpy(), exported, atol=1e-5, rtol=1e-5)
            manifest = {'checkpoint': str(args.checkpoint.resolve()), 'input': {'shape': [1, 80], 'dtype': 'float32'},
                        'output': {'shape': [1, 12], 'meaning': 'deterministic raw action before wrapper clipping'},
                        'normalization_included': True, 'wrapper_clip': agent.clip_actions,
                        'action_scale_rad': 0.25, 'action_joint_names': LEG_JOINT_NAMES,
                        'all_joint_names': env.scene['robot'].joint_names,
                        'contract': contract, 'samples_checked': len(data),
                        'jit_max_abs_error': jit_error, 'onnx_max_abs_error': onnx_error}
            (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            print('[EXPORT] ' + json.dumps({'directory': str(output), 'samples': len(data),
                                           'jit_max_abs_error': jit_error, 'onnx_max_abs_error': onnx_error}), flush=True)
        finally:
            if env is not None:
                env.close()
            else:
                SimulationContext.clear_instance()


if __name__ == '__main__':
    main()
