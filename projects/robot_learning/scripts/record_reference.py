"""在 Isaac 中录制 sim2sim 对照数据：试验场地形 course.npz 和逐步状态/观测 reference.npz。

每种子地形一个环境，固定前进命令 0.5 m/s，按检查点策略运行；关闭观测噪声和推扰，
四元数写盘前由 Isaac 的 xyzw 转为 MuJoCo 的 wxyz。输出写在 <run>/exported/。

用法：python projects/robot_learning/scripts/record_reference.py --checkpoint <run>/model_N.pt --viz none
"""

import argparse
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import trimesh

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

import robot_learning.tasks  # noqa: F401 -- 注册任务
from robot_learning.course import course_terrain_cfg, rasterize
from robot_learning.tasks.velocity.config.g1_rough import TASK_ID
from robot_learning.tasks.velocity.config.g1_rough.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg
from robot_learning.tasks.velocity.config.g1_rough.env_cfg import G1RoughEnvCfg

COMMAND = (0.5, 0.0, 0.0)


def course_env_cfg(difficulty: float, device: str) -> G1RoughEnvCfg:
    cfg = G1RoughEnvCfg()
    cfg.sim.device = device
    cfg.scene.terrain.terrain_generator = course_terrain_cfg(cfg.scene.terrain.terrain_generator, difficulty)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.num_envs = cfg.scene.terrain.terrain_generator.num_cols  # 每块地形一个环境
    cfg.observations.policy.enable_corruption = False
    cfg.events.push = None
    cfg.curriculum.terrain = None
    cfg.curriculum.velocity = None
    command = cfg.commands.base_velocity
    command.rel_standing_envs = 0.0
    command.ranges.lin_vel_x, command.ranges.lin_vel_y, command.ranges.ang_vel_z = ((c, c) for c in COMMAND)
    return cfg


def scanned_terrain_mesh(scanner) -> trimesh.Trimesh:
    """高度扫描器求交用的地形网格（世界坐标），即 Isaac 侧扫描实际看到的几何。

    不能用同一配置重新生成：random_rough 等高度场地形取自全局 numpy 随机数，生成器的 seed 管不到。
    """
    wp_mesh = type(scanner).meshes[(scanner.cfg.mesh_prim_paths[0], scanner.device)]
    return trimesh.Trimesh(wp_mesh.points.numpy(), wp_mesh.indices.numpy().reshape(-1, 3), process=False)


def xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return q[..., [3, 0, 1, 2]]


def newest_frame(obs: torch.Tensor, dims: list[int], history: int) -> torch.Tensor:
    """history_order="term" 时每项占 dim×history 列、旧到新，取各项最后 dim 列拼成单帧。"""
    parts, start = [], 0
    for dim in dims:
        block = obs[:, start : start + dim * history]
        parts.append(block[:, -dim:])
        start += dim * history
    return torch.cat(parts, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--difficulty", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=200)
    add_launcher_args(parser)
    args = parser.parse_args()
    out_dir = args.checkpoint.resolve().parent / "exported"
    out_dir.mkdir(exist_ok=True)

    env_cfg = course_env_cfg(args.difficulty, args.device or "cuda:0")
    with launch_simulation(env_cfg, args):
        env = gym.make(TASK_ID, cfg=env_cfg)
        vec_env = RslRlVecEnvWrapper(env)
        agent_cfg = handle_deprecated_rsl_rl_cfg(G1RoughPPORunnerCfg(), check_rsl_rl_version())
        runner = create_rsl_rl_runner(vec_env, agent_cfg)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        base = env.unwrapped
        robot = base.scene["robot"]
        torso = robot.find_bodies("torso_link")[0][0]
        manager = base.observation_manager
        dims = [
            int(np.prod(s)) // env_cfg.observations.policy.history_length for s in manager.group_obs_term_dim["policy"]
        ]

        generator_cfg = env_cfg.scene.terrain.terrain_generator
        course = rasterize(scanned_terrain_mesh(base.scene["height_scanner"]), device=base.device)
        np.savez_compressed(
            out_dir / "course.npz",
            **course,
            tile_origins=base.scene.terrain.env_origins.cpu().numpy(),
            tile_names=np.array(list(generator_cfg.sub_terrains)),
            difficulty=args.difficulty,
        )

        keys = (
            "root_pos_w",
            "root_quat_wxyz",
            "root_lin_vel_w",
            "root_ang_vel_b",
            "joint_pos",
            "joint_vel",
            "last_action",
            "command",
            "torso_pos_w",
            "torso_quat_wxyz",
            "policy_frame",
            "policy_obs",
            "just_reset",  # 上一步结束了回合：这一帧 Isaac 的扫描仍是重置前的读数，对照时跳过
        )
        record = {k: [] for k in keys}
        obs = vec_env.get_observations()
        just_reset = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
        with torch.inference_mode():
            for _ in range(args.steps):
                data = robot.data
                policy_obs = obs["policy"]
                values = (
                    data.root_pos_w.torch,
                    xyzw_to_wxyz(data.root_quat_w.torch),
                    data.root_lin_vel_w.torch,
                    data.root_ang_vel_b.torch,
                    data.joint_pos.torch,
                    data.joint_vel.torch,
                    base.action_manager.action,
                    base.command_manager.get_command("base_velocity"),
                    data.body_pos_w.torch[:, torso],
                    xyzw_to_wxyz(data.body_quat_w.torch[:, torso]),
                    newest_frame(policy_obs, dims, env_cfg.observations.policy.history_length),
                    policy_obs,
                    just_reset,
                )
                for k, v in zip(keys, values, strict=True):
                    record[k].append(v.cpu().numpy().copy())
                obs, _, dones, _ = vec_env.step(policy(obs))
                just_reset = dones.bool()
        stacked = {k: np.stack(v) for k, v in record.items()}
        stacked["height_scan"] = stacked["policy_frame"][..., -dims[-1] :]
        np.savez_compressed(out_dir / "reference.npz", **stacked, term_dims=np.array(dims))
        print(
            f"wrote {out_dir / 'course.npz'} and {out_dir / 'reference.npz'}: policy_obs {stacked['policy_obs'].shape}"
        )
        env.close()


if __name__ == "__main__":
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    main()
