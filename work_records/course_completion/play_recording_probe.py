"""仅用于验收：同一官方play流程，以Kit离屏配置验证MP4捕获和网络导出。"""

import json
import os
from pathlib import Path

import gymnasium as gym

from isaaclab.cli import load_external_tasks
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.utils import configclass
from isaaclab_rl.entrypoints import run_play_cli
from isaaclab_visualizers.kit import KitVisualizerCfg

from g1_policy_playback.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg

ROOT = Path(__file__).resolve().parents[2]
RECORDS = Path(__file__).resolve().parent


@configclass
class RecordingProbeCfg(G1VelocityEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs = [
            KitVisualizerCfg(
                headless=True, window_width=320, window_height=180,
                eye=(2.5, -2.5, 1.5), lookat=(0.0, 0.0, 0.0),
                origin_type="asset", origin_track_path="robot",
            )
        ]
        self.video_recorders = [
            VideoRecorderCfg(
                source="visualizer:kit", output_dir=str(RECORDS / "video_probe"),
                video_length=24, video_interval=0, output_filename_prefix="g1",
            )
        ]

    def play_mode(self):
        super().play_mode()
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1
        self.scene.terrain.max_init_terrain_level = 0


if __name__ == "__main__":
    load_external_tasks()
    # 只在本验收进程替换环境配置入口；不改安装包或持久注册。
    gym.spec("G1PolicyPlayback-Velocity-G1").kwargs["env_cfg_entry_point"] = RecordingProbeCfg
    checkpoint = json.loads((RECORDS / "checkpoints.json").read_text())["13"]["checkpoint"]
    os.chdir(ROOT / "topics/13_policy_playback/g1_policy_playback")
    raise SystemExit(run_play_cli([
        "--task", "G1PolicyPlayback-Velocity-G1", "--rl_library", "rsl_rl",
        "--checkpoint", checkpoint, "--num_envs", "1", "--device", "cuda:0",
        "--video", "--video_length", "24",
    ]))
