"""串行执行本次课程有限检查；保存命令、退出码和原始日志，便于中断后接续。"""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = Path(__file__).resolve().parent
CONDA = "/home/liuhongyuan/miniconda3/bin/conda"
CASES = {
    "05_fixed": ["python", "topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py", "--num_envs", "2", "--steps", "20", "--fixed-base"],
    "05_floating": ["python", "topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py", "--num_envs", "2", "--steps", "40", "--no-fixed-base"],
    "06_scene": ["python", "topics/06_scene_sensors/g1_scene_basics/scripts/inspect_scene.py", "--num_envs", "2", "--steps", "40"],
    "07_actions": ["python", "topics/07_commands_actions/g1_command_control/scripts/inspect_task.py", "--num_envs", "2", "--steps", "8"],
    "08_observations": ["python", "topics/08_observations/g1_observation_lab/scripts/inspect_task.py", "--num_envs", "2", "--steps", "8"],
    "09_rewards": ["python", "topics/09_rewards_terminations/g1_reward_design/scripts/inspect_task.py", "--num_envs", "2", "--steps", "8"],
    "10_events": ["python", "topics/10_events_randomization/g1_randomization/scripts/inspect_task.py", "--num_envs", "2", "--steps", "260", "--reset_at", "5"],
    "11_curriculum": ["python", "topics/11_curriculum/g1_curriculum/scripts/inspect_task.py", "--num_envs", "2", "--steps", "8"],
    "14_velocity": ["isaaclab", "zero_agent", "--task", "G1TaskExtension-Velocity-G1", "--num_envs", "2", "--max_steps", "8"],
    "a02_manager": ["isaaclab", "zero_agent", "--task", "Isaac-Cartpole", "--num_envs", "2", "--max_steps", "20", "physics=isaacsim_physx"],
    "a02_direct": ["isaaclab", "zero_agent", "--task", "Isaac-Cartpole-Direct", "--num_envs", "2", "--max_steps", "20", "physics=isaacsim_physx"],
    "12_train": ["python", "topics/12_training/g1_ppo_training/scripts/train.py", "--task", "G1PpoTraining-Velocity-G1", "--rl_library", "rsl_rl", "--num_envs", "8", "--max_iterations", "2", "--run_name", "course_check"],
    "13_train": ["python", "topics/13_policy_playback/g1_policy_playback/scripts/train.py", "--task", "G1PolicyPlayback-Velocity-G1", "--rl_library", "rsl_rl", "--num_envs", "8", "--max_iterations", "2", "--run_name", "course_check"],
    "14_standing_train": ["python", "topics/14_task_extension/g1_task_extension/scripts/train.py", "--task", "G1TaskExtension-Standing-G1", "--rl_library", "rsl_rl", "--num_envs", "8", "--max_iterations", "2", "--run_name", "course_check"],
    "04_train": ["python", "topics/04_project_basics/cartpole_project/scripts/train.py", "--task", "CartpoleProject-Balance-Cartpole", "--rl_library", "rsl_rl", "--num_envs", "8", "--max_iterations", "2", "--run_name", "course_check", "physics=isaacsim_physx"],
}
CHECKPOINTS = RECORDS / "checkpoints.json"
if CHECKPOINTS.exists():
    saved = json.loads(CHECKPOINTS.read_text())
    CASES["12_resume"] = ["python", "topics/12_training/g1_ppo_training/scripts/train.py", "--task", "G1PpoTraining-Velocity-G1", "--rl_library", "rsl_rl", "--num_envs", "8", "--max_iterations", "2", "--checkpoint", saved["12"]["checkpoint"], "--run_name", "course_resume"]
    for policy in ("pd", "untrained", "trained"):
        command = ["python", "topics/13_policy_playback/g1_policy_playback/scripts/evaluate.py", "--mode", policy, "--num_envs", "2", "--episodes", "2", "--episode_length_s", "2", "--command", "0.3", "0", "0", "--output", str(RECORDS / f"evaluation_{policy}.json")]
        if policy == "trained":
            command.extend(["--checkpoint", saved["13"]["checkpoint"]])
        CASES[f"13_eval_{policy}"] = command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", choices=list(CASES), default=list(CASES))
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    output = RECORDS / "smokes.json"
    results = json.loads(output.read_text()) if output.exists() else {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="7", OMNI_KIT_ACCEPT_EULA="yes", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    for name in args.cases:
        command = [CONDA, "run", "--no-capture-output", "-n", "isaaclab-3.0", *CASES[name], "--device", "cuda:0", "--viz", "none"]
        print(f"START {name}", flush=True)
        started = time.monotonic()
        with (RECORDS / f"{name}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124
        results[name] = {"command": command, "returncode": code, "seconds": round(time.monotonic() - started, 2), "physical_gpu": 7}
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(f"END {name}: exit={code}, seconds={results[name]['seconds']}", flush=True)
        if code != 0:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
