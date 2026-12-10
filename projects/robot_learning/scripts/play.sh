#!/usr/bin/env bash
set -euo pipefail

# 直接使用本工程 .venv 里的 Python（环境的建立见教程第 4 章），不需要先激活环境，从任何目录启动都可以。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 官方 latest 自动查找本任务最新检查点；可追加 --checkpoint 绝对路径。
exec "${PROJECT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/play.py" \
    --rl_library rsl_rl \
    --task RobotLearning-Velocity-Rough-G1 \
    --checkpoint latest \
    --device cuda:0 \
    --num_envs 4 \
    --viz viser \
    "$@"
