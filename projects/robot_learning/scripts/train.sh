#!/usr/bin/env bash
set -euo pipefail

# 直接使用本工程 .venv 里的 Python（环境的建立见教程第 4 章），不需要先激活环境，从任何目录启动都可以。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
# 选卡改这里的默认值（nvidia-smi 里的编号）；进程只看到这一块卡，所以下面的 --device 固定为 cuda:0。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 默认使用正式训练配置；末尾参数直接交给官方 CLI，可覆盖下面的选项。
exec "${PROJECT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task RobotLearning-Velocity-Rough-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 15000 \
    --viz none \
    "$@"
