#!/usr/bin/env bash
set -euo pipefail

# 用 uv 在工作区根目录的 .venv 中运行；--project 指向工作区根，所以从任何目录启动都可以。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 默认使用正式训练配置；末尾参数直接交给官方 CLI，可覆盖下面的选项。
exec uv run --project "${REPO_ROOT}" python "${SCRIPT_DIR}/train.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --viz none \
    "$@"
