#!/usr/bin/env bash
set -euo pipefail

# 运行本脚本前先激活 isaaclab-3.0 环境；本脚本只定位入口，不负责激活环境。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export OMNI_KIT_ACCEPT_EULA=yes  # 接受 NVIDIA 软件许可，允许无交互启动。

# 官方 latest 自动查找本任务最新检查点；可追加 --checkpoint 绝对路径。
exec python "${SCRIPT_DIR}/play.py" \
    --rl_library rsl_rl \
    --task G1Locomotion-Velocity-Flat-G1 \
    --checkpoint latest \
    --device cuda:0 \
    --num_envs 4 \
    --viz viser \
    "$@"
