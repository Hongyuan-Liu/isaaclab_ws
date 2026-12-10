"""官方策略演示入口：加载检查点，用策略根据当前观测生成动作；通过--task选择任务。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_play_cli

if __name__ == "__main__":
    # 让官方日志归属工程；--checkpoint使用绝对路径。
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_play_cli())
