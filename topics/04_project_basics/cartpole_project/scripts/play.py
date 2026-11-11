"""官方play入口；日志归属当前工程。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_play_cli

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_play_cli())
