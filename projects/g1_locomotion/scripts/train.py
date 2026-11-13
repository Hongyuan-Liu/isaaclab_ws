"""官方训练入口：按任务配置创建环境与算法，采样并更新策略；通过--task选择任务。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import run_train_cli

if __name__ == "__main__":
    # 让官方日志归属工程；--checkpoint使用绝对路径。
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit(run_train_cli())
