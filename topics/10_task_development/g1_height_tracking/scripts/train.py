"""使用Isaac Lab官方统一入口训练本工程注册的任务。"""

import os
from pathlib import Path
import sys

from isaaclab_rl.entrypoints import run_train_cli


if __name__ == '__main__':
    arguments = sys.argv[1:]
    # 先按用户启动目录解释全部本地检查点（包括不存在的路径），再切换日志工作目录；官方latest等选择器原样传递。
    for index, argument in enumerate(arguments):
        if argument == '--checkpoint' and index + 1 < len(arguments):
            checkpoint = arguments[index + 1]
            if (
                checkpoint not in ('', 'latest', 'best', 'pretrained')
                and '://' not in checkpoint
                and not checkpoint.startswith('wandb:')
            ):
                arguments[index + 1] = str(Path(checkpoint).expanduser().resolve())
        elif argument.startswith('--checkpoint='):
            checkpoint = argument.split('=', 1)[1]
            if (
                checkpoint not in ('', 'latest', 'best', 'pretrained')
                and '://' not in checkpoint
                and not checkpoint.startswith('wandb:')
            ):
                arguments[index] = '--checkpoint=' + str(Path(checkpoint).expanduser().resolve())
    # 官方后端相对当前目录写logs；定位工程根目录，使训练产物归属本专题。
    os.chdir(Path(__file__).resolve().parents[1])
    # sys.argv[1:]是用户参数；任务查找、仿真、环境、PPO和清理由官方入口负责。
    raise SystemExit(run_train_cli(arguments))
