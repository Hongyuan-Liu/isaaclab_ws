# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""列出已注册的 Isaac Lab 任务；与 ``isaaclab list_envs`` 使用同一官方实现。

在工程目录下运行时默认列出当前工程任务；--all 列出全部任务，--keyword 按任务名筛选。
"""

import sys

# 官方函数负责解析选项、发现已注册任务并打印任务列表。
from isaaclab.cli.commands.list_envs import command_list_envs

# 仅在直接运行本脚本时执行查询。
if __name__ == "__main__":
    # 排除 sys.argv[0] 中的脚本路径，将其余命令行参数交给官方函数。
    command_list_envs(sys.argv[1:])
