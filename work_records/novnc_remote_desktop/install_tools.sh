#!/usr/bin/env bash
# 只复制日常管理入口，不重启服务，不迁移或复制密码。
set -Eeuo pipefail

if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        '用法：bash install_tools.sh [目标目录]' \
        '默认目标：/home/liuhongyuan/tools/noVNC' \
        '只复制 novnc.sh 和 README.md，无需 sudo，不操作正在运行的桌面。'
    exit 0
fi
if (( $# > 1 )); then
    printf '%s\n' '参数过多，请使用 --help。' >&2
    exit 2
fi
if [[ $EUID == 0 ]]; then
    printf '%s\n' '请以 liuhongyuan 普通用户执行，不要使用 sudo。' >&2
    exit 1
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target_dir=${1:-/home/liuhongyuan/tools/noVNC}
install -d -m 755 -- "$target_dir"
install -m 755 -- "$script_dir/tools/novnc.sh" "$target_dir/novnc.sh"
install -m 644 -- "$script_dir/tools/README.md" "$target_dir/README.md"
printf '管理脚本已放置到：%s\n' "$target_dir"
printf '开启：%q start\n关闭：%q stop\n' "$target_dir/novnc.sh" "$target_dir/novnc.sh"
