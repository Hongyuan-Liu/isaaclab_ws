#!/usr/bin/env bash
# 在宿主机普通 SSH 终端执行；桌面始终归当前普通用户所有。
set -Eeuo pipefail
umask 077

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data_dir="$HOME/.local/share/isaaclab-novnc"
unit_dir="$HOME/.config/systemd/user"
units=(isaaclab-vnc.service isaaclab-novnc.service)

fail() { printf '%s\n' "$*" >&2; exit 1; }

stop_failed_services() {
    printf '%s\n' '启动或检查失败，停止并禁用本次服务。最近的日志：' >&2
    systemctl --user disable --now "${units[@]}" || true
    journalctl --user -u isaaclab-vnc.service -u isaaclab-novnc.service -n 60 --no-pager || true
}

if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        '用途：安装 XFCE + TigerVNC + noVNC，并启用当前用户的远程桌面服务。' \
        '调用：bash work_records/novnc_remote_desktop/install.sh' \
        '已安装软件后的修复：bash work_records/novnc_remote_desktop/install.sh --services-only' \
        '请在普通 SSH 终端以 liuhongyuan 运行，不要使用 sudo bash。' \
        '依次需要 sudo 验证、设置 VNC 密码；服务仅监听本机 5901/6080。'
    exit 0
fi
services_only=no
if [[ $# == 1 && $1 == --services-only ]]; then
    services_only=yes
else
    [[ $# == 0 ]] || fail '不支持该选项，请使用 --help。'
fi
[[ $EUID != 0 ]] || fail '请以普通用户执行本脚本，不要使用 sudo bash。'
if [[ $(awk '/^NoNewPrivs:/ {print $2}' /proc/self/status) == 1 ]]; then
    fail '当前进程禁止提权（NoNewPrivs=1）。请在服务器普通 SSH 终端执行本脚本，密码无法解除此限制。'
fi
# 本脚本只针对本次检查过的 Ubuntu 22.04，不修改其他发行版配置。
source /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 22.04 ]] || fail '本部署脚本要求 Ubuntu 22.04。'
for command_name in systemctl python3 timeout; do
    command -v "$command_name" >/dev/null || fail "缺少命令：$command_name"
done
systemctl --user show-environment >/dev/null 2>&1 || \
    fail '无法连接用户 systemd。请在宿主机普通 SSH 登录会话执行，不要在容器或工具沙箱运行。'
for unit in "${units[@]}"; do
    if [[ -e $unit_dir/$unit || -L $unit_dir/$unit ]]; then
        [[ ! -L $unit_dir/$unit ]] || fail "拒绝覆盖已有服务符号链接：$unit_dir/$unit"
        grep -Fxq '# Managed by isaaclab_ws noVNC deployment' "$unit_dir/$unit" || \
            fail "已有同名服务，未覆盖：$unit_dir/$unit"
    fi
done
vnc_active=no
novnc_active=no
if systemctl --user is-active --quiet isaaclab-vnc.service; then vnc_active=yes; fi
if systemctl --user is-active --quiet isaaclab-novnc.service; then novnc_active=yes; fi
if [[ $vnc_active == no && ( -e /tmp/.X1-lock || -e /tmp/.X11-unix/X1 ) ]]; then
    fail 'X11 显示 :1 已存在。请先确认所属会话；本脚本不会删除锁或接管其他桌面。'
fi
# 在安装软件包前检查端口，避免占用其他程序正在使用的服务。
/usr/bin/python3 - "$vnc_active" "$novnc_active" <<'PY'
import socket
import sys

for port, active in zip((5901, 6080), sys.argv[1:]):
    if active == "yes":
        continue
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as error:
        sys.exit(f"端口 {port} 不可用：{error}；未开始安装。")
PY

if [[ $services_only == no ]]; then
    printf '%s\n' '现在需要 sudo 验证；如有密码提示，请在此终端输入你的 sudo 密码。'
    sudo -v
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        xfce4 xfce4-terminal tigervnc-standalone-server tigervnc-tools \
        novnc websockify dbus-x11 x11-utils xfonts-base fonts-noto-cjk \
        python3 iproute2
else
    printf '%s\n' '仅更新用户服务：保留已安装的软件、已有密码和 linger 设置，无需 sudo。'
    for command_name in tigervncserver Xtigervnc websockify xfce4-session dbus-run-session xprop ss; do
        [[ -x /usr/bin/$command_name ]] || fail "缺少 /usr/bin/$command_name，请先执行完整安装。"
    done
    [[ -r /usr/share/novnc/vnc.html ]] || fail '缺少 noVNC 网页，请先执行完整安装。'
    [[ -s $data_dir/passwd ]] || fail '缺少已有 VNC 密码，请先执行完整安装。'
fi

install -d -m 700 "$data_dir" "$unit_dir"
if [[ ! -s $data_dir/passwd ]]; then
    printf '%s\n' \
        '现在设置独立的 VNC 密码，用于浏览器登录，不是 sudo 密码。' \
        '请设置恰好 8 位 ASCII 密码并再次确认；view-only password 选择 n。' \
        '传统 VNC 认证只使用前 8 位；连接由 SSH 隧道加密。'
    /usr/bin/tigervncpasswd "$data_dir/passwd"
fi
chmod 600 "$data_dir/passwd"
install -m 700 "$script_dir/xstartup" "$data_dir/xstartup"
install -m 600 "$script_dir/verify.py" "$data_dir/verify.py"
for unit in "${units[@]}"; do
    install -m 600 "$script_dir/$unit" "$unit_dir/$unit"
done

if [[ $services_only == no ]]; then
    printf '%s\n' '启用当前用户登出后继续运行、开机启动；sudo 如再次提示密码，请在此终端输入。'
    sudo loginctl enable-linger "$(id -un)"
fi
systemctl --user daemon-reload
# 已停止的单元可能被 systemd 卸载；只清除实际处于 failed 的单元。
for unit in "${units[@]}"; do
    if systemctl --user is-failed --quiet "$unit"; then
        systemctl --user reset-failed "$unit"
    fi
done
if ! systemctl --user enable --now "${units[@]}"; then
    stop_failed_services
    exit 1
fi

printf '%s\n' '等待桌面就绪并检查本机链路（最多约一分钟）……'
verified=no
deadline=$((SECONDS + 60))
while (( SECONDS < deadline )); do
    if timeout 10 /usr/bin/python3 "$data_dir/verify.py" >"$data_dir/last-check.log" 2>&1; then
        verified=yes
        break
    fi
    sleep 2
done
cat "$data_dir/last-check.log"
if [[ $verified != yes ]]; then
    stop_failed_services
    exit 1
fi
printf '\n%s\n' \
    '请在你的电脑另开终端，用平时的 SSH 地址/别名建立隧道：' \
    'ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:6080:127.0.0.1:6080 liuhongyuan@服务器地址' \
    '保留隧道终端，在本机浏览器打开：http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=remote&view_only=0' \
    '输入刚设置的 VNC 密码。页面会要求密码，SSH 断线后重连隧道即可。'
