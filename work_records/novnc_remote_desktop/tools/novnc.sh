#!/usr/bin/env bash
# noVNC user service manager: reuse the existing desktop, credentials and ports.
set -Eeuo pipefail

VNC_UNIT=isaaclab-vnc.service
NOVNC_UNIT=isaaclab-novnc.service

show_help() {
    cat <<'HELP'
用法：novnc.sh <命令>
  start        开启桌面和网页，等待本机检查通过后显示连接方式
  stop         关闭网页和桌面（桌面内的应用也会结束）
  restart      关闭后重新开启，请先保存桌面内的文件
  status       查看两个服务的状态；全部 active 才返回成功
  logs         查看最近 100 条服务日志
  check        检查本机网页、VNC、WebSocket 和桌面
  connection   显示本机电脑的 SSH 隧道命令和浏览器地址
  help         显示帮助
日常操作以桌面所属普通用户运行，不要使用 sudo。
HELP
}

require_user_session() {
    if [[ $EUID == 0 ]]; then
        printf '%s\n' '请以桌面所属普通用户运行，不要使用 sudo。' >&2
        return 1
    fi
    if ! systemctl --user show-environment >/dev/null 2>&1; then
        printf '%s\n' '无法连接用户 systemd，请在服务器普通 SSH 终端执行。' >&2
        return 1
    fi
}

show_connection() {
    cat <<'CONNECTION'
在自己的电脑执行，并保持 SSH 连接：
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:6080:127.0.0.1:6080 -p 24022 liuhongyuan@120.224.26.55

浏览器地址：
http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=remote&view_only=0
请使用 VNC 控制密码；只读密码可以观看，但不能操作。
CONNECTION
}

show_logs() {
    journalctl --user -u "$VNC_UNIT" -u "$NOVNC_UNIT" -n 100 --no-pager
}

check_desktop() {
    local verifier="$HOME/.local/share/isaaclab-novnc/verify.py"
    if [[ ! -r $verifier ]]; then
        printf '缺少已安装的检查器：%s\n' "$verifier" >&2
        return 1
    fi
    timeout 12 /usr/bin/python3 "$verifier"
}

start_desktop() {
    local unit report deadline
    printf '%s\n' '正在开启 noVNC，等待桌面就绪……'
    for unit in "$VNC_UNIT" "$NOVNC_UNIT"; do
        # inactive 单元可能已卸载，只重置实际处于 failed 的服务。
        if systemctl --user is-failed --quiet "$unit"; then
            systemctl --user reset-failed "$unit" || return 1
        fi
    done
    # start 对已经运行的服务不重复启动，不结束现有桌面应用。
    if ! systemctl --user start "$VNC_UNIT" "$NOVNC_UNIT"; then
        show_logs || true
        return 1
    fi
    deadline=$((SECONDS + 60))
    while true; do
        if report=$(check_desktop 2>&1); then
            printf '%s\n' "$report"
            show_connection
            return 0
        fi
        if (( SECONDS >= deadline )); then
            printf '桌面检查未通过：\n%s\n' "$report" >&2
            show_logs || true
            return 1
        fi
        sleep 2
    done
}

stop_desktop() {
    if ! systemctl --user stop "$NOVNC_UNIT" "$VNC_UNIT"; then
        show_logs || true
        return 1
    fi
    printf '%s\n' 'noVNC 网页和远程桌面已关闭。'
}

show_status() {
    local unit state result=0
    for unit in "$VNC_UNIT" "$NOVNC_UNIT"; do
        state=$(systemctl --user is-active "$unit" || true)
        printf '%-24s %s\n' "$unit" "${state:-unknown}"
        if [[ $state != active ]]; then result=1; fi
    done
    return "$result"
}

main() {
    if (( $# > 1 )); then show_help >&2; return 2; fi
    local action=${1:-help}
    case "$action" in
        help|-h|--help) show_help; return 0 ;;
        connection) show_connection; return 0 ;;
        start|stop|restart|status|logs|check) ;;
        *) printf '未知命令：%s\n' "$action" >&2; show_help >&2; return 2 ;;
    esac
    require_user_session || return 1
    case "$action" in
        start) start_desktop ;;
        stop) stop_desktop ;;
        restart) stop_desktop && start_desktop ;;
        status) show_status ;;
        logs) show_logs ;;
        check) check_desktop ;;
    esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    main "$@"
fi
