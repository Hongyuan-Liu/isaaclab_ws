#!/usr/bin/env bash
# 在普通 SSH 会话中采集输入状态；不修改密码、设备设置或运行中的服务。
set -uo pipefail
umask 077
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec > >(tee "$script_dir/input_diagnostic.log") 2>&1
printf '%s\n' 'noVNC 输入诊断（只读）'
date -u

printf '\n%s\n' '服务端输入开关：'
for parameter in AcceptPointerEvents AcceptKeyEvents; do
    printf '%s=' "$parameter"
    timeout 5 tigervncconfig -display :1 -get "$parameter" || true
done
printf '\n%s\n' '桌面窗口管理器：'
timeout 5 xprop -display :1 -root _NET_SUPPORTING_WM_CHECK || true

# xinput 未安装时，临时使用已缓存的 Ubuntu 包，不安装系统软件。
input_tool=$(command -v xinput || true)
temporary_dir=
trap 'if [[ -n $temporary_dir ]]; then rm -rf -- "$temporary_dir"; fi' EXIT
if [[ -z $input_tool ]]; then
    shopt -s nullglob
    packages=(/var/cache/apt/archives/xinput_*_amd64.deb)
    if (( ${#packages[@]} )); then
        temporary_dir=$(mktemp -d /tmp/isaaclab-novnc-input.XXXXXX)
        if dpkg-deb -x "${packages[0]}" "$temporary_dir"; then
            input_tool="$temporary_dir/usr/bin/xinput"
        fi
    fi
fi
if [[ -n $input_tool ]]; then
    printf '\n%s\n' '输入设备与启用状态：'
    DISPLAY=:1 timeout 5 "$input_tool" list --long || true
fi

printf '\n%s\n' '接下来 12 秒，请切换到浏览器桌面，移动鼠标并点击左右键。'
/usr/bin/python3 - <<'PY'
import ctypes
import time

x11 = ctypes.CDLL('libX11.so.6')
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
x11.XDefaultRootWindow.restype = ctypes.c_ulong
x11.XQueryPointer.argtypes = [
    ctypes.c_void_p, ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint),
]
x11.XQueryPointer.restype = ctypes.c_int
x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
display = x11.XOpenDisplay(b':1')
if not display:
    raise SystemExit('无法打开 :1；请在服务器普通 SSH 终端以桌面所属用户执行。')
root = x11.XDefaultRootWindow(display)
root_return, child = ctypes.c_ulong(), ctypes.c_ulong()
root_x, root_y, win_x, win_y = [ctypes.c_int() for _ in range(4)]
mask = ctypes.c_uint()
last = None
changes = 0
deadline = time.monotonic() + 12
try:
    while time.monotonic() < deadline:
        if not x11.XQueryPointer(display, root, ctypes.byref(root_return), ctypes.byref(child),
                                 ctypes.byref(root_x), ctypes.byref(root_y), ctypes.byref(win_x),
                                 ctypes.byref(win_y), ctypes.byref(mask)):
            raise SystemExit('无法查询当前屏幕上的鼠标位置。')
        state = (root_x.value, root_y.value, mask.value)
        if state != last:
            print(f'pointer x={state[0]} y={state[1]} buttons/modifiers=0x{state[2]:x}', flush=True)
            changes += last is not None
            last = state
        time.sleep(0.1)
finally:
    x11.XCloseDisplay(display)
print(f'观察到鼠标位置或按键状态变化：{changes} 次')
PY
probe_status=$?
printf '\n%s\n' '最近的服务日志：'
journalctl --user -u isaaclab-vnc.service -u isaaclab-novnc.service -n 35 --no-pager || true
printf '\n%s\n' '诊断结果已保存到工作区 input_diagnostic.log，无需复制日志内容。'
exit "$probe_status"
