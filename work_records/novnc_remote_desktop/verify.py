"""检查 noVNC 本机链路，不读取密码，也不代替浏览器登录验收。"""

import base64
import hashlib
import os
import re
import socket
import struct
import subprocess
import sys
import urllib.request


RFB_VERSION = b"RFB 003.008\n"


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise RuntimeError("连接提前关闭，未收到完整协议数据")
        data.extend(chunk)
    return bytes(data)


def check_listeners(output):
    found = set()
    for line in output.splitlines():
        columns = line.split()
        if len(columns) < 5:
            continue
        address, _, port = columns[3].rpartition(":")
        if port == "6001":
            raise RuntimeError("显示 :1 的 X11 TCP 端口 6001 正在监听，请检查 X server 配置")
        if port not in {"5901", "6080"}:
            continue
        if address not in {"127.0.0.1", "[::1]", "::1"}:
            raise RuntimeError(f"端口 {port} 存在非本机监听：{address}")
        found.add(port)
    if found != {"5901", "6080"}:
        raise RuntimeError(f"尚未监听全部端口：{sorted(found)}")


def check_security_types(stream):
    count = read_exact(stream, 1)[0]
    if count == 0 or read_exact(stream, count) != b"\x02":
        raise RuntimeError("VNC 必须只提供 VncAuth 密码认证，不能允许匿名连接")


def check_vnc():
    with socket.create_connection(("127.0.0.1", 5901), timeout=5) as connection:
        with connection.makefile("rwb", buffering=0) as stream:
            if read_exact(stream, 12) != RFB_VERSION:
                raise RuntimeError("5901 未返回预期的 VNC RFB 3.8 协议")
            stream.write(RFB_VERSION)
            check_security_types(stream)


def check_websocket():
    # 使用标准 WebSocket 升级握手，再读取代理转发的 VNC 协议头。
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        "GET /websockify HTTP/1.1\r\n"
        "Host: 127.0.0.1:6080\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: binary\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", 6080), timeout=5) as connection:
        connection.sendall(request.encode("ascii"))
        with connection.makefile("rb", buffering=0) as stream:
            header = bytearray()
            while not header.endswith(b"\r\n\r\n"):
                header.extend(read_exact(stream, 1))
                if len(header) > 16384:
                    raise RuntimeError("WebSocket 握手响应过长")
            lines = header.decode("ascii").split("\r\n")
            if len(lines[0].split()) < 2 or lines[0].split()[1] != "101":
                raise RuntimeError(f"WebSocket 升级失败：{lines[0]}")
            fields = dict(line.split(":", 1) for line in lines[1:] if ":" in line)
            fields = {key.lower(): value.strip() for key, value in fields.items()}
            expected = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            if fields.get("sec-websocket-accept") != expected:
                raise RuntimeError("WebSocket 握手校验失败")
            banner = bytearray()
            while len(banner) < len(RFB_VERSION):
                first, second = read_exact(stream, 2)
                if first & 0x0F not in {0, 2} or second & 0x80:
                    raise RuntimeError("WebSocket 未返回预期的二进制 VNC 数据")
                size = second & 0x7F
                if size == 126:
                    size = struct.unpack("!H", read_exact(stream, 2))[0]
                elif size == 127:
                    size = struct.unpack("!Q", read_exact(stream, 8))[0]
                if not 0 < size <= len(RFB_VERSION) - len(banner):
                    raise RuntimeError("WebSocket 返回的 VNC 协议头长度异常")
                banner.extend(read_exact(stream, size))
            if banner != RFB_VERSION:
                raise RuntimeError("WebSocket 未转发到预期的 VNC 服务")


def check_window_manager(output):
    match = re.search(r"window id # (0x[0-9a-fA-F]+)", output)
    if match is None or int(match.group(1), 16) == 0:
        raise RuntimeError("桌面窗口管理器尚未就绪")


def main():
    # is-active 同时传多个服务时，只要其中一个运行就可能返回成功；逐个检查。
    for unit in ("isaaclab-vnc.service", "isaaclab-novnc.service"):
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=True)
    check_listeners(subprocess.check_output(["ss", "-H", "-ltn"], text=True))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:6080/vnc.html", timeout=5) as response:
        if response.status != 200 or b"noVNC" not in response.read(1024 * 1024):
            raise RuntimeError("noVNC 网页未正常提供")
    check_vnc()
    check_websocket()
    window_manager = subprocess.check_output(
        ["xprop", "-display", ":1", "-root", "_NET_SUPPORTING_WM_CHECK"],
        text=True, stderr=subprocess.STDOUT, timeout=5,
    )
    check_window_manager(window_manager)
    print("本机检查通过：服务、仅本机监听、网页、VNC 密码要求、WebSocket 转发、窗口管理器。")
    print("还需在你的电脑通过 SSH 隧道打开浏览器，输入 VNC 密码并验证桌面操作。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"noVNC 检查未通过：{error}", file=sys.stderr)
        sys.exit(1)
