# noVNC 开启与关闭

管理入口位于 `/home/liuhongyuan/tools/noVNC/novnc.sh`。它使用已经配置好的 XFCE、TigerVNC 和 noVNC 用户服务，日常管理以 `liuhongyuan` 运行，无需 sudo、激活 Conda 或重新安装软件。

在服务器终端开启：

```bash
/home/liuhongyuan/tools/noVNC/novnc.sh start
```

开启会启动桌面和网页，等待本机检查通过后打印连接方式。重复开启不会重启正在运行的桌面。

关闭前请保存远程桌面中的文件，下面命令会结束该桌面中的应用：

```bash
/home/liuhongyuan/tools/noVNC/novnc.sh stop
```

## 其他操作

下面命令可从服务器任意目录执行：

| 操作 | 命令 |
|---|---|
| 查看状态 | `~/tools/noVNC/novnc.sh status` |
| 重新启动 | `~/tools/noVNC/novnc.sh restart` |
| 查看最近日志 | `~/tools/noVNC/novnc.sh logs` |
| 检查本机连接链路 | `~/tools/noVNC/novnc.sh check` |
| 显示连接方式 | `~/tools/noVNC/novnc.sh connection` |
| 查看帮助 | `~/tools/noVNC/novnc.sh help` |

`status` 分别检查两个服务，全部为 `active` 时退出码为 0，否则为 1。`start` 遇到启动或本机检查失败时返回非零并输出日志；它不会为了处理错误而关闭原本正在使用的桌面。

`stop` 关闭当前运行的服务，现有开机启动设置保留。如果还需要禁用开机启动，可运行：

```bash
systemctl --user disable isaaclab-vnc.service isaaclab-novnc.service
```

再次启用开机启动：

```bash
systemctl --user enable isaaclab-vnc.service isaaclab-novnc.service
```

## 自己的电脑连接

在自己的电脑建立 SSH 隧道并保持该终端连接：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:6080:127.0.0.1:6080 -p 24022 liuhongyuan@120.224.26.55
```

浏览器打开：

<http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=remote&view_only=0>

输入首次设置的 **VNC 控制密码**。另设的 view-only 密码只能观看，不能操作鼠标和键盘。`view_only=0` 关闭浏览器端只读设置，不会改变服务端密码的权限。密码不保存在此目录或连接 URL 中。

关闭浏览器或 SSH 隧道会断开观看连接；关闭服务器上的桌面使用 `novnc.sh stop`。

## 已安装配置的位置

- 用户服务：`~/.config/systemd/user/isaaclab-vnc.service`、`isaaclab-novnc.service`。
- 密码、XFCE 入口和检查器：`~/.local/share/isaaclab-novnc/`。
- 服务日志：`novnc.sh logs`；TigerVNC 会话日志通常位于 `~/.vnc/`。

本目录的管理入口依赖这些已有配置，可以独立于 Isaac Lab 工作区使用。它不修改仿真环境或训练 GPU 选择。
