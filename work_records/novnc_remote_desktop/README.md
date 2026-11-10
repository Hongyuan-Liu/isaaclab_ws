# noVNC 远程桌面

这套部署在服务器运行 XFCE 桌面，通过 TigerVNC 提供画面和键鼠操作，由 websockify 向浏览器中的 noVNC 转发。普通桌面操作不需要使用训练 GPU。

服务器端使用用户 `liuhongyuan`，桌面显示为 `:1`，VNC 端口为本机 `5901`，网页端口为本机 `6080`。你的电脑通过已有 SSH 入口建立隧道，再访问本机浏览器。服务随用户 systemd 启动，开启 linger 后可在登出后继续运行。

## 当前交付状态

**用户已确认使用控制密码后可正常操作桌面。日常开启、关闭入口已整理，见 [工具说明](tools/README.md)。** 当前工具沙箱设置了 `NoNewPrivs=1`，并禁止网络 socket、Docker 和用户 systemd 总线访问。实际证据及验证范围见 [VALIDATION.md](VALIDATION.md)。

将日常管理入口放入用户指定的 `/home/liuhongyuan/tools/noVNC`：

```bash
bash work_records/novnc_remote_desktop/install_tools.sh
```

该复制步骤无需 sudo、不修改密码或服务。复制后使用 `~/tools/noVNC/novnc.sh start` 开启，使用 `~/tools/noVNC/novnc.sh stop` 关闭。工具目录不依赖此工作区，保留已经安装的用户服务和检查器即可使用。当前工具对目标目录的写入被只读挂载阻止，尚需在服务器普通 SSH 终端完成这一次复制。

## 安装和密码

`install.sh` 是本次提供的 Bash 部署脚本，使用 Ubuntu 软件源安装系统组件，随后创建当前用户的两个服务。它不依赖激活 Conda；不会重装 Isaac Lab 或 NVIDIA 驱动。调用形式为 `bash 脚本路径`，查看说明用 `--help`。

在**服务器上你平时使用的普通 SSH 终端**，从工作区根目录执行：

```bash
bash work_records/novnc_remote_desktop/install.sh
```

不要使用 `sudo bash` 启动整个脚本，否则桌面会属于 root，脚本也会拒绝继续。密码只在该终端输入，不要发送到聊天中。

1. 脚本提示 `现在需要 sudo 验证`：输入你的 sudo 密码。安装耗时较长时，后续 sudo 可能再次验证。
2. 脚本提示 `现在设置独立的 VNC 密码`：输入并确认一个独立的 8 位 ASCII 密码；`view-only password` 选择 `n`。传统 VNC 密码只使用前 8 位，网络连接由 SSH 隧道加密。
3. 脚本启用服务，并自动检查本机链路。仅检查成功后才输出连接步骤；启动或链路检查失败会停止并禁用这两个服务，并输出日志。

脚本可重复运行：已有密码会保留，已经运行的桌面不主动重启。同名的非本部署服务、符号链接或被其他进程占用的端口会导致预检退出，不会被接管。

如果你的账户在普通 SSH 终端也没有 sudo 权限，需要管理员安装脚本列出的系统依赖，并为该用户启用 linger；无需修改 sudoers 给桌面 root 权限。管理员完成这部分前，本脚本不能完成部署。

### 已完成安装后的服务修复

软件和密码已经配置时，从服务器普通 SSH 终端运行：

```bash
bash work_records/novnc_remote_desktop/install.sh --services-only
```

该选项更新本部署的用户配置和验证器，清除此前的启动失败计数，启用并启动服务，等待桌面就绪后运行链路检查。它保留密码及 linger 设置，不调用 sudo 或 apt。已运行的桌面不会被主动重启；如需将新的启动参数应用到正在运行的桌面，应先保存应用，再使用上文停止命令停止这两个服务。

如果曾选择设置 view-only 密码，可以保留：正常操作桌面使用首次设置的控制密码，只读密码只能观看，不能发送键鼠输入。

## 在自己的电脑连接

以下命令在**你自己的电脑终端**执行。把 `liuhongyuan@服务器地址` 替换为平时登录这台服务器使用的 SSH 目标或别名；沿用原来的 `-p`、`-i`、`-J` 等必要选项。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:6080:127.0.0.1:6080 liuhongyuan@服务器地址
```

`ssh` 是远程登录工具，`ssh --help` 可查看入口帮助（部分版本使用 `ssh -h`）。`-N` 表示只建立隧道；`-L 本机地址:本机端口:服务器目标地址:目标端口` 把本机 6080 转发到服务器本机 6080；`ExitOnForwardFailure=yes` 在本机转发建立失败时退出。

保持终端连接，在本机浏览器打开：

<http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=remote&view_only=0>

输入最初设置的 **VNC 控制密码**。`autoconnect=1` 自动连接，`resize=remote` 随浏览器窗口调整远程分辨率，`view_only=0` 关闭浏览器端只读设置。密码不放入 URL。

若本机 6080 已占用，可把 `-L` 的第一个 `6080` 改成 `16080`，浏览器地址也改成 `127.0.0.1:16080`，服务器配置无需变化。关闭隧道后桌面继续运行；下次重建 SSH 隧道即可恢复连接。

首次登录若 XFCE 询问面板布局，选择默认布局。打开终端、运行 `whoami` 和 `hostname`，确认属于自己的服务器账户，并验证键鼠输入和窗口操作。

### 能看到桌面但无法操作

先在 noVNC 左侧展开工具栏，打开齿轮设置，确认 **View Only / 只读** 未勾选。也可以用上方带 `view_only=0` 的地址重新打开页面，该参数优先于浏览器保存的只读设置。

如果服务端配置过 view-only 密码，应断开 noVNC 连接并用最初设置的控制密码重新登录。浏览器关闭只读设置不会提升只读密码的权限；只读密码只能观看，键盘和鼠标事件均被服务端忽略。

如果仍然异常，需要区分：鼠标点击和键盘都无效、仅鼠标无效、操作实际有效但光标不可见。这三种现象对应不同的后续排查，不应仅凭“鼠标不动”就重装或重启桌面。

## 管理和复查

以下命令均在服务器的普通用户终端执行，无需 sudo。`systemctl --user` 管理当前用户的服务，`journalctl --user` 读取它们的日志；帮助分别为 `systemctl --help` 和 `journalctl --help`。

查看状态与重新运行本机检查：

```bash
systemctl --user status isaaclab-vnc.service isaaclab-novnc.service --no-pager
/usr/bin/python3 "$HOME/.local/share/isaaclab-novnc/verify.py"
```

停止桌面与网页，结束这套服务中的应用：

```bash
systemctl --user stop isaaclab-novnc.service isaaclab-vnc.service
```

重新启动：

```bash
systemctl --user start isaaclab-vnc.service isaaclab-novnc.service
```

查看最近日志：

```bash
journalctl --user -u isaaclab-vnc.service -u isaaclab-novnc.service -n 100 --no-pager
```

修改 VNC 密码前先停止服务，再设置并启动；这会关闭桌面应用，请先保存文件：

```bash
systemctl --user stop isaaclab-novnc.service isaaclab-vnc.service
tigervncpasswd "$HOME/.local/share/isaaclab-novnc/passwd"
systemctl --user start isaaclab-vnc.service isaaclab-novnc.service
```

关闭开机启动并停止：

```bash
systemctl --user disable --now isaaclab-novnc.service isaaclab-vnc.service
```

安装的配置位于 `~/.config/systemd/user/isaaclab-{vnc,novnc}.service`，密码、桌面入口与验证工具位于 `~/.local/share/isaaclab-novnc/`。删除部署时先执行上一条禁用命令，再删除这两个专属服务文件和专属数据目录，最后运行 `systemctl --user daemon-reload`。如果该用户没有其他需要登出后运行的服务，可以再执行 `sudo loginctl disable-linger liuhongyuan`；linger 是整个用户的共享设置，不应随意关闭。无需为移除本部署而清理共享系统软件包。

## 使用现有 Isaac Lab 环境

从远程桌面的终端继续使用原工作区和 `conda activate isaaclab-3.0`，训练命令与 GPU 选择沿用现有教程。普通桌面成功不代表 Isaac Sim 的 Vulkan 三维窗口已经可用，这需要单独验证；本次未执行 Isaac Sim GUI 或 GPU 测试。

参考：[noVNC 项目](https://github.com/novnc/noVNC)、[websockify 项目](https://github.com/novnc/websockify)、[Ubuntu 22.04 TigerVNC 参数](https://manpages.ubuntu.com/manpages/jammy/man1/tigervncserver.1.html)、[用户 linger](https://manpages.ubuntu.com/manpages/jammy/man1/loginctl.1.html)。
