# noVNC 部署验证记录

日期：2026-11-09。主机：`gpu24`，Ubuntu 22.04.5 LTS，普通用户 `liuhongyuan`。

## 实际交付范围

部署脚本、两个用户服务、XFCE 入口、链路验证器和操作说明已编写。**初次交付时尚未安装软件或启动服务；随后用户在普通 SSH 终端安装成功，但第一次启动失败，修复和当前状态见文末。尚未完成远程连接验收。**

工具环境的只读检查结果：

- `sudo -n -l`：报告 `NoNewPrivs` 限制，不能提权。这不是等待输入密码。
- `docker version`：访问 Docker socket 被拒绝。
- `systemctl --user is-system-running`：用户总线访问被拒绝。
- Python 尝试创建并绑定本机临时 socket：`Operation not permitted`。
- `curl` 访问 Ubuntu 软件源：连接失败。
- `apt-cache policy` 可以读取本地缓存，Ubuntu 22.04 软件源包含所需的 noVNC、websockify、TigerVNC、XFCE 包，但没有下载或安装。

没有申请提权，也没有尝试通过其他接口绕过限制。安装须由用户在普通 SSH 终端执行；sudo 验证和 VNC 密码设置届时交互提示。

## 已运行的检查

```bash
python3 -m unittest discover -s work_records/novnc_remote_desktop -p 'test_*.py' -v
bash -n work_records/novnc_remote_desktop/install.sh
sh -n work_records/novnc_remote_desktop/xstartup
bash work_records/novnc_remote_desktop/install.sh --help
```

结果：7 项离线测试通过；Bash/Sh 语法检查通过；帮助入口正常。测试涵盖本机监听、拒绝任意非本机监听、缺失端口、VNC 密码认证要求、截断数据、WebSocket 握手和真实 RFB 协议头、窗口管理器的有效窗口 ID。测试使用内存协议数据，不是运行中服务或真实浏览器验证。

测试先于初版验证器编写，首次运行因缺少 `verify.py` 失败；实现后首批 5 项通过。随后新增窗口管理器检查测试，先因缺少对应函数失败，实现后 7 项全部通过。离线 WebSocket 测试进一步涵盖错误 HTTP 状态、错误握手校验值、错误协议头、截断帧和分帧。

```bash
bash work_records/novnc_remote_desktop/install.sh
```

结果：退出码 1，输出 `当前进程禁止提权（NoNewPrivs=1）` 和改用普通 SSH 终端的提示。退出发生在 sudo、软件安装、密码写入和服务创建之前。

```bash
systemd-analyze --user verify work_records/novnc_remote_desktop/isaaclab-vnc.service work_records/novnc_remote_desktop/isaaclab-novnc.service
```

结果：退出码 1。报告沙箱无法绑定私有 socket、无法访问系统总线，以及尚未安装 `/usr/bin/tigervncserver` 和 `/usr/bin/websockify`。**本项未通过**；配置文件静态解析检查不代替 systemd 的实际加载检查。

静态检查另覆盖：Python 语法、Markdown 本地链接、两个服务所需配置段、VNC 本机监听和认证选项、websockify 的本机绑定及目标地址。

## 待普通 SSH 终端执行

1. 执行 `bash work_records/novnc_remote_desktop/install.sh`，在终端交互处理 sudo 密码和 VNC 密码。
2. 脚本会安装系统软件，写入用户配置，开启 linger 和用户服务。
3. 脚本自动检查服务状态、本机监听、HTTP 页面、VNC 认证类型、WebSocket 到 VNC 的转发和 XFCE 窗口管理器。失败会停止并禁用本次两个服务。
4. 用自己的电脑建立 SSH 隧道，在浏览器输入 VNC 密码，操作终端、窗口和键鼠。
5. 如需结束运行，按 README 的停止命令关闭服务；部署服务本身是用户请求的持续服务，不是临时测试进程。

本次没有运行 GPU 仿真或训练测试，没有选择或占用训练 GPU，没有验证 Isaac Sim 的 Vulkan GUI。

## 09:24 首次启动失败及修复

用户提供的终端输出表明：系统依赖和 VNC 密码已安装、已开启 linger、已创建用户服务；VNC 服务随后以 255 退出，noVNC 随依赖停止。安装脚本在检查失败后已停止并禁用两个服务。

根因是初版服务末尾的 `-nolisten tcp`。本机 `/usr/share/perl5/TigerVNC/Config.pm` 的 `parseCmdLine` 优先把裸字符串识别为显示主机，因而将 `tcp` 解析成远程主机，并只把 `-nolisten` 留在额外参数中。`/usr/bin/tigervncserver` 检测到 remote 后调用 `ssh tcp ...`，与日志完全对应。没有网络 DNS 配置问题需要修复。

通过直接调用本机官方 `TigerVNC::Config::parseCmdLine` 复现，旧参数得到 `remote=1, host=tcp`。该调用不执行服务入口，不读取密码，也不创建桌面。增加服务参数回归测试，修改前失败；移除这组透传参数后，真实解析结果为本地显示 `:1`、本机监听、5901 端口、VncAuth 认证且没有额外参数。验证器另检查 6001 没有 X11 TCP 监听，避免把 VNC 的本机绑定误当作 X11 的配置结论。

新增 `install.sh --services-only`：只更新本部署的用户文件、清除失败启动计数并启用服务，再执行现有等待和检查。保留已设置的密码及 linger，不调用 sudo 或 apt。用户另设的 view-only 密码不是失败原因；输入首次控制密码才能操作桌面。

修复后的检查：

- `python3 -m unittest discover -s work_records/novnc_remote_desktop -p 'test_*.py' -v`：9 项通过，包含真实 TigerVNC 参数解析回归测试。
- `bash -n .../install.sh`、`sh -n .../xstartup`：退出 0。
- `install.sh --help`：包含仅更新服务的入口。
- 依赖安装后再次执行 `systemd-analyze --user verify ...`：退出 0，仍报告沙箱无法绑定私有 socket 和连接系统总线；不代表服务实际运行验证。

仍待用户在普通 SSH 终端执行修复入口并提供本机链路检查结果，随后验收 SSH 隧道和浏览器密码登录。当前工具未修改沙箱外的已安装服务文件，也未启动服务。

## 服务更新提前退出：reset-failed 处理修复

用户运行 `--services-only` 后，`reset-failed` 报 `isaaclab-novnc.service not loaded`，脚本在启动前退出。该命令同时处理两个单元，而已停止且非失败状态的 noVNC 单元可能已经从 systemd 内存卸载；在 `set -e` 下，清理步骤的非零状态阻止了后续启动。

修复为逐个使用 `is-failed --quiet` 检查，仅对实际处于 failed 状态的单元执行 `reset-failed`。不存在的运行时状态无需清理；之后由 `enable --now` 正常加载服务文件。`daemon-reload` 和真正的启动错误仍然会导致失败，不将这些错误忽略。

新增 `test_startup.py`，在隔离 Bash 中执行安装脚本的实际启动片段，以替代的 systemctl 函数模拟状态，不接触真实总线或服务。修改前复现本次报错；修改后覆盖以下四种情况：已卸载单元不阻止启动、失败 VNC 与已卸载 noVNC 混合状态、真实启动失败时清理服务、重载失败时不尝试启动。

最终验证：13 项测试通过，Bash/Sh 语法检查通过。服务实际启动仍需在普通 SSH 终端运行 `bash install.sh --services-only`（用户目前位于此脚本目录）；无需 sudo 或重新设置密码。未把用户提供的任何密码写入文件、命令或日志。

## 浏览器已连接，鼠标输入待排查

用户确认通过既有 SSH 入口转发本机 6080，能输入密码并看到桌面。服务日志也记录 VNC 客户端完成认证并协商像素格式，说明不能再将当前状态描述为服务未启动。

检查到服务端同时配置了控制密码和只读密码；未显示、解密或记录密码内容。日志尚不能判断浏览器本次使用了哪种权限。已读本机 `/usr/share/novnc/app/ui.js` 和 `core/rfb.js`：`view_only` 默认关闭，但可以由浏览器保存的设置开启；URL 配置优先于保存设置；只读模式会跳过鼠标和键盘事件。

连接示例加入 `view_only=0`，并补充使用控制密码重新登录的说明。该 URL 只关闭客户端只读模式，不能改变服务端只读密码的权限。仍需用户验证输入；若无效，需区分键鼠都无效、仅鼠标无效或仅光标不可见。本次未重启已运行的服务或修改密码。

用户随后确认浏览器未勾选只读、箭头仍不移动。代理直接运行两条 `tigervncconfig -display :1 -get ...` 命令，均退出 1，报无法打开显示；直接运行 `systemctl --user status ...` 报总线访问被沙箱拒绝。代理仍可读取服务日志，日志显示客户端正常协商像素格式，默认日志级别不记录每条输入事件，不能据此判断键鼠输入已送达。

为减少手动交互，提供只读 `diagnose_input.sh`，由普通 SSH 会话一次执行。该脚本采集实际 VNC 输入开关、X11 窗口管理器、输入设备，并在 12 秒内观察 X11 鼠标坐标与按键状态；结果自动保存到本目录 `input_diagnostic.log`，代理可后续直接读取。xinput 未安装时只临时解包已有 Ubuntu 缓存包，不下载或安装软件；临时目录退出时清理。脚本不修改认证、设备状态或运行中的服务。Bash 语法与内嵌 Python 语法已检查，未声称已在宿主桌面运行。

## 09:45 输入诊断结果及密码权限根因

用户执行诊断后，代理直接读取 `input_diagnostic.log`：`AcceptPointerEvents=1`、`AcceptKeyEvents=1`，窗口管理器存在，TigerVNC 输入设备已挂接至核心设备；观察期间指针坐标停留在 `(800, 450)`，状态变化为 0 次。全局输入开关没有禁用，但该记录本身不足以区分浏览器未发送输入和服务端忽略输入。

随后在用户已授权使用其提供凭据排查的范围内，使用隐藏输入和官方 `tigervncpasswd -f` 仅在内存中编码两项已提供凭据，分别与当前配置密码文件的控制条目和只读条目比对。未回显或保存明文密码，未输出编码内容，未解密密码文件。结果：用户称为“VNC 密码”的那项只匹配只读条目；用户称为“用户密码”的那项只匹配控制条目。

结合本机当前服务显式引用的同一密码文件，根因已确认：此前使用了服务端只读凭据。浏览器取消 View Only 不能改变服务端授予的权限。处理为断开 noVNC 后改用控制凭据重新登录，不改动密码文件、不重启桌面，不需要再次执行服务器命令。传统 VNC 只使用密码的前 8 位。

仍待用户在浏览器以控制权限重新登录后确认键鼠操作。此处没有声称已实际验证用户浏览器的鼠标输入恢复。

## 桌面操作确认与管理入口整理

用户随后明确反馈“可以了”，确认使用控制密码后键鼠正常，并要求将开启、关闭脚本放到 `/home/liuhongyuan/tools/noVNC`。

实现工作区内的 `tools/novnc.sh` 和 `tools/README.md`，提供 start、stop、restart、status、logs、check、connection、help。运行时复用现有用户服务、密码及已安装的检查器，不依赖本工作区。开启不重启已运行桌面；关闭同时停止网页和桌面；状态逐个检查两个服务；脚本不改变开机启动设置。

新增 `install_tools.sh`，默认仅复制这两个文件至用户指定目录；可传入其他目标目录用于复制验证。脚本不重装组件、不修改密码、不重启服务。

工具实测目标目录已存在，但创建临时写入探针返回 `Errno 30: Read-only file system`，没有写入目标目录。因此当前是已准备可交付文件，尚未在指定目标目录完成复制。需要用户在普通 SSH 会话执行一次复制入口，无需 sudo；未尝试绕过工具沙箱。

`test_management.py` 在隔离 Bash 中替代 systemctl/journalctl，对实际管理入口进行测试，覆盖失败状态清理、start 不调用 stop、stop 和 restart 顺序、启动失败、状态返回、帮助及连接信息、总线拒绝时不操作服务。复制测试在临时目录（包含空格）运行两次，核对文件内容、可执行权限、独立连接信息入口以及只复制预期两个文件。新增测试先运行并因缺少实现失败，实现后通过。

最终检查：22 项测试通过；全部 Shell 文件语法、Python 语法和文档本地链接通过。管理脚本的真实服务控制未在工具沙箱中执行，没有为了验证而关闭用户正在使用的桌面。
