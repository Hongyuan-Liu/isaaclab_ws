# noVNC 日常管理入口整理

用户已确认控制密码登录后可正常操作桌面。当前需求是提供开启、关闭等管理命令，文件放到 `/home/liuhongyuan/tools/noVNC`。

## 实现

- `tools/novnc.sh`：统一入口，支持 start、stop、restart、status、logs、check、connection、help。
- `tools/README.md`：目标目录内的独立操作说明，使用当前已经验证的 SSH 地址和端口，不记录密码。
- `install_tools.sh`：把上面两个文件安装到用户指定目录；默认 `/home/liuhongyuan/tools/noVNC`。不安装系统依赖、不修改密码、不重启服务。
- `test_management.py`：用隔离的 Bash 命令替身验证真实管理脚本的服务编排；另在临时目录验证工具复制。

继续使用现有 `isaaclab-vnc.service` 和 `isaaclab-novnc.service`。start 对已运行服务不重复重启，只重置实际 failed 的服务，随后等待既有本机链路检查通过；stop 关闭网页与桌面；restart 明确先停止再开启。开机启动设置沿用现状，stop 不额外更改它。停止会结束远程桌面的应用，应在说明中写清楚。

管理入口不依赖本工作区：服务、密码、XFCE 入口和检查器继续使用已安装的用户配置路径。保留 `work_records/` 中的安装和诊断记录，不把凭据或诊断日志复制到 tools。

## 验证及交付边界

- [x] 测试先行，覆盖 start/stop 顺序、混合服务状态、启动失败、状态返回和帮助入口。
- [x] 实现日常管理入口和复制脚本，完成 Shell 语法及临时目录复制验证。
- [x] 更新实施记录与旧入口说明。
- [ ] 将文件实际放入目标目录。

工具对目标目录的实际写入探测返回 `Errno 30: Read-only file system`。因此只能先在工作区准备可交付文件；当前不声称目标目录已部署。用户在普通 SSH 终端执行一次复制脚本即可完成该步骤，无需 sudo。真实 stop/start 会中断当前桌面且当前工具也无法连接 systemd，本次使用隔离测试，不停止用户正在使用的服务。
