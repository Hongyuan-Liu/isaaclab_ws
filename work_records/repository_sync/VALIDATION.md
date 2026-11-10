# 工作区Git仓库验收

用户指定Gitee origin，并随后确认本次只完成本地仓库，由用户自行推送。已按指定值设置全局Git署名liuhongyuan / 1097235313@qq.com；没有写入认证信息。

根仓库main统一管理topics/projects/work_records；11个子工程原Git元数据保存在忽略的.git_backups/，不丢弃其原暂存状态。IsaacLab为唯一160000子模块，公开来源https://github.com/isaac-sim/IsaacLab.git，固定e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4（v3.0.0），框架工作树干净。

.gitignore排除安装包、图形运行库、本机配置、凭据、缓存及训练日志/模型权重/报告/视频。模型资源需要纳入仓库：移除11份生成器属性中的LFS过滤规则，根.gitattributes以普通Git二进制保存USD，无需Gitee LFS；36个USD文件只有4份不同内容。安装包与运行库仍在磁盘，不重装环境。

验证：218份Python语法、G1五项核心测试、根README五个本地链接与五个Bash块通过。检查暂存区没有本机环境和生成产物，未发现所查凭据格式；101个既有模型/检查点/导出二进制的SHA-256保持。根仓库新配置及README空白检查通过；首次导入既有源文件有少量原有空白警告，没有为此修改第三方来源文档。

从本地main实际克隆到临时目录，使用本地官方源初始化子模块，检出同一v3.0.0提交；36个USD的SHA-256一致、克隆工作树干净、各pyproject的框架相对路径有效。临时克隆已删除，无额外GPU服务。本次不验证Gitee认证与服务端配额；没有推送，也没有覆盖远程历史。

README补齐学习入口、目录、版本、递归克隆、固定子模块同步、已有Conda接入、忽略范围及手动推送命令。教程引用的本机实验输出不随Git分发，根README明确新机器需要按章节生成。详细计数见verification.json。

## 根README的环境安装补充

补齐新机器Conda Python 3.12、pip版Isaac Sim 6.2.0.0、官方v3.0.0可编辑安装器与RSL-RL/Viser选择项、本机兼容组合、包与CLI检查，再接入独立工程。区分首次安装和已有环境日常使用；未修改用户链接的官方ECR Action README。

对照本地installation.rst、文档命令生成器、安装器、pyproject、install_profile.yaml及已安装元数据，10个Bash块语法、5个本地链接、官方帮助入口和pip show通过。系统/安装说明链接锚点与本地Sphinx标签一致。本次未新建Conda环境、执行安装、重解析依赖或启动GPU仿真；因此不宣称在新机器完整重装验收。
