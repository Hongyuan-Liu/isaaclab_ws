# 配置按职责拆分验收

用户要求场景、命令、动作、观测、奖励、事件、终止、课程分别放文件，最后在G1VelocityEnvCfg组合。保留简洁的assets/tasks与官方Python/Shell入口，不恢复其它运行辅助层。

机械迁移现有类体和局部辅助函数，参数与实现函数不改。新增scene_cfg.py、commands_cfg.py、actions_cfg.py、observations_cfg.py、rewards_cfg.py、events_cfg.py、terminations_cfg.py、curriculum_cfg.py；env_cfg.py只保留组装、时间/后端与play设置，共47行。观测组的policy/critic留在同一观测文件，速度命令子配置与命令管理项留在同一命令文件。

拆分前保存当前源文件和训练/play/PPO YAML，拆分后三份快照逐字段完全一致；观测键顺序额外核对一致。5项核心unittest通过，官方train.sh/play.sh --help完成任务配置解析，Ruff、Python语法和28本地链接检查通过。框架工作树无修改，无新依赖，无新GPU服务，不改旧工作区与用户权重。基于等价快照与实际配置导入验证，不重复长训练。

工程运行文档、README源码入口与AGENTS已同步，当前偏好是“配置按职责拆分、env_cfg显式组合”，与撤掉额外CLI/契约/统计框架并不冲突。各文件模块docstring与原注释保留；全部导入位于头部，无动态加载或配置工厂层。
