# robot_learning

机器人学习工程：在 Isaac Lab 3.0 上训练机器人策略。当前任务是宇树 G1 29DoF 在粗糙地形上跟踪速度命令（`RobotLearning-Velocity-Rough-G1`），策略除本体感觉外还使用躯干周围 187 点的地形高度扫描；训练好的策略导出后由 [mujoco_sim2sim](../mujoco_sim2sim/README.md) 在 MuJoCo 中验证。工程按"机器人资产 + 任务"组织，后续可以加入其他机器人和其他学习方法。

## 文档

- [粗糙地形任务设计.md](docs/粗糙地形任务设计.md)：为什么需要地形感知，地形与课程、高度扫描器、观测、奖励、终止和 PPO 怎样设计。
- [训练与演示.md](docs/训练与演示.md)：环境、冒烟、正式训练、看训练趋势、演示与录像、导出 sim2sim 文件。
- [训练与验证报告.md](docs/训练与验证报告.md)：正式训练的结果，以及 Isaac 与 MuJoCo 的验证与对照。
- [问题与修复记录.md](docs/问题与修复记录.md)：训练、演示和导出中遇到的问题，原因、修复与验证。

## 目录

```text
robot_learning/
├── scripts/
│   ├── train.sh / train.py          # 训练：调用官方 run_train_cli
│   ├── play.sh / play.py            # 演示与策略导出：调用官方 run_play_cli
│   ├── export_deploy.py             # 写出 exported/deploy.yaml
│   ├── record_reference.py          # 写出 exported/course.npz、reference.npz
│   └── evaluate_course.py           # Isaac 侧重复试验，统计摔倒率，可在 MuJoCo 中重放对照
├── src/robot_learning/
│   ├── assets/g1/                   # G1 29DoF USD、关节顺序、执行器与默认姿态
│   ├── tasks/velocity/
│   │   ├── mdp/                     # 官方没有的观测、奖励、终止、课程函数
│   │   └── config/g1_rough/         # 任务注册、场景、观测、奖励、终止、环境组合、PPO
│   ├── deploy.py                    # 从任务配置生成部署配置并与训练快照核对
│   └── course.py                    # sim2sim 试验场地形与高度场栅格化
├── tests/                           # 单元测试，不启动仿真
└── docs/
```

## 最短路径

在工作区根目录执行：

```bash
uv sync --project projects/robot_learning                                                  # 首次
bash projects/robot_learning/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke  # 冒烟
bash projects/robot_learning/scripts/train.sh                                                # 正式训练（4096 副本、15000 轮，默认 7 号卡）
bash projects/robot_learning/scripts/play.sh                                                 # Viser 演示并导出 policy.onnx
```

导出 sim2sim 所需文件、录像、续训和 Isaac 侧对照见 [训练与演示.md](docs/训练与演示.md)。
