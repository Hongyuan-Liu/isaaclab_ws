# mujoco_sim2sim

在 MuJoCo 4.x 中运行 [robot_learning](../robot_learning/README.md) 导出的策略（sim2sim）：读取训练端导出的 `policy.onnx` 和 `deploy.yaml`，复现观测、PD 控制和地形高度扫描；用训练端导出的试验场高度场搭同一块地形，先与 Isaac 逐项对照，再录制视频或交互运行。不依赖 Isaac Lab 和 PyTorch，使用独立的 uv 环境。

原理和全部用法见 [sim2sim原理与使用.md](docs/sim2sim原理与使用.md)。开发和验证中遇到的问题（包括平地正常、一上台阶就摔的原因）见 [问题与修复记录.md](docs/问题与修复记录.md)。

## 目录

```text
mujoco_sim2sim/
├── commands/default.yaml            # 录制模式的默认速度命令表
├── src/mujoco_sim2sim/
│   ├── robots/g1/                   # 宇树官方 G1 29DoF MJCF、网格与来源说明
│   ├── deploy.py                    # 读取 deploy.yaml
│   ├── scene.py                     # 机器人 + 地形（平地、试验场高度场、单侧台阶）
│   ├── scan.py                      # 高度扫描
│   ├── observations.py              # 观测与历史
│   ├── policy.py                    # ONNX 推理
│   ├── sim.py                       # 控制循环
│   ├── check.py                     # 与 Isaac 逐项对照
│   ├── commands.py                  # 速度命令表
│   ├── session.py                   # 一次运行的共用部分
│   ├── modes/                       # record（默认）、viser、viewer 三种运行方式
│   ├── evaluate.py                  # 重复试验：重放 Isaac 的全部试验，统计摔倒率
│   └── cli.py                       # 命令行入口 mujoco-sim2sim
└── tests/                           # 单元测试与测试夹具
```

## 最短路径

在工作区根目录执行，`<run>` 是 robot_learning 的训练运行目录，其 `exported/` 下已有 `policy.onnx`、`deploy.yaml`、`course.npz`、`reference.npz`（生成方法见 [训练与演示.md](../robot_learning/docs/训练与演示.md) 第 6 节）：

```bash
uv sync --project projects/mujoco_sim2sim                                                  # 首次
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim check --exported <run>/exported            # 与 Isaac 逐项对照
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported --tile pyramid_stairs  # 录制视频
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported --mode viser          # 浏览器交互
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim evaluate --exported <run>/exported --isaac <run>/isaac_course/<时间>  # 重放 Isaac 的重复试验，比摔倒率
```

单元测试：`projects/mujoco_sim2sim/.venv/bin/python -m unittest discover -s projects/mujoco_sim2sim/tests`。
