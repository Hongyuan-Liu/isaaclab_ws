# sim2sim 原理与使用

本工程把 [robot_learning](../../robot_learning/README.md) 训练出的粗糙地形策略放进 MuJoCo 4.x 运行。策略换一个物理引擎还能走，说明它没有过度依赖 PhysX 的某些细节，也说明部署端的观测、控制和扫描实现是对的；这是上真机之前最便宜的一道检查。

本文先讲两个仿真器之间哪些东西必须一致、本工程怎么保证，再讲四个命令：`check`（逐项对照）、`run --mode record`（服务器录制，默认）、`run --mode viser`（浏览器交互）、`run --mode viewer`（桌面窗口）。

## 1. 文件与数据从哪里来

sim2sim 需要的东西都在训练运行目录的 `exported/` 下，由 robot_learning 的三个命令生成（命令见 [训练与演示.md](../../robot_learning/docs/训练与演示.md)）：

| 文件 | 生成者 | 用途 |
| --- | --- | --- |
| `policy.onnx`（及 `policy.onnx.data`） | 官方 `play` | 策略网络，输入 1415 维观测，输出 29 维动作 |
| `deploy.yaml` | `scripts/export_deploy.py` | 部署参数：关节顺序、默认角、PD、力矩上限、电枢惯量、时序、观测项排布、扫描射线坐标、命令范围 |
| `course.npz` | `scripts/record_reference.py` | 试验场：六种子地形各一块，栅格化成高度表 |
| `reference.npz` | `scripts/record_reference.py` | Isaac 在试验场上运行策略时逐步记录的状态与观测，供 `check` 对照 |

MuJoCo 端不导入 Isaac Lab，也不装 PyTorch。它在一个独立的 uv 环境里（`mujoco~=4.1`、`onnxruntime`、`numpy`、`pyyaml`、`viser`、`imageio`），所有和训练有关的数值都从 `deploy.yaml` 读，不在代码里重复写。

源码在 [src/mujoco_sim2sim/](../src/mujoco_sim2sim/)，按职责分文件：

- [deploy.py](../src/mujoco_sim2sim/deploy.py)：读取 `deploy.yaml`，得到 `DeployConfig`。
- [robots/](../src/mujoco_sim2sim/robots/)：宇树官方 G1 29DoF MJCF 和网格，来源与哈希见 [来源说明](../src/mujoco_sim2sim/robots/g1/来源说明.md)。
- [scene.py](../src/mujoco_sim2sim/scene.py)：用 `MjSpec` 组装机器人加地形（平地、试验场高度场、单侧台阶）。
- [scan.py](../src/mujoco_sim2sim/scan.py)：高度扫描。
- [observations.py](../src/mujoco_sim2sim/observations.py)：按 `deploy.yaml` 的观测项顺序拼观测和历史。
- [policy.py](../src/mujoco_sim2sim/policy.py)：ONNX 推理。
- [sim.py](../src/mujoco_sim2sim/sim.py)：控制循环 `Sim2Sim`。
- [check.py](../src/mujoco_sim2sim/check.py)：与 Isaac 逐项对照。
- [session.py](../src/mujoco_sim2sim/session.py) 和 [modes/](../src/mujoco_sim2sim/modes/)：一次运行的共用部分和三种运行方式。
- [cli.py](../src/mujoco_sim2sim/cli.py)：命令行入口 `mujoco-sim2sim`。

## 2. 两个仿真器必须一致的地方

策略只认它训练时见过的输入格式。下面每一项不一致，都会让策略看到"错误的世界"，结果往往不是直接摔倒，而是走歪、乱抖或在特定地形上失控。

**时序**。Isaac 物理步长 0.005 s，每 4 步推理一次（50 Hz）。MuJoCo 端推理频率相同，物理步取它的一半（0.0025 s，原因见下面的"接触"），控制循环按"控制周期 ÷ 物理步"在每次推理后走 8 步。

**接触**。PhysX 的接触近乎刚性；MuJoCo 的接触是软约束，默认 `solref = (0.02, 1)` 下脚会陷进地面几毫米，在台阶边、方块棱上容易卡住。[scene.py](../src/mujoco_sim2sim/scene.py) 把所有几何体的 `solref` 设为 (0.005, 2)：时间常数 5 ms、过阻尼。MuJoCo 要求时间常数不小于 2 个物理步，所以物理步减半。这一项在同一批 180 次试验上把 MuJoCo 的摔倒从 102 次降到 22 次，与 Isaac 相同，排查过程见 [问题与修复记录](问题与修复记录.md) 第 2 条。

**PD 与执行器**。Isaac 用 PhysX 隐式 PD；MuJoCo 端在每个物理步显式计算 `τ = clip(kp (q* − q) − kd q̇, ±力矩上限)`，写入 MJCF 里的电机（增益为 1 的力矩电机）。目标角 `q* = 默认角 + 0.25 × 动作`，在一次推理后的 4 个物理步内保持不变。kp、kd、力矩上限、电枢惯量都从 `deploy.yaml` 读；MJCF 关节自带的阻尼和摩擦损耗清零，因为 Isaac 资产里没有这两项。

**关节顺序**。训练端用 `joint_ordering` 把关节固定为宇树 SDK 顺序，官方 MJCF 的关节和电机也是这个顺序。`tests/test_robot.py` 检查 MJCF 关节名与 `deploy.yaml` 的 `joint_names` 逐个相同，所以代码里没有任何重排。

**碰撞形状**。机器人靠什么部位接触地面，必须与训练时一样。官方 MJCF 与 Isaac 的 USD 在这里不同：USD 的脚底是一个 15 × 6 × 1.5 cm 的鞋底盒加 5 个 5 mm 小球（四角和脚尖），MJCF 只有四角的 4 个小球；MJCF 还给髋横滚、踝俯仰、肩横滚、肘、腕俯仰这些件加了网格凸包碰撞，USD 里它们没有碰撞。平地上两边都只有脚底四角着地，看不出差别；脚踩在台阶边、方块角或凸起上时，Isaac 里鞋底盒托住了脚，MuJoCo 里脚会继续下沉、翻转，策略在平地上走得好、一上台阶就失稳。[robots/\_\_init\_\_.py](../src/mujoco_sim2sim/robots/__init__.py) 的 `robot_spec` 在读入 MJCF 时按 USD 补上鞋底盒和脚尖小球、关掉多出的碰撞（MJCF 文件本身不改），`tests/test_robot.py` 检查这些形状。`check` 只比较运动学和观测，查不出碰撞形状的差别，所以要靠这一条清单保证。

**四元数约定**。Isaac Lab 3.0 的四元数是 (x, y, z, w)，MuJoCo 是 (w, x, y, z)。`record_reference.py` 写盘前已转成 wxyz，MuJoCo 端全部按 wxyz 处理。

**观测**。各项的读取方式：

- `base_ang_vel`：MuJoCo 自由关节的 `qvel[3:6]` 本身就是基座坐标系角速度，与 Isaac 的 `root_ang_vel_b` 一致；世界系角速度要转换，这里不需要。
- `projected_gravity`：基座旋转矩阵的转置乘 (0, 0, −1)。
- `joint_pos_rel`、`joint_vel_rel`：`qpos[7:]` 减默认角、`qvel[6:]`。
- `last_action`：上一次策略原始输出。
- `velocity_commands`：命令 (vx, vy, wz)。

每项先裁剪、再乘缩放（与 Isaac 观测管理器相同的顺序），然后按 `history_order: term` 拼成每项 5 帧、旧到新。回合开始时用第一帧填满历史，与 Isaac 历史缓冲首次写入的行为一致。

**高度扫描**。这是最容易出错的一项。MuJoCo 端复现 Isaac `RayCaster` 的偏航对齐网格：

```text
起点[i] = 躯干位置 + Rz(躯干偏航) · (x_i, y_i, 0) + (0, 0, 20)
方向    = (0, 0, −1)
读数[i] = z_躯干 − z_命中[i] − 0.5      未命中按 −inf 处理，再裁剪到 [−1, 5]
```

`(x_i, y_i)` 直接取自 `deploy.yaml` 的 `height_scan.ray_xy`，它由训练端调用 Isaac 的 `grid_pattern` 生成，顺序与训练完全相同。射线只与地形几何体（geom group 2）求交，打不到机器人自己。偏航从躯干四元数算出，俯仰和横滚不影响落点。`tests/test_scan.py` 用"台阶只在左侧"的场景检查：台阶出现在 y > 0 的射线里；机器人掉头（偏航 π）后台阶移到 y < 0 的射线里；俯仰不改变落点。

## 3. 试验场：同一块地形

要比较两个引擎，地形也必须相同。`record_reference.py` 构造一个 1 行 × 6 列的地形生成器配置：六种子地形各一块，难度相同（默认 0.5），中间没有混合。Isaac 环境用它生成地形，并在每块上放一个机器人运行策略。

地形网格要搬到 MuJoCo。MuJoCo 把网格几何体（mesh）按凸包处理碰撞，台阶会变成一个实心斜块，不能直接用；所以把地形栅格化成高度场（hfield）。`rasterize`（robot_learning 的 [course.py](../../robot_learning/src/robot_learning/course.py)）在地形的水平范围内每 0.02 m 自上而下打一条射线，记录表面高度。栅格化的对象是 Isaac 高度扫描器求交用的那份网格本身：`random_rough` 等地形取自全局随机数，用同一配置重新生成会得到另一块地形。

高度场与原网格有两处差别：

- 竖直的台阶边缘在高度场里变成一个栅格（0.02 m）宽的斜坡。射线恰好落在这 2 cm 里时，两边读数最多相差这一级台阶的高度。
- `random_rough` 上偶有沿网格对角线、比 0.02 m 还细的棱，棱顶比周围所有采样点都高，高度场表达不了。受影响的射线不到 0.01%，误差几毫米。

所以 MuJoCo 里的台阶边缘比 Isaac 里略"圆"一点，接触在这些地方会有细微差别；平坦处（台阶面、方块顶、斜坡面）完全一致。

## 4. 对照检查：`check`

```bash
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim check --exported <run>/exported
```

`check` 不运行策略，也不做动力学。它读 `reference.npz` 中每一步、每块地形上 Isaac 的机器人状态（基座位置姿态、线速度角速度、关节角和关节速度），原样写进 MuJoCo，做一次前向运动学，然后复算躯干位置、高度扫描和单帧观测，与 Isaac 记录的值逐项比较。状态完全相同而读数不同，问题只可能在运动学模型、地形、扫描或观测定义上。短训练策略上的一次输出：

```text
term                     max |err|  limit
torso_pos_w              3.517e-06  0.001
base_ang_vel             3.576e-08  0.0001
projected_gravity        3.305e-07  0.0001
velocity_commands        0.000e+00  0.0001
joint_pos_rel            2.861e-08  0.0001
joint_vel_rel            1.192e-08  0.0001
last_action              0.000e+00  0.0001
height_scan              2.134e-01  relief + 0.002
scan median              5.597e-07  0.002
scan err-relief p99.9    3.863e-06  0.002
scan err-relief max      6.660e-03
  pyramid_stairs         3.353e-06
  ...
rays near edges 16.5%; frames 1187, skipped resets 13
PASSED
```

逐行读：

- `torso_pos_w`：躯干位置误差，验证 MJCF 与 USD 的运动学一致，要求 ≤ 1 mm。
- 中间七行：单帧观测各项的最大误差，要求 ≤ 1e-4（扫描除外）。
- `height_scan` 的最大误差可以很大（上例 0.21 m），因为台阶边缘的射线本来就允许相差一级台阶。扫描按每条射线分别判定：允许误差 = 2 mm + 命中点周围 ±1 个栅格内的地面起伏（relief）。`scan err-relief p99.9` 是"误差减去允许起伏"的 99.9 分位，要求 ≤ 2 mm；`max` 是最大值，只作参考（就是上节说的细棱）。`scan median` 是所有射线误差的中位数，要求 ≤ 2 mm。
- 逐块地形的"误差减起伏"99.9 分位，帮助定位问题出在哪种地形上。
- 最后一行：落在边缘附近（起伏超过 5 mm）的射线占比、参与比较的帧数，以及跳过的重置帧数。回合重置的那一帧，Isaac 记录的扫描还是重置前的读数，不能拿来比较。

扫描的顺序、偏航方向、左右镜像或偏移量有错时，平坦处的射线也会出错，"误差减起伏"会远大于 2 mm，不会被容差掩盖。未通过时退出码为 1。

## 5. 运行策略：`run`

```bash
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported \
    [--scene course|flat|step] [--tile <名称或序号>] [--mode record|viser|viewer] \
    [--commands <命令表.yaml>] [--output <目录>] [--port 8090]
```

**场景**（`--scene`）：

- `course`（默认）：试验场的一块地形，由 `--tile` 选择，可以写名称（`pyramid_stairs`、`pyramid_stairs_inv`、`boxes`、`random_rough`、`hf_pyramid_slope`、`hf_pyramid_slope_inv`）或序号 0–5，默认 0。只加载选中的这一块（以及左右各 1 m 的邻块）：高度场的渲染时间与采样点数成正比，整条试验场渲染一帧约 0.1 s。机器人出生在地形块 −x 边缘内 0.5 m、朝 +x，向前走会穿过整块。
- `flat`：平地。
- `step`：一块 2 m × 1 m、高 0.1 m 的台阶在机器人左侧，机器人从它右边 0.5 m 外平行走过。扫描如果左右颠倒，策略会以为台阶在右脚下，走偏或绊倒。

三种运行方式共用同一个场景和控制循环，只是显示和输入不同。机器人摔倒（基座离地低于 0.4 m 或倾角超过 0.8 rad）后，`viser` 和 `viewer` 会自动复位；`record` 在摔倒后再录 1 s 结束。

### 5.1 录制（默认，适合 SSH 服务器）

```bash
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported --tile pyramid_stairs
```

按命令表运行，离屏渲染 640×480、50 fps 的视频，跟随机器人的相机。没有图形显示时（`DISPLAY` 未设置）本包在导入时把 `MUJOCO_GL` 设为 `egl`，用 GPU 离屏渲染；多卡机器可以在命令前加 `CUDA_VISIBLE_DEVICES=<卡号>`。首次创建 EGL 上下文在本机约需 15 s，之后每帧约 20 ms。

输出写到 `<run>/sim2sim/<场景>_<时间>/`（或 `--output` 指定的目录）：

- `video.mp4`：视频。
- `log.csv`：每个控制周期一行：`time`、命令 `cmd_vx/cmd_vy/cmd_wz`、基座系实际速度 `vx/vy/wz`、基座离脚下地面高度 `base_height`、是否摔倒 `fallen`。
- `summary.json`：`tile`（地形块）、`fall_time`（首次摔倒时刻，没摔为 `null`）、`segments`（每段命令的 `command`、参与统计的步数 `steps`、vx/vy/wz 的平均绝对跟踪误差 `mean_abs_error`，只统计摔倒前的步）。

**命令表**是一个 YAML 列表，每段写持续时间和速度，没写的分量为 0：

```yaml
- {duration: 3, vx: 0.0}     # 站立 3 s
- {duration: 8, vx: 0.5}     # 前进 0.5 m/s
- {duration: 5, wz: 0.1}     # 原地左转 0.1 rad/s
```

单位：vx、vy 为 m/s（基座坐标系，前、左为正），wz 为 rad/s（左转为正）。取值超出 `deploy.yaml` 的 `command_ranges`（训练中实际采样到的命令范围；wz 只有 ±0.1 rad/s）会直接报错，因为超出训练范围的命令测不出有意义的结果。默认命令表 [commands/default.yaml](../commands/default.yaml) 共 120 s，录出约 2 分钟的视频：站立、0.3/0.5/0.8 m/s 前进、0.3/0.5 m/s 后退、原地左右转、左右横移。机器人只在一块 8 m 的地形上活动，每次前进不超过约 6 m 就后退回来，所以整段不会走出这块地形；`tests/test_commands.py` 检查按命令积分的位置始终在地形块内。Isaac 侧的 `evaluate_course.py` 默认也用这份命令表，两边结果可以逐段对比。

### 5.2 浏览器交互（SSH + Viser）

```bash
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported --mode viser --port 8090
```

服务器上启动一个 Viser 网页服务，每两个控制周期推一帧渲染画面到网页（25 fps），按实时速度运行。在**本地电脑**建立 SSH 隧道并保持开启：

```bash
ssh -N -L 8090:127.0.0.1:8090 -p <SSH端口> <用户名>@<服务器地址>
```

浏览器打开 <http://127.0.0.1:8090>。右侧面板有：vx、vy、wz 三个滑块（范围取训练命令上限）、"停止"（滑块归零）、"重置"（回到出生点）、"地形"下拉框（换一块试验场地形，会重建模型）。在服务器终端按 Ctrl+C 退出，网页服务随之关闭。

### 5.3 桌面窗口（有图形显示时）

```bash
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim run --exported <run>/exported --mode viewer
```

在有桌面的机器上（本机或远程桌面里的终端）打开 MuJoCo 自带的交互窗口，可以用鼠标旋转视角。键盘：↑/↓ 把 vx 加减 0.1 m/s，←/→ 把 wz 加减 0.1 rad/s（← 为左转），空格清零，R 复位。没有图形显示时会提示改用 `record` 或 `viser`。

## 6. 摔倒率：`evaluate`

单次录制只能说明"这一次摔没摔"，比较两个仿真器要看摔倒率。先在 Isaac 里做重复试验，再在 MuJoCo 里原样重放：

```bash
R=projects/robot_learning/logs/rsl_rl/g1_velocity_rough/<run>
projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/evaluate_course.py \
  --checkpoint $R/model_N.pt --viz none          # 默认每块地形 30 次，GPU 上同时跑，约 9 分钟
projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim evaluate \
  --exported $R/exported --isaac $R/isaac_course/<时间>   # 多进程，64 核约 3 分钟
```

Isaac 侧每块地形同时放 `--trials` 个机器人：第 0 个在边缘出生点（与 `run` 相同），其余在它前后 ±0.25 m、左右 ±1 m 内随机，命令表、摩擦、摔倒判据与 `run` 相同。结果写到 `isaac_course/<时间>/`：`trials.csv` 每次试验一行（出生点、摔倒时间与所在命令段、各类命令的跟踪误差），`summary.json` 按地形汇总，`course.npz` 是这次 Isaac 实际用的地形（`random_rough` 每次启动都不同）。

`evaluate` 读这三样东西，用同一地形、同一批出生点在 MuJoCo 里逐个重放，结果写到 `<run>/sim2sim/evaluate_<时间>/`，并打印两边每块地形的摔倒数对照。两边都只在摔倒前统计跟踪误差。

## 7. 读结果

先跑 `check`。它不通过时，`run` 的结果没有意义：策略在一个和训练不同的世界里行动。

`check` 通过后，录制 `flat`、`step` 和六块试验场地形，对比 `summary.json`：

- `flat` 和 `step` 的跟踪误差应当接近，`step` 上 vy、wz 的误差不应明显偏大（偏大说明策略对单侧台阶反应异常）。
- 各块试验场地形是否摔倒、在哪段命令摔倒，与 Isaac 中同难度地形上的表现比较。平地正常、一上台阶或凸起就失稳，先查第 2 节的碰撞形状。其余差别主要来自接触模型和执行器实现，这正是 sim2sim 要暴露的差异；要下结论，先用第 6 节的 `evaluate` 比摔倒率，单次录制只作参考。

短训练得到的策略不会走路，摔倒是正常的；用它只能验证整条链路能跑通。
