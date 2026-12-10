# 设计：robot_learning 粗糙地形速度任务 + mujoco_sim2sim 验证工程

日期：2026-12-10　状态：待用户审阅

## 1. 意图

用户在学习人形机器人运动控制，想在本工作区（Isaac Lab v3.0.0）上**第一次完整做一遍**"G1 29DoF 带地形感知的粗糙地形行走"：训练出能在台阶、斜坡、随机起伏上按速度命令行走的策略，并在 MuJoCo 4.x 中做 sim2sim，确认策略上台阶时仍然受控。

产出既是能跑的工程，也是学习材料：实现思路、原理、训练、演示、sim2sim 都要写成可读的文档。用户本人在我验证通过后启动正式训练，训练结束后按文档自行做演示和 sim2sim。

功能要求来自课程作业《实践2：宇树G1粗糙地形行走策略》，但本实现以自学为主，不需要兼容作业的文件布局和任务 ID。

## 2. 目标、非目标、反目标

**目标**
- 新训练工程 `projects/robot_learning`：注册任务 `RobotLearning-Velocity-Rough-G1`，可训练、可 play、可导出。
- 新验证工程 `projects/mujoco_sim2sim`：MuJoCo 4.1 下加载导出的策略，在粗糙地形上运行；默认在无桌面服务器上工作。
- 两个工程之间只通过"导出的策略 + 部署配置"衔接。
- 每个工程有 README 和 `docs/`，覆盖原理、训练、演示、sim2sim 和录制。

**非目标（本次不做）**
- 模仿学习任务、其他机器人、真机部署：目录和接口为它们留出位置，但不写任何代码。
- 作为 `topics/` 下的新专题教程。
- 修改 `projects/g1_locomotion`（它是第一个专题的封存样板）。

**反目标（技术上能跑但算失败）**
- sim2sim 平地正常、上台阶就跑偏：扫描点顺序、坐标系、偏移量在两边不一致。
- 扫描顺序靠"翻转 Y"这类手动开关对出来，而不是由同一规则生成并经过对照验证。
- 新代码照搬样板工程逐行的教学注释，或为官方 CLI 已能完成的事写转发包装。
- 文档里写"之前老工程有什么错"：文档按第一次做这个任务来写。

## 3. 约束

- Isaac Lab 子模块固定 `v3.0.0`，API 以本地源码为准；训练依赖、版本由 Isaac Lab 锁定（Python 3.12、Isaac Sim 6.2、PyTorch 2.11、RSL-RL 5.5.1）。
- 一个工程一个 uv 环境。Isaac Lab 的 `override-dependencies` 把 `mujoco` 锁在 `~=3.12`，所以 MuJoCo 4.1（PyPI 最新为 4.1.0）**只能装在 `mujoco_sim2sim` 自己的环境里**，该环境不装 Isaac Lab。
- 服务器无桌面，8×RTX 3090；GPU 任务前看 `nvidia-smi`，记录所用设备。
- 平地部分（执行器、动作缩放、基础奖励、命令、事件）的数值语义以宇树 `unitree_rl_lab` 为基准；粗糙地形部分以作业要求为准。
- `robot_learning` 源码完全独立，不依赖 `g1_locomotion`（用户担心后者今后变动）；G1 USD 资产（28 MB）复制一份，来源仍记为同一 Hugging Face 提交并附哈希清单。
- 训练日志、权重、视频、导出文件不入 Git。

## 4. 考虑过的做法（用户已选定）

**工程放在哪里**
- A. 把粗糙任务加进 `g1_locomotion`：复用最直接，但会改动教程逐行引用的样板代码，且放不下 MuJoCo 4。未选。
- B. 新建工程，依赖 `g1_locomotion` 只写差异：代码最少，但用户不希望依赖可能变动的样板。**用户选 B，但要求源码独立**：结果是新工程自带全部源码，按粗糙任务重写精简版本。
- C. 完全照搬样板工程：重复上千行和教学注释。未选。

**命名**：按"角色"而非"任务"或"机器人"命名，任务和机器人放在工程内部。
- `rl_lab`：会把非 RL 的模仿学习（行为克隆、扩散策略）排除在外，未选。
- `g1_lab` / `g1_mujoco`：加其他机器人时不合适，未选。
- `robot_lab`：与社区知名开源项目同名，未选。
- **选定 `robot_learning` + `mujoco_sim2sim`**；任务 ID 仿官方 `Isaac-Velocity-Rough-G1-v0`，末段写机器人。

**sim2sim 的扫描实现**
- 课程 raycaster 插件：要额外编译 `.so`，且插件和 Python 端 MuJoCo 版本必须一致。未选。
- **选定 MuJoCo 自带 `mj_multiRay`**，在 Python 里按 Isaac Lab 同一规则生成射线网格。

## 5. 已定的设计

### 5.1 `projects/robot_learning`（Isaac Lab 训练）

沿用官方 External 布局、`src` 布局、entry points 注册（与 `g1_locomotion` 同一机制）。结构（文件拆分细节留给实现者）：

```text
projects/robot_learning/
├── pyproject.toml / uv.lock        # 依赖 isaaclab-dev[isaacsim,rsl-rl,viser,video]，相对路径指向 ../../IsaacLab
├── src/robot_learning/
│   ├── assets/g1/                  # G1_CFG + USD 数据 + 来源说明/manifest
│   └── tasks/velocity/
│       ├── mdp/                    # 只放官方没有的函数
│       └── config/g1_rough/        # 场景、观测、奖励、终止、事件、命令、课程、动作、PPO
├── scripts/                        # train/play 入口、导出部署配置、扫描对照数据、导出地形
├── tests/                          # unittest，不启动仿真
└── docs/
```

以后加任务：`tasks/<任务>/config/<机器人>_<变体>/`；加机器人：`assets/<机器人>/`。

**仿真节奏**：`sim.dt=0.005`，`decimation=4`（策略 50 Hz）。

**地形**：`TerrainImporterCfg(terrain_type="generator", terrain_generator=ROUGH_TERRAINS_CFG, max_init_terrain_level=ROUGH_TERRAINS_CFG.num_rows - 1, collision_group=-1)`。`ROUGH_TERRAINS_CFG`（`isaaclab.terrains.config.rough`）含金字塔台阶/倒台阶、随机方块、随机起伏、正/倒斜坡，10 行难度 × 20 列。保留地形课程 `terrain_levels_vel` 和命令课程 `lin_vel_cmd_levels`。

**高度扫描器**：挂在 `{ENV_REGEX_NS}/Robot/torso_link`，偏移 `(0, 0, 20)`，`ray_alignment="yaw"`，`GridPatternCfg(resolution=0.1, size=[1.6, 1.0])`（17×11=187 条射线），`mesh_prim_paths=["/World/ground"]`，`update_period=0.02`。

**观测**
- policy：`base_ang_vel`(3)、`projected_gravity`(3)、`velocity_commands`(3)、`joint_pos_rel`(29)、`joint_vel_rel`(29)、`last_action`(29)、`height_scan`(187)。单帧 283，`history_length=5`、`history_order="term"`，共 1415 维。缩放和噪声沿用平地任务；`height_scan` 的 `clip=(-1.0, 5.0)`，`offset=0.5`。
- critic：在 policy 各项基础上多 `base_lin_vel`(3)，不加噪声。
- `height_scan` 包一层本地函数：先 `nan_to_num(nan=0, posinf=5, neginf=-1)`，再交给 `clip`（`clip` 不能消除 NaN）。

**动作**：29 关节位置控制，`scale=0.25`，`use_default_offset=True`。

**奖励**：以平地宇树奖励集为起点（速度跟踪、存活、垂直速度、角速度、关节速度/加速度、动作变化、关节限位、功率、关节偏差、姿态、步态接触、脚滑、摆腿离地、非期望接触），改动：
- `base_height_l2` 传 `sensor_cfg=height_scanner`，变成相对地面高度（目标 0.78 m）。v3.0.0 的官方实现已经剔除未命中射线（`inf`）并在全部未命中时回退，不另写。
- 摆腿离地高度改为"脚高减脚下地面高度"：用扫描命中点中离脚 `(x, y)` 最近的有效点作为地面高度，过滤非有限值。
- 新增 `feet_air_time_positive_biped`（官方 `isaaclab_tasks` 速度任务 mdp 中），`weight=0.5`，`threshold=0.5`，传感器限定脚踝滚转连杆。
- 其他权重的调整由实现者在短训练中检查，改动和理由写进文档。

**终止**：保留 `time_out`、`bad_orientation`。去掉世界系绝对高度终止。新增本地实现 `illegal_reset_contact`：躯干接触力超过 1.0 N 的累计步数 ≥5，且回合长度 ≥5 步时终止，`time_out=False`，重置时清零计数。

**PPO**：沿用平地的 RSL-RL 配置（每轮每副本 24 步），实验名 `g1_velocity_rough`，默认 `max_iterations=15000`。

**平地部分数值的来源**：`g1_locomotion` 只作为数值参考阅读（执行器、动作、命令、事件、平地奖励权重），不导入、不复制其注释。

**play 模式**（我的决定）：与平地一样缩小地图、减少副本，地形从最高难度行起放；打开扫描器 `debug_vis`，便于在 Viser 里看命中点。

**入口**：`scripts/train.sh|play.sh` → `train.py|play.py`（chdir 到工程根）→ 官方 `run_train_cli`/`run_play_cli`，与 `g1_locomotion` 一致。默认 4096 副本、`--viz none`；play 默认 Viser，官方 `--video` 录制，导出 `exported/policy.onnx`。

### 5.2 部署配置：两个工程之间的约定

训练工程的导出脚本在 run 目录 `exported/` 下写 `deploy.yaml`，与 `policy.onnx` 放在一起。`mujoco_sim2sim` 只读这两个文件，不读 Isaac 的配置快照。内容至少包括：

- 机器人名、策略关节顺序（按名称）、默认关节角、动作缩放和偏移
- 每个关节的 Kp、Kd、力矩上限、电枢惯量
- 物理步长、控制周期
- **按名称列出的观测项**：每项的维度、缩放、裁剪、历史长度和排列方式。这样以后的任务只需新增观测项名称，sim2sim 按名称实现读取函数
- 高度扫描参数：挂载连杆、偏移、对齐方式、网格尺寸、分辨率、`ordering`、`offset`、裁剪范围
- 命令范围

实现者决定该脚本是从 `params/` 快照还是从配置类生成，但必须不需要启动仿真即可运行，并有测试锁定字段。

### 5.3 `projects/mujoco_sim2sim`（MuJoCo 4.1 验证）

独立 uv 环境：`mujoco~=4.1`、`onnxruntime`（CPU 推理，不装 torch）、`numpy`、`pyyaml`、`viser`、视频编码库。

```text
projects/mujoco_sim2sim/
├── src/mujoco_sim2sim/
│   ├── robots/g1/       # 官方 G1 29DoF MJCF + 网格 + 来源说明；关节名映射
│   ├── scan.py          # 按 Isaac GridPattern 规则生成射线，mj_multiRay 求交
│   ├── observations.py  # 按 deploy.yaml 的观测项名称组装、历史、缩放、裁剪
│   ├── control.py       # 50 Hz 推理 + 物理步内 PD 力矩
│   ├── scenes/          # 场景生成：导出的 Isaac 地形、单侧台阶测试场景、平地
│   └── 三种运行方式      # 录制（默认）/ 浏览器交互 / 桌面窗口
├── tests/
└── docs/
```

**机器人模型**：使用宇树官方、来源可查的 G1 29DoF MJCF（与 USD 同源的模型库，或宇树官方 MuJoCo 仓库），记录来源和哈希。关节阻尼、摩擦损耗按 Isaac 资产配置对齐（Isaac 侧为隐式 PD，无额外阻尼和摩擦），电枢惯量从 `deploy.yaml` 读取。

**控制**：MuJoCo 物理步长与训练一致（0.005 s），每 4 步推理一次。每个物理步算 `τ = Kp(q* − q) − Kd·q̇` 并按力矩上限裁剪。如果 0.005 s 下接触不稳，实现者可以缩小步长、按比例增加每次推理之间的步数，并在文档说明。

**高度扫描**：射线网格按 Isaac Lab `grid_pattern` 的同一规则生成：`torch.meshgrid` 的索引方式由 `ordering` 决定。射线起点为躯干位置加偏移，只随偏航旋转，方向世界系向下，只与地形几何求交（排除机器人自身）。输出 `z_sensor − z_hit − offset`，未命中值的处理与训练侧相同。

**地形**：
1. 用 `ROUGH_TERRAINS_CFG` 和固定种子在训练工程中生成地形网格（`TerrainGenerator.terrain_mesh`，trimesh），导出为 MuJoCo 可加载的网格文件。这样 sim2sim 与 Isaac 用同一张地形，区别只剩物理引擎。
2. 单侧台阶测试场景：只在机器人一侧放台阶，用来确认扫描的左右方向正确。
3. 平地场景。

**运行方式**
- 录制（默认，适合 SSH）：按 YAML 命令序列（前进、转向、上下台阶）离屏渲染（EGL），输出 MP4 和每步日志（命令、实际速度、基座高度、是否摔倒）。
- 浏览器交互：Viser 显示，网页上用按钮或滑块控制速度命令，配合 SSH 隧道使用。
- 桌面窗口：`mujoco.viewer` 加键盘控制（方向键前后和转向、空格停止、R 重置），在有桌面的机器上用。

三种方式共用同一个场景和控制循环，只是显示方式不同。

### 5.4 验证（我做完后交给用户）

1. 两个工程的单元测试（不启动仿真）：任务注册、观测维度 283/1415、扫描网格 187 点及顺序、`deploy.yaml` 字段、`illegal_reset_contact` 计数逻辑、扫描函数的 NaN 防护。
2. 冒烟训练：32 副本、3 轮，确认管线可跑。
3. 短训练：4096 副本、几百轮，确认奖励和课程曲线朝正确方向变化、没有大面积非法接触重置或 NaN。这只证明能学，不证明效果。
4. **扫描与观测对照**：训练工程的脚本在 Isaac 里用固定种子记录若干步的地形网格、基座位姿、关节状态、扫描值和完整 policy 观测，保存为 npz。`mujoco_sim2sim` 的测试在同一地形、同一状态下重算扫描和观测，要求逐元素一致（扫描误差 ≤1e-3 m 量级，具体容差由实现者定并写进文档）。
5. 单侧台阶测试：扫描读数出现在正确的一侧。
6. 用短训练的检查点跑一遍 sim2sim 三种运行方式，确认能启动、能录制；启动的服务测完就停。
7. 用户启动正式训练（4096 副本、15000 轮，指定空闲 GPU）；之后按文档做 play、导出、sim2sim。

### 5.5 文档

- `projects/robot_learning/README.md`、`docs/粗糙地形任务设计.md`、`docs/训练与演示.md`
  - 任务设计讲原理：为什么需要地形感知；扫描器怎么工作，包括坐标系、偏移量、187 点的顺序；观测维度怎么算；每项奖励和终止为什么这样改；地形课程怎么推进
- `projects/mujoco_sim2sim/README.md`、`docs/sim2sim原理与使用.md`
  - 讲两个仿真器有哪些地方必须一致：控制时序、PD、执行器参数、观测顺序、扫描顺序；以及对照检查的方法和三种运行方式
- 所有命令以工作区根目录为准，可直接复制；GPU 选择、SSH 隧道、录制位置都写清楚
- 写作风格按 `topics/专题编写规范.md` 的讲授方式（先概念与作用，再字段与取舍），但不是专题教程；不写老工程的问题
- 更新工作区根目录的 README 和 CLAUDE.md，加入两个新工程

### 5.6 我替用户做的决定（用户可改）

- 任务 ID `RobotLearning-Velocity-Rough-G1`，实验名 `g1_velocity_rough`。
- 正式训练默认 15000 轮（作业给的量级；平地任务是 50000 轮）。
- 文档放各工程 `docs/`，不作为专题教程。
- sim2sim 默认录制方式，另支持浏览器交互和桌面窗口。
- 策略推理用 ONNX Runtime，sim2sim 环境不装 PyTorch。

## 6. 留给实现者的决定

- 配置文件拆分粒度，CLI 参数名，测试组织方式。
- 平地以外的奖励权重微调（必须记录到文档）。
- `deploy.yaml` 的生成来源（快照或配置类）和具体字段名。
- MuJoCo 地形用网格还是高度场（前提是与 Isaac 几何一致），扫描对照的具体容差。
- MJCF 的具体来源仓库（必须官方、可查、记录哈希）。
- Viser 交互界面的具体控件形式。
