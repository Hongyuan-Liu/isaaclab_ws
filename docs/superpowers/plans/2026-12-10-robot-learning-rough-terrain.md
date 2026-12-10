# robot_learning 粗糙地形任务 + mujoco_sim2sim 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Isaac Lab v3.0.0 上新建 G1 粗糙地形感知行走任务 `RobotLearning-Velocity-Rough-G1`，并在独立的 MuJoCo 4.1 工程中加载导出策略做 sim2sim，扫描与观测经逐元素对照验证。

**Architecture:** `projects/robot_learning`（Isaac Lab 环境）负责训练、play、导出 `deploy.yaml` 和对照数据；`projects/mujoco_sim2sim`（只装 MuJoCo 4.1 + ONNX Runtime）只读 run 目录 `exported/` 下的 `policy.onnx`、`deploy.yaml`、`course.npz`、`reference.npz`。关节顺序用 `ArticulationCfg.joint_ordering` 固定为 SDK/MJCF 顺序；扫描射线坐标由 Isaac 的 `grid_pattern` 计算后写进 `deploy.yaml`，sim2sim 不自行生成网格。

**Tech Stack:** Isaac Lab 3.0.0、Isaac Sim 6.2、RSL-RL 5.5.1、PyTorch 2.11、uv；MuJoCo 4.1（`MjSpec`、`mj_multiRay`、hfield、EGL 离屏渲染）、onnxruntime、viser、imageio[ffmpeg]、PyYAML、numpy。

**Spec:** `docs/superpowers/specs/2026-12-10-robot-learning-rough-terrain-design.md`

## Global Constraints

- 所有命令从工作区根目录执行；Isaac 侧用 `projects/robot_learning/.venv/bin/python`，MuJoCo 侧用 `projects/mujoco_sim2sim/.venv/bin/python`。不使用 `uv pip install`，加依赖用 `uv add`。
- `IsaacLab/` 子模块固定 v3.0.0，不升级；`projects/g1_locomotion` 一行不改，不被导入。
- 任务 ID `RobotLearning-Velocity-Rough-G1`；实验名 `g1_velocity_rough`；正式训练默认 `--num_envs 4096 --max_iterations 15000 --viz none`。
- 仿真节奏 `sim.dt=0.005`、`decimation=4`；动作 29 维关节位置，`scale=0.25`，`use_default_offset=True`。
- 扫描器：`torso_link`，偏移 `(0,0,20)`，`ray_alignment="yaw"`，`GridPatternCfg(resolution=0.1, size=[1.6,1.0])`（187 点），`mesh_prim_paths=["/World/ground"]`，`update_period=0.02`；观测 `offset=0.5`、`clip=(-1.0, 5.0)`。
- policy 单帧 283 维，`history_length=5`、`history_order="term"`，共 1415 维；critic 多 `base_lin_vel`。
- MuJoCo 依赖 `mujoco~=4.1`；sim2sim 环境不装 torch、不装 Isaac Lab。
- 新代码注释简洁（文件头一行说明职责，非显然处一句话），讲解写进 `docs/`；文档不提及旧工程问题。
- GPU 任务前 `nvidia-smi`，用 `CUDA_VISIBLE_DEVICES=<空闲卡>`，在提交说明或文档中记录所用卡；测试启动的 viser 等服务测完即停。
- 训练日志、权重、视频、导出文件不提交（`logs/` 已被忽略）。每个任务结束提交一次，提交说明为中文，结尾带 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。

## Review Focus

1. **射线未命中**（机器人靠近 hfield/地形边界）：Isaac 返回 `inf` 命中高度 → 扫描值 `-inf` → 防护后为 `-1.0`；MuJoCo 端 `mj_multiRay` 返回 `-1` 距离时必须给出同样的 `-1.0`。测试见 Task 2（Isaac 侧）与 Task 7（MuJoCo 侧）。
2. **四元数约定**：Isaac v3 为 `xyzw`，MuJoCo 为 `wxyz`。对照数据与 sim2sim 设状态时必须转换。测试见 Task 9（带非零偏航的对照记录）与 Task 7（`quat_xyzw_to_wxyz`）。
3. **机身倾斜时扫描范围不能跟着倾斜**：只随偏航旋转。测试见 Task 7 `test_pitch_does_not_tilt_footprint`。
4. **代码改了以后才导出**：`deploy.yaml` 依据当前配置类生成，必须与 run 的 `params/env.yaml` 中观测项名称、历史长度、扫描参数一致，否则报错。测试见 Task 4 `test_snapshot_mismatch_raises`。
5. **策略输入维度与部署配置不符**：sim2sim 加载时立刻报错并给出两个维度。测试见 Task 8 `test_policy_dim_mismatch_raises`。

---

## 文件结构

```text
projects/robot_learning/
├── pyproject.toml, uv.lock, README.md, LICENSE, .gitignore
├── scripts/train.sh, train.py, play.sh, play.py
├── scripts/export_deploy.py        # 不启动仿真：写 exported/deploy.yaml
├── scripts/record_reference.py     # 启动仿真：写 exported/course.npz、reference.npz
├── src/robot_learning/
│   ├── __init__.py
│   ├── assets/__init__.py
│   ├── assets/g1/__init__.py       # G1_CFG、JOINT_NAMES、FEET_NAMES
│   ├── assets/g1/data/g1_29dof/    # 从 g1_locomotion 复制的 USD、manifest.json、来源说明.md、UPSTREAM_README.md
│   ├── deploy.py                   # 由配置生成部署字典；与快照核对
│   ├── course.py                   # sim2sim 试验场地形配置与 hfield 栅格化
│   └── tasks/
│       ├── __init__.py             # 导入 velocity 子包触发注册
│       └── velocity/
│           ├── __init__.py
│           ├── mdp/__init__.py, observations.py, rewards.py, terminations.py, curricula.py
│           └── config/__init__.py
│               └── g1_rough/__init__.py (TASK_ID + gym.register), env_cfg.py, scene_cfg.py,
│                   observations_cfg.py, rewards_cfg.py, terminations_cfg.py, agents/rsl_rl_ppo_cfg.py
├── tests/test_assets.py, test_mdp.py, test_task_cfg.py, test_deploy.py, test_course.py
└── docs/粗糙地形任务设计.md, 训练与演示.md

projects/mujoco_sim2sim/
├── pyproject.toml, uv.lock, README.md, LICENSE, .gitignore
├── src/mujoco_sim2sim/
│   ├── __init__.py
│   ├── deploy.py          # 读取 deploy.yaml → DeployConfig
│   ├── robots/__init__.py # robot_xml(name)
│   ├── robots/g1/         # g1_29dof_rev_1_0.xml、meshes/（仅引用到的）、来源说明.md、manifest.json
│   ├── scene.py           # MjSpec 组装：机器人 + flat/course/step 地形
│   ├── scan.py            # 高度扫描（mj_multiRay）
│   ├── observations.py    # 按观测项名称读取、历史缓冲
│   ├── policy.py          # ONNX 推理
│   ├── sim.py             # Sim2Sim：重置、50 Hz 推理、PD 力矩
│   ├── check.py           # 与 reference.npz 逐元素对照
│   ├── commands.py        # 命令序列 YAML
│   ├── modes/record.py, viser_app.py, viewer_app.py
│   └── cli.py             # mujoco-sim2sim {run,check}
├── commands/default.yaml
├── tests/data/deploy_sample.yaml, tiny_policy.onnx
├── tests/test_deploy.py, test_robot.py, test_scan.py, test_scene.py, test_observations.py, test_sim.py, test_commands.py
└── docs/sim2sim原理与使用.md
```

---

### Task 1: robot_learning 工程骨架与 G1 资产

**Files:**
- Create: `projects/robot_learning/pyproject.toml`、`uv.lock`（由 `uv sync` 生成）、`LICENSE`（复制 g1_locomotion 的）、`.gitignore`（同 g1_locomotion）、`src/robot_learning/__init__.py`、`src/robot_learning/assets/__init__.py`、`src/robot_learning/assets/g1/__init__.py`、`src/robot_learning/assets/g1/data/g1_29dof/**`
- Test: `projects/robot_learning/tests/test_assets.py`

**Interfaces:**
- Produces: `robot_learning.assets.g1` 中的 `JOINT_NAMES: list[str]`（29 个，左腿 6、右腿 6、腰 3、左臂 7、右臂 7，与 MJCF/SDK 顺序一致）、`FEET_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]`、`MODEL_PATH: Path`、`G1_CFG: ArticulationCfg`。

- [ ] **Step 1: 建 pyproject**：以 `projects/g1_locomotion/pyproject.toml` 为模板，`name="robot_learning"`，`[tool.uv.build-backend] module-name="robot_learning"`，entry point `[project.entry-points."isaaclab.tasks"] robot_learning = "robot_learning.tasks"`，ruff isort `known-first-party=["robot_learning"]`；其余（依赖、sources、indexes、overrides、ruff/pyright/pytest/codespell 配置）原样保留。
- [ ] **Step 2: 复制资产数据**：`cp -r projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof projects/robot_learning/src/robot_learning/assets/g1/data/`，然后 `sha256sum` 校验与 `manifest.json` 一致。
- [ ] **Step 3: 写失败测试** `tests/test_assets.py`：

```python
class AssetTests(unittest.TestCase):
    def test_joint_order_is_sdk_order(self):
        self.assertEqual(len(JOINT_NAMES), 29)
        self.assertEqual(JOINT_NAMES[:6], ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
                                           "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint"])
        self.assertEqual(JOINT_NAMES[12:15], ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"])
        self.assertEqual(JOINT_NAMES[-1], "right_wrist_yaw_joint")
        self.assertEqual(list(G1_CFG.joint_ordering), JOINT_NAMES)

    def test_model_file_exists(self):
        self.assertTrue(MODEL_PATH.is_file())
```

- [ ] **Step 4: 同步环境并确认测试失败**：`uv sync --project projects/robot_learning`，然后 `projects/robot_learning/.venv/bin/python -m unittest discover -s projects/robot_learning/tests -p test_assets.py`，预期 ImportError。
- [ ] **Step 5: 实现 `assets/g1/__init__.py`**：数值与 `g1_locomotion/assets/g1.py` 完全一致（spawn 刚体/关节求解器属性、`soft_joint_pos_limit_factor=0.9`、初态 `pos=(0,0,0.8)`、`rot=(0,0,0,1)`、默认关节角、四组 `ImplicitActuatorCfg` 的 effort/velocity/stiffness/damping/armature），只增加 `joint_ordering=JOINT_NAMES`；注释精简。
- [ ] **Step 6: 运行测试通过**，同上命令，预期 OK。
- [ ] **Step 7: 提交**：`git add projects/robot_learning && git commit`（说明：robot_learning 工程骨架与 G1 资产）。

---

### Task 2: 任务专用 MDP 函数

**Files:**
- Create: `src/robot_learning/tasks/__init__.py`（暂为空，Task 3 再导入）、`tasks/velocity/__init__.py`、`tasks/velocity/mdp/{__init__,observations,rewards,terminations,curricula}.py`
- Test: `projects/robot_learning/tests/test_mdp.py`

**Interfaces:**
- Produces（均在 `robot_learning.tasks.velocity.mdp` 导出）:
  - `safe_height_scan(env, sensor_cfg: SceneEntityCfg, offset: float = 0.5) -> Tensor (N, R)`：官方 `mdp.height_scan` 结果经 `torch.nan_to_num(nan=0.0, posinf=5.0, neginf=-1.0)`。
  - `ground_height_below(hits_w: Tensor (N,R,3), query_xy: Tensor (N,K,2)) -> Tensor (N,K)`：每个查询点取水平距离最近的**有限**命中点的 z；某环境全部不可用时返回 0。
  - `swing_clearance(env, asset_cfg, target_height, std, tanh_mult, sensor_cfg: SceneEntityCfg | None = None) -> Tensor (N,)`：`sensor_cfg` 给出时脚高减 `ground_height_below`，否则用世界高度；公式同宇树（`exp(-Σ (h - target)² · tanh(tanh_mult·v_xy) / std)`）。
  - `gait_contact(env, sensor_cfg, command_name, period, offsets, stance_ratio) -> Tensor (N,)`、`joint_power(env, asset_cfg) -> Tensor (N,)`：语义同 g1_locomotion。
  - `class illegal_reset_contact(ManagerTermBase)`：`__call__(env, sensor_cfg, threshold: float, episode_length_threshold: int) -> BoolTensor (N,)`；`reset(env_ids)` 清零计数。
  - `lin_vel_cmd_levels(env, env_ids, command_name, reward_name, threshold, increment) -> Tensor`：语义同 g1_locomotion。

- [ ] **Step 1: 写失败测试**（用 `types.SimpleNamespace` 伪造 env/传感器；v3 数据字段带 `.torch` 属性，伪造时用 `SimpleNamespace(torch=tensor)`）：

```python
def test_safe_height_scan_handles_miss_and_nan(self):
    # 躯干 z=1.0；命中 z 依次为 0.0、inf（未命中）、nan
    env = fake_scan_env(pos_z=1.0, hits_z=[0.0, float("inf"), float("nan")])
    out = safe_height_scan(env, SceneEntityCfg("height_scanner"))
    torch.testing.assert_close(out, torch.tensor([[0.5, -1.0, 0.0]]))

def test_ground_height_below_picks_nearest_finite_hit(self):
    hits = torch.tensor([[[0.0, 0.0, 0.10], [0.1, 0.0, float("inf")], [1.0, 0.0, 0.30]]])
    q = torch.tensor([[[0.09, 0.0], [0.9, 0.0]]])
    torch.testing.assert_close(ground_height_below(hits, q), torch.tensor([[0.10, 0.30]]))

def test_ground_height_below_all_missing_is_zero(self):
    hits = torch.full((1, 3, 3), float("inf"))
    torch.testing.assert_close(ground_height_below(hits, torch.zeros(1, 2, 2)), torch.zeros(1, 2))

def test_swing_clearance_is_relative_to_ground(self):
    # 双脚世界高 0.3，脚下地面 0.2 → 相对高 0.1 = target，得分 1
    env = fake_clearance_env(foot_z=0.3, ground_z=0.2, foot_speed=1.0)
    out = swing_clearance(env, feet_asset, target_height=0.1, std=0.05, tanh_mult=2.0, sensor_cfg=scanner)
    torch.testing.assert_close(out, torch.ones(1))

def test_illegal_reset_contact_counts_and_resets(self):
    term = illegal_reset_contact(cfg_with(threshold=1.0, episode_length_threshold=5), env)
    for step in range(4):                     # 4 次接触：不终止
        self.assertFalse(term(env_contact(force=10.0, ep_len=step + 1), ...).item())
    self.assertTrue(term(env_contact(force=10.0, ep_len=5), ...).item())   # 第 5 次：终止
    term.reset(None)
    self.assertFalse(term(env_contact(force=10.0, ep_len=6), ...).item())
```

- [ ] **Step 2: 运行确认失败**：`projects/robot_learning/.venv/bin/python -m unittest discover -s projects/robot_learning/tests -p test_mdp.py`，预期 ImportError。
- [ ] **Step 3: 实现上述函数**。`illegal_reset_contact` 的判定：`net_forces_w_history.torch[:, :, body_ids]` 的范数在历史维取最大值后 `> threshold` 视为本步接触，计数 `+=1`；返回 `(count >= episode_length_threshold) & (env.episode_length_buf >= episode_length_threshold)`。`ground_height_below` 用 `torch.cdist` 求水平距离，非有限命中点距离设为 `inf`。
- [ ] **Step 4: 运行测试通过**。
- [ ] **Step 5: 提交**（说明：粗糙地形任务 MDP 函数）。

---

### Task 3: 任务配置、注册与训练/演示入口

**Files:**
- Create: `tasks/velocity/config/__init__.py`、`config/g1_rough/{__init__,env_cfg,scene_cfg,observations_cfg,rewards_cfg,terminations_cfg}.py`、`config/g1_rough/agents/{__init__,rsl_rl_ppo_cfg}.py`、`scripts/{train.sh,train.py,play.sh,play.py}`
- Modify: `src/robot_learning/tasks/__init__.py`（导入 `velocity.config.g1_rough` 触发注册）
- Test: `projects/robot_learning/tests/test_task_cfg.py`

**Interfaces:**
- Consumes: Task 1 资产；Task 2 MDP 函数。
- Produces: `robot_learning.tasks.velocity.config.g1_rough.TASK_ID = "RobotLearning-Velocity-Rough-G1"`；`env_cfg.G1RoughEnvCfg`（含 `play_mode()`）；`agents.rsl_rl_ppo_cfg.G1RoughPPORunnerCfg`；场景名 `terrain`、`robot`、`height_scanner`、`contact_forces`、`light`；policy 观测项名依次 `base_ang_vel, projected_gravity, velocity_commands, joint_pos_rel, joint_vel_rel, last_action, height_scan`；critic 为 `base_lin_vel` + 上述各项。

- [ ] **Step 1: 写失败测试**：

```python
def test_registration(self):
    self.assertEqual(gym.spec(TASK_ID).entry_point, "isaaclab.envs:ManagerBasedRLEnv")

def test_terrain_is_rough_generator(self):
    cfg = G1RoughEnvCfg()
    gen = cfg.scene.terrain.terrain_generator
    self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
    self.assertEqual(set(gen.sub_terrains), set(ROUGH_TERRAINS_CFG.sub_terrains))
    self.assertEqual(cfg.scene.terrain.max_init_terrain_level, ROUGH_TERRAINS_CFG.num_rows - 1)
    self.assertTrue(gen.curriculum)

def test_policy_observation_layout(self):
    p = G1RoughEnvCfg().observations.policy
    self.assertEqual(policy_term_names(p), ["base_ang_vel", "projected_gravity", "velocity_commands",
                                           "joint_pos_rel", "joint_vel_rel", "last_action", "height_scan"])
    self.assertEqual((p.history_length, p.history_order), (5, "term"))
    self.assertEqual(p.height_scan.clip, (-1.0, 5.0))
    self.assertEqual(G1RoughEnvCfg().observations.critic.base_lin_vel.func.__name__, "base_lin_vel")

def test_scanner(self):
    s = G1RoughEnvCfg().scene.height_scanner
    self.assertEqual((s.prim_path, s.offset.pos, s.ray_alignment), ("{ENV_REGEX_NS}/Robot/torso_link", (0.0, 0.0, 20.0), "yaw"))
    self.assertEqual((s.pattern_cfg.resolution, tuple(s.pattern_cfg.size)), (0.1, (1.6, 1.0)))

def test_rewards_and_terminations(self):
    cfg = G1RoughEnvCfg()
    self.assertEqual(cfg.rewards.height.params["sensor_cfg"].name, "height_scanner")
    self.assertEqual(cfg.rewards.clearance.params["sensor_cfg"].name, "height_scanner")
    self.assertEqual((cfg.rewards.feet_air_time.weight, cfg.rewards.feet_air_time.params["threshold"]), (0.5, 0.5))
    self.assertEqual(term_names(cfg.terminations), {"timeout", "tilt", "illegal_contact"})
    self.assertFalse(cfg.terminations.illegal_contact.time_out)

def test_timing(self):
    cfg = G1RoughEnvCfg()
    self.assertEqual((cfg.sim.dt, cfg.decimation), (0.005, 4))
```

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现配置**。取值：
  - `scene_cfg.RoughSceneCfg`：`terrain=TerrainImporterCfg(prim_path="/World/ground", terrain_type="generator", terrain_generator=ROUGH_TERRAINS_CFG, max_init_terrain_level=ROUGH_TERRAINS_CFG.num_rows - 1, collision_group=-1, physics_material=` 与 g1_locomotion 相同 `)`；`robot=replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")`；扫描器按 Global Constraints；`contact_forces` 与灯光同 g1_locomotion。
  - `observations_cfg`：policy/critic 各项缩放与噪声同 g1_locomotion；新增 `height_scan=ObservationTermCfg(func=mdp.safe_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 5.0))`（policy 加 `UniformNoiseCfg(n_min=-0.1, n_max=0.1)`，critic 无噪声）。
  - `rewards_cfg`：g1_locomotion 全部奖励项与权重原样保留；`height` 增加 `sensor_cfg=SceneEntityCfg("height_scanner")`；`clearance` 改用本地 `swing_clearance` 并传 `sensor_cfg`；新增 `feet_air_time=RewardTermCfg(func=feet_air_time_positive_biped, weight=0.5, params={"command_name": "base_velocity", "threshold": 0.5, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_NAMES)})`（函数来自 `isaaclab_tasks.core.velocity.mdp.rewards`）。
  - `terminations_cfg`：`timeout`（`time_out=True`）、`tilt`（`bad_orientation`, `limit_angle=0.8`）、`illegal_contact=TerminationTermCfg(func=mdp.illegal_reset_contact, time_out=False, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0, "episode_length_threshold": 5})`。
  - `env_cfg.G1RoughEnvCfg`：在同一文件内定义 `ActionsCfg`、`CommandsCfg`（含 `limit_ranges`）、`EventsCfg`、`CurriculumCfg`，数值同 g1_locomotion；`__post_init__` 同 g1_locomotion（seed、dt、decimation、episode 20 s、PhysX、Viser、terrain curriculum 开关）。`play_mode()`：`num_envs=32`、地形 `num_rows=5`、`num_cols=6`、命令取 `limit_ranges`、`height_scanner.debug_vis=True`。
  - `agents/rsl_rl_ppo_cfg.G1RoughPPORunnerCfg`：同 g1_locomotion，`experiment_name="g1_velocity_rough"`、`max_iterations=15000`。
  - `g1_rough/__init__.py`：`gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:G1RoughEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg"})`。
  - `scripts/*`：照 g1_locomotion 的四个入口，任务 ID 改为本任务，`train.sh` 默认 `--max_iterations 15000`。
- [ ] **Step 4: 运行测试通过**：`... -m unittest discover -s projects/robot_learning/tests`，全部 OK。
- [ ] **Step 5: 冒烟训练**：先 `nvidia-smi` 选空闲卡，`CUDA_VISIBLE_DEVICES=<卡> bash projects/robot_learning/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke`。预期：正常结束，`projects/robot_learning/logs/rsl_rl/g1_velocity_rough/*_smoke/model_2.pt` 存在，日志无 NaN；`isaaclab list_envs` 列出本任务。
- [ ] **Step 6: 提交**（说明：粗糙地形任务配置、注册与入口；记录冒烟所用 GPU）。

---

### Task 4: 部署配置导出

**Files:**
- Create: `src/robot_learning/deploy.py`、`scripts/export_deploy.py`
- Test: `projects/robot_learning/tests/test_deploy.py`
- Create (fixture，供 Task 6 起使用): `projects/mujoco_sim2sim/tests/data/deploy_sample.yaml`

**Interfaces:**
- Produces:
  - `build_deploy_config(env_cfg: G1RoughEnvCfg) -> dict`，键：`robot`（`"g1_29dof"`）、`joint_names`、`default_joint_pos`、`action_scale`（0.25）、`kp`、`kd`、`effort_limit`、`armature`（均为按 `joint_names` 顺序的 list[float]）、`sim_dt`、`decimation`、`observations`（list，每项 `{name, dim, scale, clip, history_length}`，按 policy 顺序）、`history_order`、`height_scan`（`{body: "torso_link", offset_z: 20.0, ray_xy: [[x,y]×187], offset: 0.5, clip: [-1.0, 5.0], alignment: "yaw"}`）、`command_ranges`（`limit_ranges` 的三项）、`task_id`。
  - `check_against_snapshot(deploy: dict, env_yaml: dict) -> None`：policy 观测项名称、`history_length`、扫描 `resolution/size/offset.pos` 与快照不一致时抛 `ValueError`，信息列出不一致字段。
  - CLI：`scripts/export_deploy.py --run-dir <run>`（或 `--checkpoint <model.pt>`，取其父目录）写 `<run>/exported/deploy.yaml`；不启动仿真。

- [ ] **Step 1: 写失败测试**：

```python
def test_gains_follow_joint_order(self):
    d = build_deploy_config(G1RoughEnvCfg())
    j = d["joint_names"].index
    self.assertEqual(d["joint_names"], JOINT_NAMES)
    self.assertEqual((d["kp"][j("left_knee_joint")], d["kd"][j("left_knee_joint")]), (150.0, 4.0))
    self.assertEqual(d["kp"][j("waist_yaw_joint")], 200.0)
    self.assertEqual(d["effort_limit"][j("left_wrist_yaw_joint")], 5.0)
    self.assertEqual(d["default_joint_pos"][j("left_elbow_joint")], 0.97)
    self.assertEqual(d["default_joint_pos"][j("waist_yaw_joint")], 0.0)

def test_observation_dims(self):
    d = build_deploy_config(G1RoughEnvCfg())
    self.assertEqual([o["dim"] for o in d["observations"]], [3, 3, 3, 29, 29, 29, 187])
    self.assertEqual(sum(o["dim"] for o in d["observations"]) * 5, 1415)

def test_ray_order_matches_isaac_grid(self):
    rays = build_deploy_config(G1RoughEnvCfg())["height_scan"]["ray_xy"]
    self.assertEqual(len(rays), 187)
    np.testing.assert_allclose(rays[0], [-0.8, -0.5], atol=1e-6)
    np.testing.assert_allclose(rays[1], [-0.7, -0.5], atol=1e-6)   # x 变化最快
    np.testing.assert_allclose(rays[17], [-0.8, -0.4], atol=1e-6)

def test_snapshot_mismatch_raises(self):
    d = build_deploy_config(G1RoughEnvCfg())
    snap = snapshot_from(G1RoughEnvCfg()); snap["observations"]["policy"]["history_length"] = 3
    with self.assertRaisesRegex(ValueError, "history_length"):
        check_against_snapshot(d, snap)
```

（`snapshot_from` 在测试内用 `isaaclab.utils.dict.class_to_dict` 构造与 `params/env.yaml` 同构的字典。）
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**：增益/默认角由 `G1_CFG` 的正则字典按 `JOINT_NAMES` 逐个解析（`re.fullmatch`，每个关节恰好匹配一个执行器组，否则报错）；射线坐标调用 `isaaclab.sensors.ray_caster.patterns.grid_pattern(cfg, "cpu")` 取前两列；观测维度按项名固定表（`joint_*`/`last_action` 为 `len(JOINT_NAMES)`，`height_scan` 为射线数，其余 3）。CLI 读取 `params/env.yaml` 后先 `check_against_snapshot` 再写文件。
- [ ] **Step 4: 运行测试通过**。
- [ ] **Step 5: 对冒烟 run 导出并生成 fixture**：`projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/export_deploy.py --checkpoint <smoke>/model_2.pt`；把生成的 `deploy.yaml` 复制到 `projects/mujoco_sim2sim/tests/data/deploy_sample.yaml`。
- [ ] **Step 6: 生成 tiny ONNX fixture**：在 robot_learning 环境里用 torch 导出一个 `Linear(1415, 29)`（输入名 `obs`、输出名 `actions`，权重固定种子）到 `projects/mujoco_sim2sim/tests/data/tiny_policy.onnx`；一次性命令，写进本任务提交说明，不留脚本。
- [ ] **Step 7: 提交**（说明：部署配置导出与 sim2sim 测试夹具）。

---

### Task 5: sim2sim 试验场与对照数据

**Files:**
- Create: `src/robot_learning/course.py`、`scripts/record_reference.py`
- Test: `projects/robot_learning/tests/test_course.py`

**Interfaces:**
- Produces:
  - `course_terrain_cfg(base: TerrainGeneratorCfg, difficulty: float, seed: int = 0) -> TerrainGeneratorCfg`：`deepcopy` 后 `num_rows=1`、`num_cols=len(sub_terrains)`、各子地形 `proportion=1.0`、`difficulty_range=(d, d)`、`curriculum=True`、`border_width=2.0`、`seed=seed`、`use_cache=False`。每列恰好一种子地形，顺序同 `sub_terrains` 字典顺序。
  - `rasterize(mesh: trimesh.Trimesh, resolution: float = 0.02) -> dict`：在网格水平包围盒上按 `resolution` 采样，自上向下投射射线（`isaaclab.utils.warp` 的网格射线求交），返回 `{"heights": float32 (H,W)，行对应 y、列对应 x, "origin_xy": [x_min, y_min], "resolution": r}`；未命中处取包围盒最低高度。
  - `course.npz`：`heights`、`origin_xy`、`resolution`、`tile_origins`（(T,3)，世界坐标）、`tile_names`（T 个子地形名）、`difficulty`。
  - `reference.npz`（每个 tile 一个环境，`S` 步）：`root_pos_w (S,T,3)`、`root_quat_wxyz (S,T,4)`、`root_lin_vel_w`、`root_ang_vel_b`、`joint_pos (S,T,29)`、`joint_vel`、`last_action`、`command (S,T,3)`、`torso_pos_w (S,T,3)`、`torso_quat_wxyz`、`height_scan (S,T,187)`（防护+裁剪后）、`policy_frame (S,T,283)`（无噪声、缩放后单帧）、`policy_obs (S,T,1415)`。
  - CLI：`scripts/record_reference.py --checkpoint <model.pt> [--difficulty 0.5] [--steps 200] [--device cuda:0]`，写 `<run>/exported/course.npz`、`reference.npz`。

- [ ] **Step 1: 写失败测试**（不启动仿真）：

```python
def test_course_has_each_subterrain_once(self):
    c = course_terrain_cfg(ROUGH_TERRAINS_CFG, difficulty=0.5)
    self.assertEqual((c.num_rows, c.num_cols), (1, len(ROUGH_TERRAINS_CFG.sub_terrains)))
    self.assertTrue(all(s.proportion == 1.0 for s in c.sub_terrains.values()))
    self.assertEqual(c.difficulty_range, (0.5, 0.5))
    self.assertIsNot(c.sub_terrains, ROUGH_TERRAINS_CFG.sub_terrains)   # 不改动原配置

def test_rasterize_box(self):
    box = trimesh.creation.box(extents=(1.0, 2.0, 0.2)); box.apply_translation((0.5, 1.0, 0.1))
    r = rasterize(box, resolution=0.1)
    self.assertEqual(r["heights"].shape, (21, 11))            # y 方向 21 行，x 方向 11 列
    np.testing.assert_allclose(r["heights"][10, 5], 0.2, atol=1e-5)
    np.testing.assert_allclose(r["origin_xy"], [0.0, 0.0], atol=1e-6)
```

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现 `course.py`**，测试通过。
- [ ] **Step 4: 实现 `record_reference.py`**：用 `AppLauncher`（`--viz none`）启动；`env_cfg=G1RoughEnvCfg()`，`scene.num_envs=T`、地形生成器替换为 `course_terrain_cfg(...)`、`observations.policy.enable_corruption=False`、`events.push=None`、命令固定为 `(0.5, 0, 0)`（`ranges` 三项都设成单点）；用 `RslRlVecEnvWrapper` + `OnPolicyRunner` 加载 checkpoint 推理 `steps` 步；每步在 `env.step` 前读取状态与观测。四元数 `xyzw→wxyz` 在写盘前转换。地形网格由 `TerrainGenerator(course_cfg).terrain_mesh` 重新生成（种子固定，与环境内一致），`tile_origins` 取 `env.scene.terrain.env_origins`。
- [ ] **Step 5: 对冒烟 checkpoint 运行**：`CUDA_VISIBLE_DEVICES=<卡> projects/robot_learning/.venv/bin/python projects/robot_learning/scripts/record_reference.py --checkpoint <smoke>/model_2.pt --steps 50`，预期两个 npz 生成，`policy_obs.shape == (50, 6, 1415)`，`heights` 中无 NaN。
- [ ] **Step 6: 提交**（说明：sim2sim 试验场地形与对照数据导出）。

---

### Task 6: mujoco_sim2sim 工程骨架、机器人模型与部署配置读取

**Files:**
- Create: `projects/mujoco_sim2sim/{pyproject.toml,uv.lock,LICENSE,.gitignore}`、`src/mujoco_sim2sim/{__init__,deploy}.py`、`src/mujoco_sim2sim/robots/{__init__.py,g1/**}`
- Test: `tests/test_deploy.py`、`tests/test_robot.py`

**Interfaces:**
- Produces:
  - `DeployConfig`（frozen dataclass）：`joint_names: list[str]`、`default_joint_pos, kp, kd, effort_limit, armature: np.ndarray (29,)`、`action_scale: float`、`sim_dt: float`、`decimation: int`、`observations: list[ObsTerm]`（`ObsTerm(name, dim, scale, clip, history_length)`）、`history_order: str`、`scan: ScanSpec`（`body, offset_z, ray_xy: np.ndarray (R,2), offset, clip`）、`command_ranges: dict[str, tuple[float, float]]`；`obs_dim` 属性 = Σ dim × history_length。`load_deploy(path: Path) -> DeployConfig`。
  - `robot_xml(name: str) -> Path`（`"g1_29dof"` → `robots/g1/g1_29dof_rev_1_0.xml`）。
- [ ] **Step 1: pyproject**：`name="mujoco_sim2sim"`，`requires-python=">=3.12,<3.13"`，依赖 `mujoco~=4.1`、`onnxruntime`、`numpy`、`pyyaml`、`viser`、`imageio[ffmpeg]`，dev 组 `pytest`、`ruff`；`[project.scripts] mujoco-sim2sim = "mujoco_sim2sim.cli:main"`；`uv_build` 后端；ruff 设置同 robot_learning（去掉 isaaclab 分组）。`uv sync --project projects/mujoco_sim2sim`，确认 `python -c "import mujoco; print(mujoco.__version__)"` 输出 4.1.x。
- [ ] **Step 2: 复制机器人模型**：源为 `/mnt/data2/home/liuhongyuan/workspace/unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.xml`（宇树官方 unitree_rl_gym 仓库，本地提交 `74043530b5b9d204d219c9c6d08b635543001ce9`），只复制 XML 中 `mesh=` 引用到的网格文件；写 `来源说明.md`（上游仓库 `https://github.com/unitreerobotics/unitree_rl_gym`、路径、提交、未修改声明）和 `manifest.json`（每个文件的 sha256）。XML 不改；阻尼、电枢惯量等在运行时按 `DeployConfig` 设置。
- [ ] **Step 3: 写失败测试**：

```python
def test_load_sample(self):
    d = load_deploy(DATA / "deploy_sample.yaml")
    self.assertEqual((len(d.joint_names), d.obs_dim, d.scan.ray_xy.shape), (29, 1415, (187, 2)))
    self.assertEqual(d.decimation, 4)

def test_mjcf_matches_deploy_joints(self):
    m = mujoco.MjModel.from_xml_path(str(robot_xml("g1_29dof")))
    names = [m.joint(i).name for i in range(1, m.njnt)]            # 0 是 floating_base_joint
    self.assertEqual(names, load_deploy(DATA / "deploy_sample.yaml").joint_names)
    self.assertEqual(m.nu, 29)
```

- [ ] **Step 4: 运行确认失败**：`projects/mujoco_sim2sim/.venv/bin/python -m unittest discover -s projects/mujoco_sim2sim/tests`。
- [ ] **Step 5: 实现 `deploy.py`、`robots/__init__.py`**，测试通过。
- [ ] **Step 6: 提交**（说明：mujoco_sim2sim 工程骨架、G1 MJCF 与部署配置读取）。

---

### Task 7: 场景组装与高度扫描

**Files:**
- Create: `src/mujoco_sim2sim/scene.py`、`scan.py`
- Test: `tests/test_scene.py`、`tests/test_scan.py`

**Interfaces:**
- Consumes: `DeployConfig`、`robot_xml`。
- Produces:
  - `build_model(deploy: DeployConfig, terrain: Terrain) -> mujoco.MjModel`；`Terrain = Flat(half_size: float = 50.0) | Course(npz_path: Path) | Step(height: float, side: Literal["left","right"])`（dataclass）。地形几何体全部放在 geom group 3，机器人几何体不在 group 3。组装后设 `opt.timestep = deploy.sim_dt`、各关节 `dof_armature = deploy.armature`、关节 `damping=frictionloss=0`。Course 用 hfield：`size=(W·r/2, H·r/2, z_max - z_min, 0.1)`，几何体中心放在 `(x_min + W·r/2, y_min + H·r/2, z_min)`，数据归一化到 0–1。Step：一块 `2×1×height` 的方盒，左侧中心 `y=+0.5`，右侧 `y=-0.5`，加平地。
  - `tile_spawns(npz_path) -> list[tuple[str, np.ndarray]]`。
  - `quat_xyzw_to_wxyz(q) -> np.ndarray`、`yaw_from_wxyz(q) -> float`。
  - `class HeightScanner`：`__init__(model, scan: ScanSpec)`；`__call__(data) -> np.ndarray (R,)`：起点 `p_torso + Rz(yaw_torso) @ [x_i, y_i, 0] + [0, 0, offset_z]`，方向 `(0,0,-1)`，`mj_multiRay(..., geomgroup=仅 group 3, flg_static=1, bodyexclude=-1)`；命中 z = 起点 z − dist；未命中（dist<0）命中 z 取 `+inf`；返回 `nan_to_num(z_torso - z_hit - offset, nan=0, posinf=5, neginf=-1)` 再 `clip`。
- [ ] **Step 1: 写失败测试**（机器人放在平地，自由关节直接设位姿，`mj_forward` 后扫描）：

```python
def test_flat_ground_reads_offset(self):          # 躯干高 h → 每点 h - 0 - 0.5
    scan = scan_at(Flat(), yaw=0.0)
    np.testing.assert_allclose(scan, torso_z() - 0.5, atol=1e-4)

def test_step_on_left_is_left_rays(self):          # Isaac 约定 +y 为左
    scan = scan_at(Step(0.1, "left"), yaw=0.0)
    left = ray_xy[:, 1] > 0.05; right = ray_xy[:, 1] < -0.05
    np.testing.assert_allclose(scan[left & in_box], torso_z() - 0.1 - 0.5, atol=1e-4)
    np.testing.assert_allclose(scan[right], torso_z() - 0.5, atol=1e-4)

def test_yaw_pi_moves_step_to_right_rays(self):
    scan = scan_at(Step(0.1, "left"), yaw=np.pi)
    self.assertTrue(np.all(scan[ray_xy[:, 1] > 0.05] > torso_z() - 0.5 - 1e-4))

def test_pitch_does_not_tilt_footprint(self):
    np.testing.assert_allclose(scan_at(Step(0.1, "left"), yaw=0.3, pitch=0.3),
                               scan_at(Step(0.1, "left"), yaw=0.3) + dz_torso(), atol=1e-4)

def test_miss_reads_minus_one(self):               # 平地范围外
    self.assertTrue(np.all(scan_at(Flat(half_size=0.1), yaw=0.0, x=50.0) == -1.0))

def test_course_hfield_height(self):               # 合成 npz：中间一格高 0.3
    m = build_model(deploy, Course(write_npz(heights_with_bump())))
    self.assertAlmostEqual(ray_height(m, x=bump_x, y=bump_y), 0.3, places=3)
```

（`dz_torso()`：机身俯仰会改变躯干原点高度，测试按 MuJoCo 计算出的躯干高度修正；`Flat(half_size=...)` 允许有限大小平面。）
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现 `scene.py`（`mujoco.MjSpec` 组装）与 `scan.py`**，测试通过。
- [ ] **Step 4: 提交**（说明：MuJoCo 场景组装与高度扫描）。

---

### Task 8: 观测、策略与 Sim2Sim 控制循环

**Files:**
- Create: `src/mujoco_sim2sim/{observations,policy,sim}.py`
- Test: `tests/test_observations.py`、`tests/test_sim.py`

**Interfaces:**
- Consumes: Task 6、7。
- Produces:
  - `READERS: dict[str, Callable[[State], np.ndarray]]`，键为 `base_ang_vel`（基座系角速度，`qvel[3:6]`）、`projected_gravity`（`R_baseᵀ @ (0,0,-1)`）、`velocity_commands`、`joint_pos_rel`、`joint_vel_rel`、`last_action`、`height_scan`；`State` 为 dataclass（`data`、`command`、`last_action`、`scan`、`deploy`）。未知名称时 `ObservationBuilder` 构造即报错并列出名称。
  - `class ObservationBuilder`：`__init__(deploy)`；`frame(state) -> np.ndarray (283,)`（读取→×scale→clip）；`reset(state)` 用当前帧填满历史；`__call__(state) -> np.ndarray (1415,)`，`history_order="term"` 时每项连续 5 帧、旧到新。
  - `class OnnxPolicy`：`__init__(path, obs_dim: int)`，输入维度不等于 `obs_dim` 时抛 `ValueError("policy expects X, deploy gives Y")`；`__call__(obs (D,)) -> np.ndarray (29,)`。
  - `class Sim2Sim`：`__init__(deploy, model, policy)`；`reset(spawn_xyz, yaw=0.0)`（默认关节角、零速度、基座高 `spawn_z + 0.8`）；`step(command: np.ndarray (3,)) -> None`（推理一次 → 目标角 `default + scale·action` → `decimation` 个物理步，每步 `τ = clip(kp(q*−q) − kd·q̇, ±effort)` 写 `data.ctrl`）；属性 `data`、`time`、`fallen`（基座高于脚下地面 <0.4 m 或倾角 >0.8 rad）。
- [ ] **Step 1: 写失败测试**：

```python
def test_history_is_term_major_old_to_new(self):
    b = ObservationBuilder(deploy); b.reset(state(f=0)); out = b(state(f=1))
    first = deploy.observations[0]                     # base_ang_vel，3 维 × 5
    np.testing.assert_allclose(out[:15].reshape(5, 3)[:-1], np.repeat(frame0[:3][None], 4, 0))
    np.testing.assert_allclose(out[12:15], frame1[:3])

def test_frame_layout_and_scale(self):
    f = ObservationBuilder(deploy).frame(state_with(joint_vel=np.ones(29)))
    np.testing.assert_allclose(f[3 + 3 + 3 + 29: 3 + 3 + 3 + 58], 0.05)   # joint_vel × 0.05

def test_unknown_term_raises(self):
    with self.assertRaisesRegex(KeyError, "foo"): ObservationBuilder(deploy_with_term("foo"))

def test_policy_dim_mismatch_raises(self):
    with self.assertRaisesRegex(ValueError, "1415.*1000|1000.*1415"): OnnxPolicy(DATA / "tiny_policy.onnx", obs_dim=1000)

def test_pd_torque_clipped(self):
    sim = make_sim(); sim.reset(np.zeros(3)); sim.step(np.zeros(3))
    self.assertTrue(np.all(np.abs(sim.data.ctrl) <= deploy.effort_limit + 1e-9))

def test_step_advances_one_control_period(self):
    sim = make_sim(); sim.reset(np.zeros(3)); t0 = sim.time; sim.step(np.zeros(3))
    self.assertAlmostEqual(sim.time - t0, deploy.sim_dt * deploy.decimation)
```

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现三个模块**，测试通过。
- [ ] **Step 4: 提交**（说明：sim2sim 观测、ONNX 推理与 PD 控制循环）。

---

### Task 9: 对照检查

**Files:**
- Create: `src/mujoco_sim2sim/check.py`、`src/mujoco_sim2sim/cli.py`（先只有 `check` 子命令）
- Test: `tests/test_check.py`

**Interfaces:**
- Consumes: `build_model`、`Course`、`HeightScanner`、`ObservationBuilder`、`quat` 工具。
- Produces: `compare(run_exported: Path) -> Report`；`Report` 含每项最大误差、扫描误差中位数与 99 分位、`passed: bool`。通过标准：`torso_pos_w` ≤ 1e-3 m；扫描中位数 ≤ 2e-3 m 且 99 分位 ≤ 2e-2 m（台阶边缘受 hfield 0.02 m 分辨率影响）；其余单帧观测项（逐项）最大误差 ≤ 1e-4。CLI：`mujoco-sim2sim check --exported <run>/exported`，打印逐项表格，未通过时退出码 1。
- [ ] **Step 1: 写失败测试**：用合成 `course.npz`（平地 + 一级台阶）和合成 `reference.npz`（同一状态由本模块 `HeightScanner` 计算出的扫描，含非零偏航 `wxyz` 四元数）→ `compare` 通过；把 `height_scan` 左右翻转（`ray_xy` y 取反后的结果）写入 reference → `compare` 不通过且报告扫描项超限。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**：对每步每 tile 设 `qpos`（基座位姿、关节角）和 `qvel`（世界线速度、基座系角速度、关节速度），`mj_forward`，比较躯干位置、扫描、单帧观测（命令和 last_action 取自 reference）。
- [ ] **Step 4: 测试通过**。
- [ ] **Step 5: 对 Task 5 的真实数据运行**：`projects/mujoco_sim2sim/.venv/bin/mujoco-sim2sim check --exported <smoke>/exported`（deploy.yaml 与 npz 同目录）。预期全部通过；若躯干位置不一致，先核对 MJCF 与 USD 的运动学（报告差异，不改 XML），再回到设计讨论。
- [ ] **Step 6: 提交**（说明：Isaac 与 MuJoCo 扫描、观测对照检查；附检查结果摘要）。

---

### Task 10: 运行方式与命令行

**Files:**
- Create: `src/mujoco_sim2sim/commands.py`、`modes/{__init__,record,viser_app,viewer_app}.py`、`commands/default.yaml`
- Modify: `src/mujoco_sim2sim/cli.py`（增加 `run` 子命令）
- Test: `tests/test_commands.py`

**Interfaces:**
- Produces:
  - `load_commands(path) -> list[Segment]`（`Segment(duration: float, vx, vy, wz)`）；`command_at(segments, t) -> np.ndarray (3,)`，超出总时长返回零；超出 `deploy.command_ranges` 时 `load_commands(path, ranges)` 报错。
  - `commands/default.yaml`：站立 2 s → 前进 0.5 m/s 8 s → 前进 0.8 m/s 6 s → 原地转 0.2 rad/s 5 s → 后退 −0.3 m/s 4 s → 站立 2 s。
  - CLI `mujoco-sim2sim run --exported <dir> [--scene course|flat|step] [--tile <名或序号>] [--mode record|viser|viewer] [--commands commands/default.yaml] [--output <dir>] [--port 8090]`；默认 `--scene course --mode record`；`--output` 默认 `<exported>/../sim2sim/<scene>_<时间戳>/`。
  - record：`MUJOCO_GL=egl`（未设置时由 CLI 设置），`mujoco.Renderer` 640×480、跟随基座的相机，按控制频率出帧，写 `video.mp4`、`log.csv`（时间、命令、基座系实际速度、基座离地高、是否摔倒）、`summary.json`（摔倒时刻、各段速度跟踪平均误差）。
  - viser：每个控制周期渲染一帧推到 `server.gui.add_image`；GUI 有 vx/vy/wz 滑块（范围取 `command_ranges`）、停止、重置、tile 下拉；Ctrl+C 退出并关闭服务。
  - viewer：`mujoco.viewer.launch_passive`，`key_callback`：↑/↓ 调 vx（步长 0.1）、←/→ 调 wz（步长 0.1）、空格清零、R 重置。
  三种方式共用 `Sim2Sim` 与同一场景；只有显示/输入不同。
- [ ] **Step 1: 写失败测试**：

```python
def test_command_timeline(self):
    segs = load_commands(write_yaml([{"duration": 2, "vx": 0}, {"duration": 3, "vx": 0.5}]), RANGES)
    np.testing.assert_allclose(command_at(segs, 2.5), [0.5, 0, 0]); np.testing.assert_allclose(command_at(segs, 9), 0)

def test_out_of_range_rejected(self):
    with self.assertRaisesRegex(ValueError, "vx"): load_commands(write_yaml([{"duration": 1, "vx": 3.0}]), RANGES)
```

- [ ] **Step 2: 运行确认失败**；**Step 3: 实现**；**Step 4: 测试通过**。
- [ ] **Step 5: 冒烟三种方式**（用冒烟 checkpoint，机器人摔倒是预期）：record 生成非空 `video.mp4`；`--mode viser` 启动后 `curl -s localhost:8090` 返回 200，随后停止进程；`--mode viewer` 在无显示环境下给出明确报错（提示改用 record/viser）而不是崩溃堆栈。
- [ ] **Step 6: 提交**（说明：sim2sim 录制、浏览器与桌面三种运行方式）。

---

### Task 11: 短训练与端到端验证

**Files:** 无新代码；必要的小修复随本任务提交。

- [ ] **Step 1: 短训练**：`nvidia-smi` 选空闲卡；`CUDA_VISIBLE_DEVICES=<卡> bash projects/robot_learning/scripts/train.sh --max_iterations 300 --run_name short`（4096 副本）。预期：无 NaN、无 `std >= 0` 报错；TensorBoard 中 `Episode_Termination/illegal_contact` 不接近 1；`Curriculum/terrain_levels` 有变化；平均奖励上升。记录用卡和耗时。
- [ ] **Step 2: play 与导出**：`CUDA_VISIBLE_DEVICES=<卡> bash projects/robot_learning/scripts/play.sh --checkpoint <short>/model_299.pt --viz none --video --video_length 300`（参数名以官方 `isaaclab play --help` 为准），确认 `exported/policy.onnx` 与 `videos/` 生成；再跑 `--viz viser` 确认可启动后停止。
- [ ] **Step 3: 导出部署与对照**：`export_deploy.py --checkpoint <short>/model_299.pt`；`record_reference.py --checkpoint <short>/model_299.pt`；`mujoco-sim2sim check --exported <short>/exported` 全部通过。
- [ ] **Step 4: sim2sim 录制**：`mujoco-sim2sim run --exported <short>/exported --scene course --tile pyramid_stairs`，产出视频与 `summary.json`。短训练策略不要求会走，只确认链路完整。
- [ ] **Step 5: 全部单元测试与 ruff**：两个工程各自 `-m unittest discover`、`ruff check`、`ruff format --check` 通过。
- [ ] **Step 6: 提交**（说明：端到端验证记录与修复）。

---

### Task 12: 文档与工作区导航

**Files:**
- Create: `projects/robot_learning/README.md`、`docs/粗糙地形任务设计.md`、`docs/训练与演示.md`；`projects/mujoco_sim2sim/README.md`、`docs/sim2sim原理与使用.md`
- Modify: 工作区 `README.md`（仓库结构与工程列表）、`projects/README.md`、`CLAUDE.md`（新工程、环境、常用命令、`g1_locomotion` 为封存样板且速度任务约束只针对它）

- [ ] **Step 1: `粗糙地形任务设计.md`**：为什么需要地形感知；`ROUGH_TERRAINS_CFG` 六类子地形与地形课程；扫描器工作方式（躯干位姿、20 m 起点、只随偏航、`pos_w` 是躯干位置、`height_scan = z_torso − z_hit − 0.5` 的符号含义、187 点顺序 x 变化最快、未命中与防护）；观测 283/1415 维的组成；关节顺序由 `joint_ordering` 固定的原因；每项奖励与终止相对平地的改动及理由；PPO 与训练量。按"先概念与作用，再字段与取舍"讲，代码引用写文件路径。
- [ ] **Step 2: `训练与演示.md`**：环境同步、冒烟、正式训练（选卡、续训）、TensorBoard 关注的曲线、play（Viser 隧道、录视频、导出）、`export_deploy.py` 与 `record_reference.py`，每条命令可直接复制，输出路径说明。
- [ ] **Step 3: `sim2sim原理与使用.md`**：两个仿真器必须一致的项目清单（时序、PD 与执行器、关节顺序、四元数约定、观测顺序与缩放、扫描）；试验场 hfield 的由来和分辨率影响；对照检查读法；三种运行方式（服务器默认录制、浏览器 + SSH 隧道、桌面键盘）；命令序列 YAML 写法；`summary.json` 字段。
- [ ] **Step 4: 两个 README**：一句话定位、目录、最短命令路径，链接到 docs。
- [ ] **Step 5: 核对**：文档中每条命令至少在 Task 11 中运行过一次；链接可点；不出现旧工程问题描述。
- [ ] **Step 6: 提交**（说明：robot_learning 与 mujoco_sim2sim 文档及工作区导航）。
