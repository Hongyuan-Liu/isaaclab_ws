# 训练与评估篇（第 14—17 章）实施计划

日期：2026-11-19。依据：设计文档第 7 节，`topics/专题编写规范.md`。用户要求后续各篇连续完成后一起审阅。

## 共同约定

- 训练链路、演示链路按本地源码核对：`isaaclab_rl/entrypoints/{dispatch,common}.py`、`backends/{train,play}_rsl_rl.py`、`isaaclab_rl/rsl_rl/vecenv_wrapper.py`，RSL-RL 5.5.1 的 `runners/on_policy_runner.py`、`algorithms/ppo.py`。
- 运行（GPU 6；物理卡 7 当前不在 `nvidia-smi` 列表中，教程命令仍写用户习惯的 7）：
  - 第 15 章：`train.sh --num_envs 32 --max_iterations 3 --run_name smoke`，运行目录 `2026-11-19_12-42-19_smoke`。
  - 第 16 章：`play.sh --checkpoint <model_300.pt> --viz none`，限时 180 s 后中断；导出 `policy.pt`、`policy.onnx(.data)`，读出输入 (1, 480)、输出 (1, 29)。`--video` 在本机不可用（见下）。
  - 第 17 章：`evaluate.py` 三组（pd / untrained / trained=model_300），命令 0.5 m/s，4 环境 × 5 回合；另加 trained 在 0.1 m/s 下一组；`check_model.py` 一次。输出 `logs/eval_ch17_*_20261119.json`。
- `model_300.pt` 来自 `2026-11-18_08-00-02`（只训练到 300 次迭代），第 17 章据实写“学会保持平衡，未学会 0.5 m/s 跟踪”。

## 各章要点

- **第 14 章**：一次迭代（采样 24 × 4096、GAE、5 × 4 次更新）；顶层字段与 `init_at_random_ep_len`；两个网络的结构与参数个数（与检查点一致）；高斯分布与 σ 的实测变化；回报、优势、损失、自适应学习率；对照短训练日志（熵 41.15 与理论值一致）。
- **第 15 章**：短训练；`train.sh` → `train.py`（切换工作目录的原因）→ `run_train_cli` → RSL-RL 训练后端 13 步 → 包装器 → `learn`；输出目录各文件；续训（`latest` 的查找规则、写新目录、迭代号接续、环境从头开始）。
- **第 16 章**：演示的定义；运行与输出；演示后端 8 步；`play_mode()` 与训练的差异（含 `--num_envs 4` 覆盖 32、观测噪声仍开）；检查点能加载的条件与“能加载但含义错位”的情况；导出网络的边界；`--viz`、`--real-time`、录制的限制。
- **第 17 章**：训练日志为何不够；固定条件与三组对照；接口核对；相同回合配额的理由；指标；结果解读（先失败比例、再误差）；`check_model.py`；评估的边界。

## 本篇发现、需告知用户

- 物理 GPU 7 不在 `nvidia-smi -L` 列表中。
- `--video` 与本例的单个 `ViserVisualizerCfg` 组合时，官方 `pre_launch_video_config` 报 `TypeError: 'ViserVisualizerCfg' object is not iterable`（`--viz none` 时）；`--viz viser --video` 则因 Viser 不能截帧被拒绝；本机 Vulkan 驱动不兼容 RTX 渲染。
