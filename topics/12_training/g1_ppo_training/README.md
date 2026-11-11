# g1_ppo_training

专题12的独立External/src工程，使用本地G1 29DOF资产与Manager-based速度任务。教程：[训练PPO与分析指标](../docs/训练PPO与分析指标.md)。

任务ID：`G1PpoTraining-Velocity-G1`。`scripts/train.py`和`play.py`是官方入口的薄脚本，日志定位到本工程；完整模型和任务配置归本包，不导入其他专题。

从工作区根目录首次安装：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/12_training/g1_ppo_training
python topics/12_training/g1_ppo_training/scripts/train.py --rl_library rsl_rl --help
```

训练、配置、指标和续训命令见教程。资产来源与哈希见[模型来源](src/g1_ppo_training/assets/data/g1_29dof/来源说明.md)。
