# g1_policy_playback

专题13的独立External/src工程，提供官方策略演示与PD/初始化网络/学习后网络的完整回合评估。教程：[策略演示评估与可视化](../docs/策略演示评估与可视化.md)。

任务ID：`G1PolicyPlayback-Velocity-G1`。`scripts/train.py/play.py`复用官方CLI，`scripts/evaluate.py`是本章专项公平评估，参数及统计边界见教程。

从工作区根目录首次安装：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/13_policy_playback/g1_policy_playback
python topics/13_policy_playback/g1_policy_playback/scripts/play.py --rl_library rsl_rl --help
python topics/13_policy_playback/g1_policy_playback/scripts/evaluate.py --help
```

显示、录制、导出与检查点选择见教程。模型与任务定义归本包，资产来源见[模型来源](src/g1_policy_playback/assets/data/g1_29dof/来源说明.md)。
