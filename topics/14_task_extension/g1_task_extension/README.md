# g1_task_extension

专题14的独立External/src工程，在G1速度任务上新增零速度默认姿态Standing目标。教程：[接入新机器人与新增站立任务](../docs/接入新机器人与新增站立任务.md)。

任务ID：`G1TaskExtension-Velocity-G1`、`G1TaskExtension-Standing-G1`。两项使用独立实验名，训练/策略演示复用官方入口；`scripts/check_model.py`做离线USD结构与依赖哈希核对。

从工作区根目录首次安装：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/14_task_extension/g1_task_extension
python topics/14_task_extension/g1_task_extension/scripts/check_model.py
python topics/14_task_extension/g1_task_extension/scripts/train.py --rl_library rsl_rl --help
```

Standing训练、模型替换与分层验收见教程。资产来源见[模型来源](src/g1_task_extension/assets/data/g1_29dof/来源说明.md)。
