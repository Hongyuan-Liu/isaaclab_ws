# g1_command_control

专题07：速度命令与关节位置动作的独立Manager-based工程，由本地v3.0.0官方External生成器创建。

教程见[《速度命令与关节位置动作》](../docs/速度命令与关节位置动作.md)。任务ID：`G1CommandControl-Velocity-G1`；Python包：`g1_command_control`。
模型、来源说明及相对USD依赖均保存在本工程`src/g1_command_control/assets/data/`。

从工作区根目录执行：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/07_commands_actions/g1_command_control
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/07_commands_actions/g1_command_control/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`scripts/train.py`和`scripts/play.py`为官方训练/策略演示CLI的薄入口；训练日志归本工程。有限步检查不证明策略已学会行走。
