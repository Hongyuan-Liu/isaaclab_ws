# g1_observation_lab

专题08：观测缩放噪声与历史的独立Manager-based工程，由本地v3.0.0官方External生成器创建。

教程见[《观测缩放噪声与历史》](../docs/观测缩放噪声与历史.md)。任务ID：`G1ObservationLab-Velocity-G1`；Python包：`g1_observation_lab`。
模型、来源说明及相对USD依赖均保存在本工程`src/g1_observation_lab/assets/data/`。

从工作区根目录执行：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/08_observations/g1_observation_lab
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/08_observations/g1_observation_lab/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`scripts/train.py`和`scripts/play.py`为官方训练/策略演示CLI的薄入口；训练日志归本工程。有限步检查不证明策略已学会行走。
