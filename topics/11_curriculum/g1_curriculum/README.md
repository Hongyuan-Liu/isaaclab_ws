# g1_curriculum

专题11：课程与难度调整的独立Manager-based工程，由本地v3.0.0官方External生成器创建。

教程见[《课程与难度调整》](../docs/课程与难度调整.md)。任务ID：`G1Curriculum-Velocity-G1`；Python包：`g1_curriculum`。
模型、来源说明及相对USD依赖均保存在本工程`src/g1_curriculum/assets/data/`。

从工作区根目录执行：

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/11_curriculum/g1_curriculum
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/11_curriculum/g1_curriculum/scripts/inspect_task.py --num_envs 4 --steps 20 --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可。`scripts/train.py`和`scripts/play.py`为官方训练/策略演示CLI的薄入口；训练日志归本工程。有限步检查不证明策略已学会行走。
