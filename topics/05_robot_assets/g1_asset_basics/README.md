# g1_asset_basics

G1资产接入与单关节控制实验：固定基座，先保持左膝0.3 rad，再将目标改为0.5 rad，读取实际角度的变化。无需训练策略。

完整讲解见[专题教程](../docs/接入与配置G1资产.md)。以下命令均从工作区根目录执行，沿用已有Conda，不重新安装仿真环境。

只读取USD中的刚体名、关节名和连接关系，运行`python topics/05_robot_assets/g1_asset_basics/scripts/inspect_usd.py`。该脚本无需启动仿真；`--usd-path`可指定其他模型。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/05_robot_assets/g1_asset_basics
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 1 --steps 240 --joint-name left_knee_joint --target-offset 0.2 --fixed-base --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可；选择物理GPU7后，进程内编号为`cuda:0`。`--viz viser`或`--viz kit`在同一流程中开启显示；Kit需要桌面条件。各脚本的选项用`--help`查看。

默认先保持40个物理步（0.2秒），再改变所选关节目标，240步后自动退出。`--joint-name`选择关节，`--target-offset`设置相对默认角度的增量（rad），总步数需大于40。

输出只保留所选关节参数、目标改变时刻、少量目标/实际角度读数和最终误差。模型及依赖位于包内`assets/data/g1_29dof/`。

工程沿用官方External/src布局。`pyproject.toml`保留生成器的可选依赖与`uv.sources`元数据；当前pip的`--no-deps`安装不消费该表。本工作区将模型作为普通Git二进制保存，不要求Git LFS。

静态与运行验收边界见[验证记录](../../../work_records/course_04_06/VALIDATION.md)。
