# g1_asset_basics

G1 29DOF资产、初态、PD和物理限制的基础检查工程。没有Gym任务ID；固定与浮动基座沿用同一场景和有限步循环。

完整讲解见[专题教程](../docs/接入与配置G1资产.md)。以下命令均从工作区根目录执行，沿用已有Conda，不重新安装仿真环境。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/05_robot_assets/g1_asset_basics
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/05_robot_assets/g1_asset_basics/scripts/inspect_robot.py --num_envs 1 --steps 240 --fixed-base --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可；选择物理GPU7后，进程内编号为`cuda:0`。`--viz viser`或`--viz kit`在同一流程中开启显示；Kit需要桌面条件。各脚本的选项用`--help`查看。

用`--no-fixed-base`加载浮动基座。模型、依赖层及来源清单位于包内`assets/data/g1_29dof/`。固定基座检查不能证明浮动站立能力。

工程沿用官方External/src布局。`pyproject.toml`保留生成器的可选依赖与`uv.sources`元数据；当前pip的`--no-deps`安装不消费该表。本工作区将模型作为普通Git二进制保存，不要求Git LFS。

静态与运行验收边界见[验证记录](../../../work_records/course_04_06/VALIDATION.md)。
