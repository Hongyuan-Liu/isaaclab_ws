# g1_scene_basics

G1并行场景、共享平面、材质、接触历史和向下射线基础检查工程。没有Gym任务ID，不训练策略。

完整讲解见[专题教程](../docs/组织场景与读取传感器.md)。以下命令均从工作区根目录执行，沿用已有Conda，不重新安装仿真环境。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/06_scene_sensors/g1_scene_basics
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/06_scene_sensors/g1_scene_basics/scripts/inspect_scene.py --num_envs 4 --steps 240 --no-fixed-base --offset-env 0 --offset-x 0.25 --device cuda:0 --viz none
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可；选择物理GPU7后，进程内编号为`cuda:0`。`--viz viser`或`--viz kit`在同一流程中开启显示；Kit需要桌面条件。各脚本的选项用`--help`查看。

脚本先检查单环境状态写入，再读取接触与射线。模型及依赖属于本工程，不跨专题导入。

工程沿用官方External/src布局。`pyproject.toml`保留生成器的可选依赖与`uv.sources`元数据；当前pip的`--no-deps`安装不消费该表。本工作区将模型作为普通Git二进制保存，不要求Git LFS。

静态与运行验收边界见[验证记录](../../../work_records/course_04_06/VALIDATION.md)。
