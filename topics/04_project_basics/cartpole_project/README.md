# cartpole_project

官方External生成的Manager-based Cartpole平衡工程。任务ID为`CartpoleProject-Balance-Cartpole`，默认物理预设为Isaac Sim PhysX。

完整讲解见[专题教程](../docs/创建ManagerBased工程.md)。以下命令均从工作区根目录执行，沿用已有Conda，不重新安装仿真环境。

```bash
conda activate isaaclab-3.0
python -m pip install --no-deps -e topics/04_project_basics/cartpole_project
isaaclab list_envs --keyword CartpoleProject
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 python topics/04_project_basics/cartpole_project/scripts/train.py --task CartpoleProject-Balance-Cartpole --rl_library rsl_rl --num_envs 8 --max_iterations 2 --run_name tutorial_smoke --device cuda:0 --viz none physics=isaacsim_physx
```

`OMNI_KIT_ACCEPT_EULA=yes`表示接受NVIDIA软件许可；选择物理GPU7后，进程内编号为`cuda:0`。`--viz viser`或`--viz kit`在同一流程中开启显示；Kit需要桌面条件。各脚本的选项用`--help`查看。

`scripts/train.py`和`scripts/play.py`直接调用官方`run_train_cli/run_play_cli`，日志归本工程`logs/`。演示前先查看`play.py --help`并指定实际检查点。

工程沿用官方External/src布局。`pyproject.toml`保留生成器的可选依赖与`uv.sources`元数据；当前pip的`--no-deps`安装不消费该表。本工作区将模型作为普通Git二进制保存，不要求Git LFS。

静态与运行验收边界见[验证记录](../../../work_records/course_04_06/VALIDATION.md)。
