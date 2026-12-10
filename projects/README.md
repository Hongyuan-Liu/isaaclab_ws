# 独立开发工程

- [G1 Locomotion](g1_locomotion/README.md)：G1 29DOF 平地速度跟踪，采用 Isaac Lab 3.0 官方 External、Manager-based 和 RSL-RL 入口；包含训练、续训、Viser 回放及官方策略网络导出。
- [robot_learning](robot_learning/README.md)：机器人学习工程，当前任务为 G1 29DoF 粗糙地形速度跟踪（地形高度扫描、地形课程），并导出 sim2sim 所需的部署配置与试验场。
- [mujoco_sim2sim](mujoco_sim2sim/README.md)：在 MuJoCo 4.x 中运行 robot_learning 导出的策略，与 Isaac 逐项对照、录制视频或交互运行；不依赖 Isaac Lab。

各工程自行保存资源、任务配置和运行产物，使用各自独立的 uv 环境（`.venv`）。专题教程仍在 [topics](../topics/IsaacLab基础探究/README.md)。
