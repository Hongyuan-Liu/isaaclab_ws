# g1_standing_env

本地浮动基座G1的Manager-based站立环境，双腿12维位置残差动作、80维观测、奖励/终止/重置和速度扰动。仅做环境交互验证，PPO在后续专题。

完整讲解和运行见[专题06：把G1站立写成强化学习环境](../docs/把G1站立写成强化学习环境.md)。任务在本包tasks/standing，入口scripts/check_env.py，支持可选官方Viser。
