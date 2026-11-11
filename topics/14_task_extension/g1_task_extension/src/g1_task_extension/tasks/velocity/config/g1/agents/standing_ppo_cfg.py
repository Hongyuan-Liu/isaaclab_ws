"""站立与速度任务独立保存日志，防止latest误选。"""
from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import G1PPORunnerCfg


@configclass
class G1StandingPPORunnerCfg(G1PPORunnerCfg):
    experiment_name = "g1_task_extension_standing"
