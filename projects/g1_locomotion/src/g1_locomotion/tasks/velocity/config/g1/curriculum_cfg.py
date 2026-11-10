"""课程配置：地形等级与线速度范围的调整规则。"""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel

from ... import mdp as task_mdp


@configclass
class CurriculumCfg:
    terrain = CurriculumTermCfg(func=terrain_levels_vel)
    velocity = CurriculumTermCfg(
        func=task_mdp.lin_vel_cmd_levels,
        params={
            "command_name": "base_velocity",
            "reward_name": "track_linear",
            "threshold": 0.8,
            "increment": 0.1,
        },
    )
