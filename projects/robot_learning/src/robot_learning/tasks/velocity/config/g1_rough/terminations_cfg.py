"""终止：超时截断、过度倾斜、躯干持续触地；不用世界系绝对高度，地形低洼处也能正常开局。"""

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from ... import mdp as task_mdp


@configclass
class TerminationsCfg:
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)
    tilt = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    illegal_contact = TerminationTermCfg(
        func=task_mdp.illegal_reset_contact,
        time_out=False,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"),
            "threshold": 1.0,
            "episode_length_threshold": 5,
        },
    )
