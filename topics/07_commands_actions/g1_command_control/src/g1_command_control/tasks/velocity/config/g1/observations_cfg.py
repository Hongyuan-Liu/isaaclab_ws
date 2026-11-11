"""观测配置：控制所需的最小单帧输入；专题08再展开噪声与历史。"""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg


def joint_selection():
    """独立选择配置，避免多个观测项共享可变的解析索引。"""
    return SceneEntityCfg("robot")


@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": joint_selection()}, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)
    )
    joint_vel_rel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": joint_selection()},
        scale=0.05,
        noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5),
    )
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = 0
        self.history_order = "term"
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class CriticObservationsCfg(ObservationGroupCfg):
    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": joint_selection()})
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": joint_selection()}, scale=0.05)
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = 0
        self.history_order = "term"
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class ObservationsCfg:
    policy: PolicyObservationsCfg = PolicyObservationsCfg()
    critic: CriticObservationsCfg = CriticObservationsCfg()
