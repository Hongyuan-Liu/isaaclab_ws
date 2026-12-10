"""观测：策略看本体状态、命令、上一步动作和 187 点地形扫描；价值网络额外看机体线速度。"""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from ... import mdp as task_mdp


def robot():
    return SceneEntityCfg("robot")


def scanner():
    return SceneEntityCfg("height_scanner")


@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    """单帧 3+3+3+29+29+29+187=283 维，5 帧历史共 1415 维。"""

    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": robot()}, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)
    )
    joint_vel_rel = ObservationTermCfg(
        func=mdp.joint_vel_rel, params={"asset_cfg": robot()}, scale=0.05, noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5)
    )
    last_action = ObservationTermCfg(func=mdp.last_action)
    height_scan = ObservationTermCfg(
        func=task_mdp.safe_height_scan,
        params={"sensor_cfg": scanner()},
        noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1),
        clip=(-1.0, 5.0),
    )

    def __post_init__(self):
        self.history_length = 5
        self.history_order = "term"  # 每项连续 5 帧（旧→新），再拼下一项
        self.concatenate_terms = True
        self.enable_corruption = True


@configclass
class CriticObservationsCfg(ObservationGroupCfg):
    """在策略观测前加 3 维机体线速度，不加噪声。"""

    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": robot()})
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": robot()}, scale=0.05)
    last_action = ObservationTermCfg(func=mdp.last_action)
    height_scan = ObservationTermCfg(func=task_mdp.safe_height_scan, params={"sensor_cfg": scanner()}, clip=(-1.0, 5.0))

    def __post_init__(self):
        self.history_length = 5
        self.history_order = "term"
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class ObservationsCfg:
    policy: PolicyObservationsCfg = PolicyObservationsCfg()
    critic: CriticObservationsCfg = CriticObservationsCfg()
