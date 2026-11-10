# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole 平衡任务的完整环境配置。

目标：给小车施加水平推力，使杆尽量保持竖直，小车不越界。
阅读顺序：场景 → 动作/观测 → 重置 → 奖励/结束条件 → 文件末尾的组合配置。
这里声明的是配置；运行入口创建 ManagerBasedRLEnv 后，才由场景和管理器执行。
以下用 N 表示并行环境副本数，每个副本包含一套小车倒立摆。
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
# 下列 Term/Group 都是官方配置类型，别名只是缩短写法，不是运行中的管理器。
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

# 本工程的任务函数入口：包含自定义 joint_pos_target_l2，以及复用的官方任务接口。
from ... import mdp

##
# 复用官方 Cartpole 资产配置：模型、初始状态和驱动参数。
##

from isaaclab_assets.robots.cartpole import CARTPOLE_CFG  # isort:skip


# configclass：将类中的声明整理为配置字段，支持实例化、继承和参数覆盖。
@configclass
class BalancePhysicsCfg(PresetCfg):
    """可选物理后端预设，由启动命令的 physics=... 选择。"""

    # PresetCfg：把多份配置组织成可按名称选择的预设，这里列出物理后端的备选配置。
    # physics=isaacsim_physx 选择第一项；只使用被选中的后端，不会同时启动全部后端。
    isaacsim_physx: PhysxCfg = PhysxCfg()  # Isaac Sim内的PhysX，参数沿用官方默认值。
    ovphysx: OvPhysxCfg = OvPhysxCfg()     # 独立OvPhysX后端，参数沿用官方默认值。
    # PhysxAutoCfg：按启动方式选择具体PhysX后端；两个参数分别提供可选后端的配置。
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)

    # NewtonCfg：Newton物理后端配置；solver_cfg指定使用哪种求解器及其参数。
    # 本项选用MuJoCo Warp求解器；这些参数仅在选择newton_mjwarp时生效。
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=5,                    # 每副本约束容量，这里为5，不是关节数量。
            nconmax=3,                  # 每副本接触点容量，这里为3。
            cone="pyramidal",           # 摩擦锥类型；这里采用棱锥近似。
            impratio=1,                 # 摩擦/法向约束的阻抗比；这里为1，无量纲。
            integrator="implicitfast",  # 时间积分方法；这里选择implicitfast。
        ),
        num_substeps=1,       # 每物理步的Newton求解子步数；这里为1。
        debug_mode=False,     # 是否启用求解器调试；这里关闭。
        use_cuda_graph=True,  # 是否使用CUDA Graph减少GPU提交开销；这里开启。
    )
    # 同一Newton后端的另一份预设，solver_cfg改用Kamino求解器。
    newton_kamino: NewtonCfg = NewtonCfg(
        # sparse_jacobian：是否使用稀疏雅可比矩阵表示约束；这里开启。
        solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True),
        debug_mode=False,     # 关闭求解器调试。
        use_cuda_graph=True,  # 开启CUDA Graph。
    )
    # default：未指定预设时的选择；模板默认Newton，本教程命令显式选择isaacsim_physx。
    default: NewtonCfg = newton_mjwarp


##
# 场景：规定需要创建哪些物体，由 InteractiveScene 负责加载。
##


@configclass
class BalanceSceneCfg(InteractiveSceneCfg):
    """小车倒立摆场景配置。"""

    # AssetBaseCfg：基础资产配置，用来指定场景对象的路径、创建方式和初始位姿。
    # 这里配置一张全局地面，供所有环境副本共用。
    ground = AssetBaseCfg(
        # prim_path：对象在USD场景树中的路径，不是磁盘文件路径。
        # "/World/ground"表示在/World节点下创建名为ground的地面对象。
        prim_path="/World/ground",
        # spawn：指定对象的创建配置，由框架在创建场景时执行。
        # 这里传入GroundPlaneCfg，加载官方默认地面资源，包含可见网格和碰撞平面。
        # size：(X方向长度, Y方向长度)，单位m；这里可见地面为100m×100m。
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # ArticulationCfg：带关节机构的配置；CARTPOLE_CFG是官方提供的小车倒立摆配置。
    # replace：复制配置并修改指定字段；这里保留官方模型、初始姿态与驱动，只替换场景路径。
    # prim_path中的{ENV_REGEX_NS}表示各环境副本的路径，Robot是每个副本下的机构节点名。
    # 例如副本0对应/World/envs/env_0/Robot，因此每个副本都有自己的一套小车和杆。
    robot: ArticulationCfg = CARTPOLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 再用AssetBaseCfg配置一盏全局穹顶光，为所有副本提供照明。
    dome_light = AssetBaseCfg(
        # prim_path：灯光的场景路径；这里在/World下创建名为DomeLight的对象。
        prim_path="/World/DomeLight",
        # spawn：灯光的创建配置；DomeLightCfg表示穹顶光。
        # color：(红,绿,蓝)颜色分量；(0.9,0.9,0.9)表示接近白色。
        # intensity：灯光强度；这里设为500，影响照明亮度，不参与物理计算。
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# 任务交互规则：配置声明管理项，环境在对应阶段调用管理器执行。
##


@configclass
class ActionsCfg:
    """动作配置：每个副本输入一个动作，控制小车的水平推力。"""

    # JointEffortActionCfg：将输入动作转换为关节力/力矩目标的官方配置。
    # 本例只控制一个滑动关节，动作张量形状为(N,1)，转换后的力目标单位为N。
    joint_effort = mdp.JointEffortActionCfg(
        asset_name="robot",              # 场景中的资产名；这里选择前面定义的robot。
        joint_names=["slider_to_cart"],  # 受控关节名列表；这里选择小车的滑动关节。
        scale=100.0,                     # 动作缩放系数；输入0.5对应50N前馈力目标。
    )
    # 未指定offset，默认加0；未指定clip，不在此动作项中额外裁剪。
    # 目标由ActionManager应用，实际响应还受资产驱动与物理限制影响。


@configclass
class ObservationsCfg:
    """观测配置：规定策略能够读取哪些状态。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """policy 组：两关节的位置偏差与速度偏差，共 4 维。"""

        # ObsGroup：一组观测的配置；ObsTerm：组内一项观测的配置。
        # func：读取状态的函数，由ObservationManager调用；这里只保存函数引用。
        # joint_pos_rel返回q-q_default；默认选择robot的全部关节，每副本得到2个值。
        # 小车位置单位m，杆角度单位rad；各列按运行时关节顺序排列。
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        # joint_vel_rel返回速度减默认速度；同样每副本2个值，单位分别为m/s、rad/s。
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self) -> None:
            # __post_init__：配置对象创建后设置附加选项，不在这里读取仿真状态。
            self.enable_corruption = False  # 是否启用观测噪声；这里关闭。
            self.concatenate_terms = True   # 是否拼接各项；这里按位置、速度顺序拼成(N,4)。

    # policy：观测组的名字；环境通过observations["policy"]返回这组数据。
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """重置事件：初始化或回合结束时，随机设置选中副本的关节状态。"""

    # EventTerm：事件配置，指定执行什么函数、何时执行、传入哪些参数。
    # 这里用官方reset_joints_by_offset，在默认关节位置/速度上加均匀随机偏移，
    # 按关节限制裁剪后写入物理状态；只修改本次需要重置的副本。
    reset_cart_position = EventTerm(
        func=mdp.reset_joints_by_offset,  # 事件函数；这里随机设置关节位置和速度。
        mode="reset",                     # 触发阶段；这里在初次初始化和回合重置时执行。
        # params：传给事件函数的关键字参数，下面三个键对应函数的三个参数。
        params={
            # asset_cfg：选择要修改的资产和关节；SceneEntityCfg是官方实体选择配置。
            # "robot"选择场景中的robot，joint_names选择小车关节，名称由管理器解析为索引。
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "position_range": (-1.0, 1.0),  # 位置偏移采样范围；这里为[-1,1]m。
            "velocity_range": (-0.5, 0.5),  # 速度偏移采样范围；这里为[-0.5,0.5]m/s。
        },
    )

    # 同一种重置方式，改为选择杆关节，设置其初始角度和角速度。
    reset_pole_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "position_range": (-0.25 * math.pi, 0.25 * math.pi),  # 角度偏移范围，单位rad；这里为±45°。
            "velocity_range": (-0.25 * math.pi, 0.25 * math.pi),  # 角速度偏移范围，单位rad/s。
        },
    )


@configclass
class RewardsCfg:
    """奖励配置：管理器按权重累加各项，再乘环境步长得到本步奖励。"""

    # RewTerm：奖励项配置；func计算原始量，weight指定权重，params提供函数参数。
    # 各函数返回(N,)张量；正权重鼓励、负权重惩罚，再由RewardManager乘环境步长。
    # 本例本步reward = (1/60) × 各项加权值之和，weight本身不是该步的奖励值。

    # is_alive：未失败时返回1；weight=1鼓励存活，单独这一项每步贡献1/60。
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    # is_terminated：失败时返回1；weight=-2惩罚失败，单纯超时不算失败。
    terminating = RewTerm(func=mdp.is_terminated, weight=-2.0)

    # 本工程mdp/rewards.py中的函数：计算选中关节相对目标角度的平方误差。
    pole_pos = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-1.0,  # 误差项的权重；负号使角度误差越大，奖励越低。
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "target": 0.0,  # 目标角度，单位rad；这里0表示杆竖直。
        },
    )
    # joint_vel_l1：对选中关节的速度取绝对值并求和；本项惩罚小车移动过快。
    cart_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.01,  # 小车速度惩罚权重；原始速度单位为m/s。
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"])},
    )
    # 同一个官方速度函数，选择杆关节，用于减少杆的摆动。
    pole_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.005,  # 杆角速度惩罚权重；原始角速度单位为rad/s。
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"])},
    )


@configclass
class TerminationsCfg:
    """结束条件：超时或小车越界；结束后由环境自动重置对应副本。"""

    # DoneTerm：结束条件配置；func返回每个副本是否结束的布尔值，形状为(N,)。
    # time_out：是否将该条件归类为超时；True对应truncated，默认False对应terminated。
    time_out = DoneTerm(
        func=mdp.time_out,  # 检查回合步数是否达到上限，上限由episode_length_s换算。
        time_out=True,      # 本项归类为超时；这里只分类，布尔值本身不表示时长。
    )
    # 小车越界属于失败；环境会自动重置结束的副本，其他副本继续自己的回合。
    cart_out_of_bounds = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "bounds": (-3.0, 3.0),  # 允许的关节位移范围，单位m；小车超出[-3,3]即失败。
        },
    )
    # 本例没有设置杆倾斜角度的结束阈值，杆偏离竖直通过奖励项惩罚。


##
# 完整环境配置：把场景与任务交互规则交给 ManagerBasedRLEnv。
##


@configclass
class BalanceEnvCfg(ManagerBasedRLEnvCfg):
    """小车倒立摆环境配置；默认使用官方 ManagerBasedRLEnv 环境类。"""

    # ManagerBasedRLEnvCfg：官方环境配置基类；继承的class_type指向ManagerBasedRLEnv。
    # 运行入口使用这份配置创建环境，环境再创建场景及动作、观测、奖励等管理器。
    # scene：场景配置；num_envs是副本数，这里默认4096，运行命令可覆盖为4。
    # env_spacing：副本原点的间距，单位m；这里为4m，各副本对应批量张量的一行。
    scene: BalanceSceneCfg = BalanceSceneCfg(num_envs=4096, env_spacing=4.0)

    # 各字段分别选择前面定义的配置类，由对应管理器读取并执行。
    observations: ObservationsCfg = ObservationsCfg()  # 观测组成；这里为4维policy组。
    actions: ActionsCfg = ActionsCfg()                 # 动作转换；这里为小车的一维推力动作。
    events: EventCfg = EventCfg()                      # 事件；这里为小车和杆的随机重置。
    rewards: RewardsCfg = RewardsCfg()                 # 评分规则；这里组合存活、误差和速度等项。
    terminations: TerminationsCfg = TerminationsCfg()  # 结束规则；这里为超时或小车越界。

    def __post_init__(self) -> None:
        """配置对象创建后，补充时间步、观察视角与物理后端设置。"""
        # decimation：每次环境交互推进多少个物理子步；这里2个子步共用同一动作。
        # episode_length_s：单回合的仿真时长上限；这里为5秒，各副本分别计数。
        self.decimation = 2
        self.episode_length_s = 5

        # default_visualizer_cfg：默认显示配置；VisualizerCfg中的eye指定相机世界位置。
        # eye=(x,y,z)，单位m；这里相机位于(8,0,5)，仅设置视角，显示开关由--viz选择。
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(8.0, 0.0, 5.0))

        # dt：物理步长，单位s；这里为1/120秒，每仿真秒计算120个物理步。
        # 环境步长=dt×decimation=1/60秒，所以5秒回合对应最多300个环境步。
        self.sim.dt = 1 / 120
        # render_interval：显示刷新的物理步间隔；这里与decimation相同，每2个物理步刷新。
        self.sim.render_interval = self.decimation
        # physics：物理后端配置；这里提供BalancePhysicsCfg中的候选预设供启动时选择。
        self.sim.physics = BalancePhysicsCfg()
        # 上述时间均为仿真时间，与程序实际运行耗时不要求同步。
