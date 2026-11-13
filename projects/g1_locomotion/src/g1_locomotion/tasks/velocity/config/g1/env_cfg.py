"""环境配置入口：组合各职责配置，设置仿真时间和play模式。"""

from isaaclab_visualizers.viser import ViserVisualizerCfg

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .curriculum_cfg import CurriculumCfg
from .events_cfg import EventsCfg
from .observations_cfg import ObservationsCfg
from .rewards_cfg import RewardsCfg
from .scene_cfg import FlatSceneCfg
from .terminations_cfg import TerminationsCfg


@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    """组合G1速度跟踪任务的完整环境配置，由官方入口据此创建并运行环境。

    官方ManagerBasedRLEnvCfg规定下面的字段名；框架按这些字段读取配置，创建场景和各管理器。
    本文件负责组合各模块、设置仿真节奏和演示配置；具体奖励、动作等规则在各自配置文件中定义。
    """

    # scene：配置环境数量、机器人、地形、传感器和灯光；FlatSceneCfg由本工程scene_cfg.py定义。
    # num_envs=4096表示并行运行4096个环境，每个环境有一台G1。
    # env_spacing是规则网格布局的原点间距(m)；本例使用生成地形，实际原点由地形块位置决定，不保证相隔2.5 m。
    scene: FlatSceneCfg = FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()              # 目标：生成前后、侧向和转向目标速度。
    actions: ActionsCfg = ActionsCfg()                 # 控制：将策略输出缩放、加默认角度偏置，得到关节目标角度。
    observations: ObservationsCfg = ObservationsCfg()  # 输入：配置策略网络与价值网络读取哪些数据及如何处理。
    rewards: RewardsCfg = RewardsCfg()                 # 评价：配置奖励函数、参数和权重。
    terminations: TerminationsCfg = TerminationsCfg()  # 结束：配置超时、根部过低、倾斜过大的回合结束条件。
    events: EventsCfg = EventsCfg()                    # 事件：配置启动随机化、回合重置和定时推扰。
    curriculum: CurriculumCfg = CurriculumCfg()        # 课程：配置地形等级和目标速度范围如何随训练表现调整。

    def __post_init__(self):
        """配置对象创建后，设置各模块共同使用的仿真参数；此处不启动仿真。"""
        self.seed = 42                                      # 环境随机种子，用于初态、物理参数、命令等随机采样。

        # decimation控制一个环境步包含多少个物理步；同一个策略动作在这4个物理步中持续使用。
        self.decimation = 4
        self.episode_length_s = 20.0                        # 每个环境的最大回合时长，单位为仿真秒，提前失败时可以更早结束。
        self.sim.dt = 0.005                                 # 每个物理步推进0.005秒仿真时间，即物理计算频率200 Hz。
        # 每个环境步推进4×0.005=0.02秒，策略每秒仿真时间决策50次；20秒回合最多1000个环境步。
        self.sim.render_interval = self.decimation          # 可视化启用时，每4个物理步安排一次显示更新。

        # 官方PhysxCfg配置PhysX物理后端；这里将记录刚体碰撞表面接触区域的缓冲容量设为327680。
        # 这是接触计算的存储容量，不是物理步数或求解迭代次数。
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)

        # 将仿真默认接触材质设置为地形使用的材质；机器人材质随机化仍由events_cfg.py负责。
        self.sim.physics_material = self.scene.terrain.physics_material

        # 官方ViserVisualizerCfg配置浏览器可视化，作为本任务默认查看器；官方CLI的--viz可覆盖选择。
        # 训练使用--viz none时关闭可视化，不影响物理计算和策略训练。
        self.sim.visualizer_cfgs = ViserVisualizerCfg()

        # 禁用环境专用的Kit控制窗口，不关闭Viser可视化。
        self.ui_window_class_type = None

        # 控制地形生成器是否按课程难度组织地形：True按等级生成，False随机生成。
        # 存在terrain课程项则启用；本例地形块全为平地，启用后也不会产生地面起伏。
        self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain is not None

    def play_mode(self):
        """修改策略演示使用的环境配置，由官方play入口按其配置流程调用；此处不加载权重或推进仿真。"""
        # 本实现保留宇树演示配置的行为：缩小环境规模、扩大命令范围，观测噪声和事件配置仍保留。
        # 没有调用父类play_mode，因此不会执行父类默认的关闭观测噪声操作。
        self.scene.num_envs = 32                            # 演示使用32个并行环境，降低计算和显示开销。
        self.scene.terrain.terrain_generator.num_rows = 2   # 地形地图改为2行。
        self.scene.terrain.terrain_generator.num_cols = 10  # 每行10个地形块，共20块，由32个环境使用。
        # 将命令的当前采样范围直接改为limit_ranges：前后(-0.5, 1.0) m/s、侧向(-0.3, 0.3) m/s，
        # 转向(-0.2, 0.2) rad/s；不再从训练开始时的较小命令范围演示。
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
