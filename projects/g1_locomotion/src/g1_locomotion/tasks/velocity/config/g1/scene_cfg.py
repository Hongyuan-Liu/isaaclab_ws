"""完整速度任务的场景配置：平面地图、G1、地形射线和接触传感器。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.sim.spawners.materials import RigidBodyMaterialCfg

from g1_locomotion.assets.g1 import G1_CFG

# 配置地图生成规则；本例只有平面这一种子地形，各难度等级不会生成不同坡度或台阶。
FLAT_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),                 # 每块子地形沿X、Y各长8 m。
    border_width=20.0,               # 整张地图外围的边界宽度，m。
    num_rows=9,                      # 难度方向有9行。
    num_cols=21,                     # 地形类型方向有21列。
    horizontal_scale=0.1,            # 高度场水平采样间距，m；当前平面不生成高度场起伏。
    vertical_scale=0.005,            # 高度场单个高度单位对应的米数。
    slope_threshold=0.75,            # 高度场转网格时的陡坡处理阈值；当前平面不涉及陡坡。
    difficulty_range=(0.0, 1.0),     # 难度参数范围；实际几何变化还取决于子地形类型。
    use_cache=False,                 # 不读取或写入生成地形的磁盘缓存。
    # proportion是相对权重；只有这一种子地形，生成的各块都为平面。
    sub_terrains={"flat": MeshPlaneTerrainCfg(size=(8.0, 8.0), proportion=0.5)},
)


@configclass
class FlatSceneCfg(InteractiveSceneCfg):
    """组合地形、机器人、传感器和灯光；官方InteractiveSceneCfg还提供环境数量与间距等场景字段。"""

    # 1. 配置所有环境共用的地图及其材质。
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",                  # 地图在USD场景中的路径。
        terrain_type="generator",                   # 使用上方生成器铺地图，而非一个无限平面。
        terrain_generator=FLAT_TERRAIN_CFG,
        max_init_terrain_level=8,                   # 初始最高等级为8，即环境可落在第0至8行。
        collision_group=-1,                         # 全局碰撞对象，允许所有环境与地图接触。
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,                    # 地面静摩擦系数，无单位。
            dynamic_friction=1.0,                   # 地面动摩擦系数，无单位。
            friction_combine_mode="multiply",       # 摩擦系数组合方式：与机器人侧系数相乘。
            restitution_combine_mode="multiply",    # 碰撞恢复系数组合方式：双方系数相乘。
        ),
        # 显示材质设为灰色；只改外观，不改变物理摩擦和反弹。
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25)),
        debug_vis=False,                    # 关闭地形原点等调试标记。
    )

    # 2. 复用G1资产配置，在各环境的Robot节点加载机器人。
    # robot是场景查找名，Robot是USD节点名；两者不要求同名。
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # 3. 配置地形高度扫描器；类似射线测距，不模拟完整激光雷达。
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",  # 附着在躯干连杆上。
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),  # 射线起点相对躯干上移20 m。
        ray_alignment="yaw",  # 跟随位置和偏航，射线保持世界向下，不随躯干侧倾。
        # 网格包含两端点：X有1.6/0.1+1=17个点，Y有1.0/0.1+1=11个点，共187条射线。
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],  # 检测对象限定为地图，不包含机器人。
        update_period=0.02,                 # 配置更新周期为0.02秒仿真时间，对应4个物理步。
        debug_vis=False,                    # 关闭命中点标记，不关闭传感器。
    )

    # 4. 配置机器人各刚体的接触数据与计时；资产配置已开启接触报告。
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",  # 匹配Robot下一层刚体，不匹配内部碰撞形状。
        history_length=3,                       # 保留最近3帧接触力，第0帧为最新。
        track_air_time=True,                    # 启用本次离地、接触持续时间统计，单位s。
        update_period=0.005,                    # 配置更新周期为0.005秒仿真时间，对应一个物理步。
    )

    # 5. 配置共享穹顶光，只影响显示。
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))
