"""场景：粗糙地形、G1、躯干高度扫描器、接触传感器和灯光。"""

import copy

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass, replace
from isaaclab_physx.sim.spawners.materials import RigidBodyMaterialCfg

from robot_learning.assets.g1 import G1_CFG

# 官方粗糙地形的六种子地形，比例改为 20 列里 4/3/4/6/2/1 列：粗糙地面是摔倒的大头，从几乎不摔的下台阶、
# 下坡各让出 1 列给它（见 docs/问题与修复记录.md 第 18 条）。课程模式下按比例分列，不是随机抽样。
TERRAINS_CFG = copy.deepcopy(ROUGH_TERRAINS_CFG)
for _name, _p in zip(TERRAINS_CFG.sub_terrains, (0.2, 0.15, 0.2, 0.3, 0.1, 0.05), strict=True):
    TERRAINS_CFG.sub_terrains[_name].proportion = _p


@configclass
class RoughSceneCfg(InteractiveSceneCfg):
    # 官方粗糙地形：台阶、倒台阶、随机方块、随机起伏、正/倒斜坡；行方向为难度，供地形课程使用。
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TERRAINS_CFG,
        max_init_terrain_level=TERRAINS_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # 射线起点在躯干上方 20 m，网格只随偏航旋转、方向始终竖直向下；17×11=187 条，x 变化最快。
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        history_length=3,
        track_air_time=True,
        update_period=0.005,
    )

    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))
