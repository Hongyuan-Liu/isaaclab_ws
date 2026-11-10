"""声明多副本 G1 和全局地面/光源；创建工作交给 InteractiveScene。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass, replace

from g1_parallel_scene.assets.g1 import G1_CFG


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    # 全局资产不使用环境路径宏，因此只创建一份。
    ground = AssetBaseCfg(
        prim_path='/World/Ground',
        spawn=sim_utils.GroundPlaneCfg(
            size=(20.0, 20.0),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0),
        ),
    )
    # 每个环境一台机器人；场景会展开路径并完成构造和复制。
    robot: ArticulationCfg = replace(G1_CFG, prim_path='{ENV_REGEX_NS}/Robot')
    light = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=1000.0))
