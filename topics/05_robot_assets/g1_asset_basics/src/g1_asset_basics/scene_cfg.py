"""G1实验场景：地面、机器人和灯光。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace

from g1_asset_basics.assets.g1 import G1_CFG


# InteractiveSceneCfg提供num_envs、env_spacing等通用场景设置。
@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """场景对象配置；环境数量和间距由inspect_robot.py创建配置时传入。"""

    # 创建平面地面，放在/World/ground，所有并行环境共用。
    # AssetBaseCfg配置场景资源，GroundPlaneCfg指定生成平面地面。
    ground = AssetBaseCfg(
        prim_path="/World/ground",           # 地面在USD场景中的路径。
        spawn=sim_utils.GroundPlaneCfg(),    # 创建平面地面，默认可见尺寸为100×100 m。
    )

    # 复制G1配置，在每个并行环境下创建名为Robot的节点。
    # robot是场景字段名，运行时用scene["robot"]取得机器人。
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    # 创建照亮整个场景的穹顶灯，所有并行环境共用。
    light = AssetBaseCfg(
        prim_path="/World/Light",                        # 灯光在USD场景中的路径。
        spawn=sim_utils.DomeLightCfg(intensity=750.0),   # 灯光强度为750，值越大越亮。
    )
