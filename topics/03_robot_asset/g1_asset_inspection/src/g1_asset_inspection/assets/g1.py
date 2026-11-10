"""本地 G1 29DOF 的固定基座检查配置；几何与物理属性来自上游 USD。"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from . import G1_ASSET_INSPECTION_ASSETS_DIR


G1_USD_PATH = G1_ASSET_INSPECTION_ASSETS_DIR / 'g1_29dof/g1_29dof_rev_1_0.usd'

G1_CFG = ArticulationCfg(
    prim_path='/World/Robot',
    spawn=UsdFileCfg(
        usd_path=str(G1_USD_PATH),
        fix_root_link=True,
        # 检查阶段关闭自身碰撞；质量、惯性和碰撞形状继续读取模型。
        articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False)],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={'.*': 0.0},
        joint_vel={'.*': 0.0},
    ),
    actuators={
        # None 表示沿用 USD 驱动增益；不把模型自带数值误当成训练调参结果。
        'all_joints': ImplicitActuatorCfg(joint_names_expr=['.*'], stiffness=None, damping=None),
    },
)
