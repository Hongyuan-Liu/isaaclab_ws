from pathlib import Path
import shutil

ROOT = Path('/mnt/data2/home/liuhongyuan/workspace/isaaclab_ws')
projects = [('04_project_basics','cartpole_project'), ('05_robot_assets','g1_asset_basics'), ('06_scene_sensors','g1_scene_basics')]
for topic, name in projects:
    project = ROOT / 'topics' / topic / name
    shutil.rmtree(project / '.git')  # Only the just-generated nested repository.
    # The generator provides broad tooling; retain its metadata and relevant executable scripts.
    for entry, fn in [('train','run_train_cli'), ('play','run_play_cli')]:
        if name == 'cartpole_project':
            (project / 'scripts' / f'{entry}.py').write_text(f'''"""官方{entry}入口；日志归属当前工程。"""

import os
from pathlib import Path

from isaaclab_rl.entrypoints import {fn}

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    raise SystemExit({fn}())
''')
    if name != 'cartpole_project':
        assets = project / 'src' / name / 'assets'
        shutil.copytree(ROOT/'projects/g1_locomotion/src/g1_locomotion/assets/data', assets/'data', dirs_exist_ok=True)
        shutil.copy2(ROOT/'projects/g1_locomotion/src/g1_locomotion/assets/g1.py', assets/'g1.py')
        (assets/'__init__.py').write_text('"""本工程自有的G1资产配置和模型数据。"""\n')

p = ROOT/'topics/04_project_basics/cartpole_project/src/cartpole_project/tasks/balance/config/cartpole/agents/rsl_rl_ppo_cfg.py'
p.write_text(p.read_text().replace('experiment_name = "cartpole_direct"','experiment_name = "cartpole_project"'))

asset_scene = '''"""资产检查场景；固定/浮动基座只改变同一资产的加载配置。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace

from g1_asset_basics.assets.g1 import G1_CFG


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))
'''
p = ROOT/'topics/05_robot_assets/g1_asset_basics/src/g1_asset_basics/scene_cfg.py'
p.write_text(asset_scene)

scene = '''"""平面地形、独立环境原点、G1和两种传感器。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab_physx.sim.spawners.materials import RigidBodyMaterialCfg

from g1_scene_basics.assets.g1 import G1_CFG


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0,
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25)),
    )
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        update_period=0.005, history_length=3, track_air_time=True,
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"], update_period=0.02, debug_vis=False,
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))
'''
(ROOT/'topics/06_scene_sensors/g1_scene_basics/src/g1_scene_basics/scene_cfg.py').write_text(scene)

script = '''"""有限步数的同一物理流程；显示由官方launch_simulation选项控制。"""

import argparse
import json

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import instantiate
from isaaclab_physx.physics import PhysxCfg

from PACKAGE.assets.g1 import JOINT_NAMES
from PACKAGE.scene_cfg import RobotSceneCfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=DEFAULT_ENVS)
    parser.add_argument("--steps", type=int, default=240, help="物理步数；dt=0.005秒。")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=FIXED_DEFAULT)
EXTRA_ARGS
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num_envs与--steps必须大于0")
VALIDATE_ARGS
    return args


def report_robot(robot):
    if robot.num_joints != 29 or set(robot.joint_names) != set(JOINT_NAMES):
        raise RuntimeError("模型关节集合与29DOF资产配置不一致")
    print("fixed_base:", robot.is_fixed_base)
    print("joint_names (runtime order):", json.dumps(robot.joint_names))
    print("body_names:", json.dumps(robot.body_names))
    for name in ("joint_pos", "joint_vel", "joint_stiffness", "joint_damping", "joint_armature",
                 "joint_effort_limits", "joint_vel_limits", "joint_pos_limits", "soft_joint_pos_limits",
                 "body_mass", "body_inertia"):
        value = getattr(robot.data, name).torch
        if not torch.isfinite(value).all():
            raise RuntimeError(f"{name}包含非有限值")
        print(name, "shape=", tuple(value.shape), "env0=", value[0].detach().cpu().tolist())


def main():
    args = parse_args()
    sim_cfg = SimulationCfg(dt=0.005, render_interval=4, device=args.device, physics=PhysxCfg())
    scene_cfg = RobotSceneCfg(num_envs=args.num_envs, env_spacing=3.0)
    scene_cfg.robot.spawn.fix_root_link = args.fixed_base
    with launch_simulation(sim_cfg, args):
        # 仿真运行时启动后才构造SimulationContext和场景运行对象。
        sim = SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(3.0, 3.0, 2.5), target=(0.0, 0.0, 0.7))
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        # 默认根姿态相对副本原点；写入物理后端需要世界位置。
        root_pose = robot.data.default_root_pose.torch.clone()
        root_pose[:, :3] += scene.env_origins
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        scene.reset()
        report_robot(robot)
EXTRA_SETUP
        initial_pose = robot.data.root_pose_w.torch.clone()
        # 目标先进入本地缓冲，write_data_to_sim送往物理后端，step推进，update刷新状态。
        for step in range(args.steps):
            if not sim.is_running():
                raise RuntimeError(f"仿真提前关闭：{step}/{args.steps}步")
            robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_cfg.dt)
EXTRA_STEP
        final_pose = robot.data.root_pose_w.torch
        print("root_pose_w xyzw:", final_pose.detach().cpu().tolist())
        print("root_displacement_m:", (final_pose[:, :3]-initial_pose[:, :3]).detach().cpu().tolist())
        print("max_abs_joint_error_rad:", (robot.data.joint_pos.torch-robot.data.default_joint_pos.torch).abs().max().item())
        print(f"completed_steps={args.steps}, simulated_seconds={args.steps*sim_cfg.dt:.3f}")


if __name__ == "__main__":
    main()
'''
for topic,name,file in [('05_robot_assets','g1_asset_basics','inspect_robot.py'),('06_scene_sensors','g1_scene_basics','inspect_scene.py')]:
    contents = script.replace('PACKAGE',name).replace('DEFAULT_ENVS','1' if name=='g1_asset_basics' else '4').replace('FIXED_DEFAULT','True' if name=='g1_asset_basics' else 'False')
    if name == 'g1_asset_basics':
        for marker in ['EXTRA_ARGS','VALIDATE_ARGS','EXTRA_SETUP','EXTRA_STEP']:
            contents = contents.replace(marker,'')
    else:
        contents = contents.replace('EXTRA_ARGS','    parser.add_argument("--offset-env", type=int, default=0)\n    parser.add_argument("--offset-x", type=float, default=0.25, help="初始化时仅平移选定副本的世界X位置，单位米。")')
        contents = contents.replace('VALIDATE_ARGS','    if not 0 <= args.offset_env < args.num_envs:\n        parser.error("--offset-env超出副本范围")')
        contents = contents.replace('EXTRA_SETUP','''        print("env_origins_m:", scene.env_origins.detach().cpu().tolist())
        # 在物理推进前验证索引写入；物理推进后各浮动副本都可能运动。
        before = robot.data.root_pose_w.torch.clone()
        selected = before[args.offset_env:args.offset_env+1].clone()
        selected[:, 0] += args.offset_x
        robot.write_root_pose_to_sim_index(root_pose=selected, env_ids=[args.offset_env])
        delta = robot.data.root_pose_w.torch - before
        expected = torch.zeros_like(delta)
        expected[args.offset_env, 0] = args.offset_x
        torch.testing.assert_close(delta, expected, rtol=0.0, atol=1.0e-6)
        print("selected_env_write_delta:", delta.detach().cpu().tolist())''')
        contents = contents.replace('EXTRA_STEP','''            if step == 0 or (step+1) % 40 == 0 or step+1 == args.steps:
                forces = scene["contact_forces"].data.net_normal_forces_w.torch
                history = scene["contact_forces"].data.net_normal_forces_w_history.torch
                hits = scene["height_scanner"].data.ray_hits_w.torch
                if not torch.isfinite(forces).all():
                    raise RuntimeError("接触力含非有限值")
                valid = torch.isfinite(hits).all(dim=-1)
                print("step=", step+1, "normal_forces_w=", tuple(forces.shape),
                      "history=", tuple(history.shape), "ray_hits_w=", tuple(hits.shape),
                      "finite_ray_fraction=", valid.float().mean().item(),
                      "max_normal_force_N=", forces.norm(dim=-1).max().item())
                if valid.any():
                    print("ray_hit_z_range_m:", hits[..., 2][valid].min().item(), hits[..., 2][valid].max().item())''')
    (ROOT/'topics'/topic/name/'scripts'/file).write_text(contents)
