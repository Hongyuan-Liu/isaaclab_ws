"""只读核验模型副本与本地上游：依赖、网格、刚体、关节及文件哈希。"""

import hashlib
import json
import math
from pathlib import Path
import subprocess

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils


root = Path(__file__).resolve().parents[2]
source_repo = Path('/home/liuhongyuan/workspace/unitree_rl/unitree_rl_lab/unitree_model')
source_dir = source_repo / 'G1/29dof/usd/g1_29dof_rev_1_0'
model_dir = root / 'topics/03_robot_asset/g1_asset_inspection/src/g1_asset_inspection/assets/data/g1_29dof'
entry = model_dir / 'g1_29dof_rev_1_0.usd'
stage = Usd.Stage.Open(str(entry))
assert stage and UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == 'Z'
layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(entry))
assert len(layers) == 4 and not assets
assert set(unresolved) <= {'OmniPBR.mdl'}, unresolved

files = {}
for layer in layers:
    path = Path(layer.realPath)
    relative = path.relative_to(model_dir)
    content = path.read_bytes()
    assert content == (source_dir / relative).read_bytes(), relative
    # 上游 Git 使用 LFS 时校验 pointer 中的 oid；非 LFS 文件直接比较 blob。
    upstream = subprocess.check_output(['git', '-C', str(source_repo), 'show', f'HEAD:{(source_dir / relative).relative_to(source_repo)}'])
    digest = hashlib.sha256(content).hexdigest()
    if upstream.startswith(b'version https://git-lfs.github.com/spec/v1'):
        assert f'oid sha256:{digest}'.encode() in upstream
    else:
        assert upstream == content
    files[str(relative)] = {'sha256': digest, 'bytes': len(content)}

bodies, joints, articulation_roots = [], [], []
mesh_count = 0
for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
    mesh_count += int(prim.IsA(UsdGeom.Mesh))
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        articulation_roots.append(str(prim.GetPath()))
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        mass_api = UsdPhysics.MassAPI(prim)
        mass = float(mass_api.GetMassAttr().Get())
        inertia = list(mass_api.GetDiagonalInertiaAttr().Get())
        assert math.isfinite(mass) and mass > 0
        assert all(math.isfinite(value) and value > 0 for value in inertia)
        bodies.append({'name': prim.GetName(), 'mass_kg': mass, 'diagonal_inertia_kg_m2': inertia})
    if prim.IsA(UsdPhysics.RevoluteJoint):
        joint = UsdPhysics.RevoluteJoint(prim)
        drive = UsdPhysics.DriveAPI.Get(prim, 'angular')
        limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
        assert all(math.isfinite(value) for value in limits) and limits[0] <= 0 <= limits[1]
        joints.append({'name': prim.GetName(), 'limits_deg': limits,
                       'usd_stiffness': drive.GetStiffnessAttr().Get(),
                       'usd_damping': drive.GetDampingAttr().Get(),
                       'max_force': drive.GetMaxForceAttr().Get()})
assert len(bodies) == 30 and len(joints) == 29 and mesh_count == 50
assert len(articulation_roots) == 1

report = {
    'source_local_path': str(source_dir),
    'source_repository': subprocess.check_output(['git', '-C', str(source_repo), 'remote', 'get-url', 'origin'], text=True).strip(),
    'source_commit': subprocess.check_output(['git', '-C', str(source_repo), 'rev-parse', 'HEAD'], text=True).strip(),
    'source_asset_status': subprocess.check_output(['git', '-C', str(source_repo), 'status', '--porcelain', '--', 'G1/29dof'], text=True),
    'files': files, 'default_prim': str(stage.GetDefaultPrim().GetPath()),
    'meters_per_unit': 1.0, 'up_axis': 'Z', 'external_assets': assets,
    'runtime_shader_dependencies': unresolved, 'articulation_roots': articulation_roots,
    'mesh_count': mesh_count, 'num_bodies': len(bodies), 'num_joints': len(joints),
    'mass_kg': sum(body['mass_kg'] for body in bodies), 'bodies': bodies, 'joints': joints,
}
assert not report['source_asset_status']
(model_dir / 'manifest.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
(root / 'work_records/03_robot_asset/asset_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({key: value for key, value in report.items() if key not in ('bodies', 'joints')}, indent=2, ensure_ascii=False))
