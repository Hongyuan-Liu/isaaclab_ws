"""按manifest核对模型文件的大小和SHA256，再读取USD中的刚体、转动关节与关节系统根节点；不启动仿真。"""

import hashlib
import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

MODEL_DIR = Path(__file__).resolve().parents[1] / 'src/g1_locomotion/assets/data/g1_29dof'


def main():
    manifest = json.loads((MODEL_DIR / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = MODEL_DIR / name
        if path.stat().st_size != expected['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']:
            raise ValueError(f'Model bytes differ from audited source: {name}')
    stage = Usd.Stage.Open(str(MODEL_DIR / 'g1_29dof_rev_1_0.usd'))
    if stage is None:
        raise RuntimeError('USD stage did not open')
    bodies, joints, roots = [], [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            bodies.append({'path': str(prim.GetPath()), 'authored_mass_kg': mass})
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joints.append(prim.GetName())
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
    if len(joints) != 29 or len(bodies) != 30:
        raise ValueError(f'Unexpected model structure: {len(joints)} joints, {len(bodies)} bodies')
    print(json.dumps({'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
                      'up_axis': str(UsdGeom.GetStageUpAxis(stage)),
                      'articulation_roots': roots, 'joint_names_usd_traversal': joints,
                      'bodies': bodies, 'used_layers': [layer.identifier for layer in stage.GetUsedLayers()],
                      'source_commit': manifest['source_commit'],
                      'scope': 'authored USD only; runtime joint order/drives/floating response require simulation'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
