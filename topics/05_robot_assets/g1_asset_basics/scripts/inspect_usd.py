"""直接读取USD中的刚体、关节名称和连接关系，不启动物理仿真。"""

import argparse
from pathlib import Path

from pxr import Usd, UsdPhysics


# 根据脚本位置找到本工程的模型，不依赖运行命令时所在的目录。
DEFAULT_USD_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/g1_asset_basics/assets/data/g1_29dof/g1_29dof_rev_1_0.usd"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd-path", type=Path, default=DEFAULT_USD_PATH, help="USD入口文件路径，默认本例G1模型。")
    args = parser.parse_args()
    if not args.usd_path.is_file():
        parser.error(f"USD文件不存在：{args.usd_path}")

    # 1. 打开入口USD，读取它引用的其他USD内容；不需要创建仿真环境。
    stage = Usd.Stage.Open(str(args.usd_path.resolve()))
    if stage is None:
        raise RuntimeError(f"无法打开USD：{args.usd_path}")

    # 2. 遍历场景节点，按物理类型找刚体和关节，不能把所有节点都当成连杆。
    bodies = []
    joints = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(prim)
        if prim.IsA(UsdPhysics.Joint):
            joints.append(prim)

    # 3. 同时打印名称与完整路径，便于区分不同层级下的同名对象。
    print(f"=== 刚体：{len(bodies)}个 ===")
    for prim in bodies:
        print(f"{prim.GetName()}  path={prim.GetPath()}")

    # 4. 打印各关节及其连接的两个刚体；保留类型，区分转动、移动和固定关节。
    print(f"\n=== 关节：{len(joints)}个 ===")
    for prim in joints:
        joint = UsdPhysics.Joint(prim)
        print(f"{prim.GetName()}  type={prim.GetTypeName()}  path={prim.GetPath()}")
        # body0、body1是USD里连接两端的字段，不表示控制数据中的关节下标。
        for label, relation in (("body0", joint.GetBody0Rel()), ("body1", joint.GetBody1Rel())):
            targets = relation.GetTargets()
            print(f"  {label}: {', '.join(str(path) for path in targets) if targets else '未指定刚体'}")


if __name__ == "__main__":
    main()
