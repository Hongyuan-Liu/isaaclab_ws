"""把工程里的 G1 USD 模型按给定关节角摆好姿态，离线渲染成带光影的透明背景图片，供封面使用。

只依赖工程环境里已有的 pxr、numpy、matplotlib：读出全部可见网格和 29 个转动关节，
按关节链做正运动学，再用画家算法（按深度排序的三角形）和 Lambert 光照渲染。
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
USD = ROOT / "projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/g1_29dof_rev_1_0.usd"

# 腿部取 G1_CFG 的默认站姿（init_state.joint_pos）；手臂在 G1_CFG 里是 0（垂直下垂），
# 这里为了画面自然，让手臂略微前摆、肘部弯曲，只用于插图。
STAND = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3, "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.3, "right_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 0.97, "right_elbow_joint": 0.97,
}


def walk(phase):
    """行走中的一帧：phase 为步态相位（rad），左右腿、左右臂反相摆动，只用于插图。"""
    sl, sr = np.sin(phase), -np.sin(phase)
    q = dict(STAND)
    for side, sw in (("left", sl), ("right", sr)):
        q[f"{side}_hip_pitch_joint"] = -0.15 - 0.38 * sw
        q[f"{side}_knee_joint"] = 0.35 + 0.55 * max(0.0, sw)
        q[f"{side}_ankle_pitch_joint"] = -0.2 - 0.25 * max(0.0, sw) + 0.15 * max(0.0, -sw)
        q[f"{side}_shoulder_pitch_joint"] = 0.25 + 0.45 * sw * -1
    return q


def _mat(gf):
    """Gf 矩阵（行向量约定）转成 numpy 的列向量约定。"""
    return np.array(gf, dtype=float).T


def _quat_mat(q):
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _frame(pos, rot):
    m = np.eye(4)
    m[:3, :3] = _quat_mat(rot)
    m[:3, 3] = np.array(pos, dtype=float)
    return m


def _axis_rot(axis, q):
    c, s = np.cos(q), np.sin(q)
    m = np.eye(4)
    if axis == "X":
        m[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == "Y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0:2, 0:2] = [[c, -s], [s, c]]
    return m


def _load():
    """读出各刚体在静止姿态下的网格（刚体坐标系）和关节链；结果缓存到本目录。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(USD))
    cache = UsdGeom.XformCache()
    root = stage.GetDefaultPrim().GetPath()
    links, verts, faces, kinds = [], [], [], []
    body_world = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in str(prim.GetPath()):
            continue
        link = str(prim.GetPath()).split("/")[2]
        if link not in body_world:
            body_world[link] = _mat(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root.AppendChild(link))))
        rel = np.linalg.inv(body_world[link]) @ _mat(cache.GetLocalToWorldTransform(prim))
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        pts = (rel[:3, :3] @ pts.T).T + rel[:3, 3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        tris, k = [], 0
        for n in counts:  # 扇形三角化
            for j in range(1, n - 1):
                tris.append((idx[k], idx[k + j], idx[k + j + 1]))
            k += n
        name = str(prim.GetPath()).split("/")[-2]
        links.append(link)
        verts.append(pts)
        faces.append(np.array(tris))
        kinds.append(name)
    joints = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(prim)
        joints.append((
            prim.GetName(),
            str(j.GetBody0Rel().GetTargets()[0]).split("/")[-1],
            str(j.GetBody1Rel().GetTargets()[0]).split("/")[-1],
            j.GetAxisAttr().Get(),
            _frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
            _frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()),
        ))
    return links, verts, faces, kinds, joints


_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _load()
    return _MODEL


def _link_world(q, root):
    q = {**STAND, **(q or {})}
    joints = model()[4]
    world = {"pelvis": root}
    pending = list(joints)
    while pending:  # 从骨盆出发沿关节链求各刚体位姿
        rest = []
        for name, b0, b1, axis, a0, a1 in pending:
            if b0 in world:
                world[b1] = world[b0] @ a0 @ _axis_rot(axis, q.get(name, 0.0)) @ np.linalg.inv(a1)
            else:
                rest.append((name, b0, b1, axis, a0, a1))
        pending = rest
    return world


def posed_triangles(q=None, root=np.eye(4)):
    """按关节角 q（关节名 → rad，缺省用默认站姿）求出世界坐标系下的全部三角形，以及每个三角形的部件名。"""
    links, verts, faces, kinds, _ = model()
    world = _link_world(q, root)
    tri_list, kind_list = [], []
    for link, v, f, kind in zip(links, verts, faces, kinds):
        m = world[link]
        w = (m[:3, :3] @ v.T).T + m[:3, 3]
        tri_list.append(w[f])
        kind_list += [kind] * len(f)
    return np.concatenate(tri_list), np.array(kind_list)


# 配色：机身浅灰白，关节外壳与手部深灰，头部面罩近黑。
BODY = np.array([0.86, 0.88, 0.91])
DARK = np.array([0.20, 0.22, 0.26])
VISOR = np.array([0.06, 0.07, 0.09])


def _base_color(kind):
    if "rubber_hand" in kind or "wrist" in kind or "ankle_roll" in kind:
        return DARK
    if "head" in kind:
        return VISOR
    if "hip_roll" in kind or "hip_yaw" in kind or "shoulder_roll" in kind or "waist" in kind:
        return np.array([0.30, 0.33, 0.38])
    return BODY


def render(q=None, azim=-35, elev=8, size_px=900, root=np.eye(4), rim=(0.45, 0.75, 1.0), out=None, marks=()):
    """渲染一张透明背景的 RGBA 图片（numpy 数组，高 × 宽 × 4），机器人居中、高度占满图片。

    marks：要标注的刚体名，返回它们的原点在图片中的位置（0～1，原点在左下角）。

    azim、elev：观察方向的方位角和仰角（度）；rim：背光边缘的颜色，让机器人在深色背景上更立体。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    tris, kinds = posed_triangles(q, root)
    a, e = np.radians(azim), np.radians(elev)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # 指向观察者
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    facing = n @ view
    n[facing < 0] *= -1  # 网格法向不保证一致，统一翻向观察者
    key = np.array([0.4, -0.6, 0.7])
    key /= np.linalg.norm(key)
    fill = np.array([-0.7, 0.3, 0.2])
    fill /= np.linalg.norm(fill)
    diffuse = 0.55 * np.clip(n @ key, 0, 1) + 0.18 * np.clip(n @ fill, 0, 1) + 0.32
    rim_w = np.clip(1 - np.abs(n @ view), 0, 1) ** 3 * 0.55
    half = n @ ((key + view) / np.linalg.norm(key + view))
    spec = np.clip(half, 0, 1) ** 40 * 0.35
    base = np.array([_base_color(k) for k in np.unique(kinds)])
    lut = dict(zip(np.unique(kinds), base))
    col = np.array([lut[k] for k in kinds])
    col = col * diffuse[:, None] + spec[:, None] + rim_w[:, None] * np.array(rim)
    col = np.clip(col, 0, 1)
    p2 = np.stack([tris @ right, tris @ up], axis=-1)
    depth = (tris @ view).mean(axis=1)
    order = np.argsort(depth)
    lo, hi = p2.reshape(-1, 2).min(0), p2.reshape(-1, 2).max(0)
    pad = 0.02 * (hi - lo).max()
    w_in = (hi[0] - lo[0] + 2 * pad) / (hi[1] - lo[1] + 2 * pad) * 6
    fig = plt.figure(figsize=(w_in, 6), dpi=size_px / 6)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_collection(PolyCollection(p2[order], facecolors=col[order], edgecolors=col[order], linewidths=0.15,
                                     antialiased=True))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    if out:
        plt.imsave(out, img)
    pos = {}
    if marks:
        world = _link_world(q, root)
        for name in marks:
            o = world[name][:3, 3]
            u = (o @ right - lo[0] + pad) / (hi[0] - lo[0] + 2 * pad)
            v = (o @ up - lo[1] + pad) / (hi[1] - lo[1] + 2 * pad)
            pos[name] = (u, v)
    return img, pos


if __name__ == "__main__":
    import sys

    render(out=sys.argv[1] if len(sys.argv) > 1 else "g1_preview.png")


_RENDERS = {}


def place(ax, x, y, h, q=None, azim=-35, elev=8, px=None, z=6, alpha=1.0, marks=()):
    """把渲染图放进 matplotlib 坐标轴：(x, y) 是脚底中点，h 是高度（坐标轴单位）。

    返回 marks 中各刚体原点在坐标轴里的位置。同样参数的渲染结果会复用。
    """
    px = px or max(200, int(h * 260))
    key = (tuple(sorted((q or {}).items())), azim, elev, px, tuple(marks))
    if key not in _RENDERS:
        _RENDERS[key] = render(q, azim=azim, elev=elev, size_px=px, marks=marks)
    img, pos = _RENDERS[key]
    w = h * img.shape[1] / img.shape[0]
    lim = ax.get_xlim(), ax.get_ylim()
    ax.imshow(img, extent=(x - w / 2, x + w / 2, y, y + h), zorder=z, alpha=alpha, interpolation="antialiased")
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    return {k: (x - w / 2 + u * w, y + v * h) for k, (u, v) in pos.items()}
