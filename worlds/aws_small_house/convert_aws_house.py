"""Convert the AWS RoboMaker small house (Gazebo SDF + COLLADA) into a MuJoCo scene.

    python convert_aws_house.py                 # ceiling in geom group 4 (hidden in the viewer)
    python convert_aws_house.py --ceiling keep  # ceiling visible like the other geoms
    python convert_aws_house.py --ceiling remove
    python -m mujoco.viewer --mjcf house.xml

How it works
  1. small_house.world lists <model> entries: an <include> (which model) + a <pose> (where).
  2. Each model's model.sdf has <visual> and <collision> meshes (COLLADA .DAE), each with an
     optional <pose> and <scale>, inside a <link> that may also have a <pose>.
  3. Visual meshes: every COLLADA primitive is written as its own OBJ, because MuJoCo allows one
     material (texture or colour) per geom. All poses are baked into the vertices (world frame),
     so the MJCF needs no euler angles at all.
  4. Collision meshes: MuJoCo collides with the CONVEX HULL of a mesh. A whole house wall mesh is
     concave, its hull would fill the house. So each collision mesh is split into connected
     pieces: flat pieces (wall panels) become thin boxes, small solid pieces (furniture) become
     convex hulls, and large concave pieces (L-shaped walls) are cut into flat patches -> thin boxes.
  5. COLLADA files use centimetres in most models: <unit meter="0.01"> is applied per file.
"""

import argparse
import os
import re
import shutil
import xml.etree.ElementTree as ET

import collada
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
AWS = os.path.join(HERE, "..", "..", "third_party", "aws-robomaker-small-house-world")  # setup.sh clones it
MODELS = os.path.join(AWS, "models")


# ------------------------------------------------------------------ poses
def pose_matrix(text: str | None) -> np.ndarray:
    """SDF pose 'x y z roll pitch yaw' -> 4x4 (rotation = Rz(yaw) Ry(pitch) Rx(roll))."""
    T = np.eye(4)
    if not text:
        return T
    v = [float(x) for x in text.split()]
    T[:3, :3] = Rotation.from_euler("xyz", v[3:6]).as_matrix()   # extrinsic x, y, z
    T[:3, 3] = v[:3]
    return T


def scale_matrix(text: str | None) -> np.ndarray:
    S = np.eye(4)
    if text:
        S[0, 0], S[1, 1], S[2, 2] = (float(x) for x in text.split())
    return S


# ------------------------------------------------------------------ COLLADA reading
def read_dae(path: str):
    """Yield (triangles Nx3x3 in metres, uv Nx3x2 or None, image path or None, rgba)."""
    dae = collada.Collada(path, ignore=[collada.common.DaeUnsupportedError, collada.common.DaeBrokenRefError])
    unit = dae.assetInfo.unitmeter or 1.0
    for geom in dae.scene.objects("geometry"):          # node transforms already applied
        for prim in geom.primitives():
            if not isinstance(prim, collada.triangleset.BoundTriangleSet):
                try:
                    prim = prim.triangleset()
                except Exception:
                    continue
            if prim.vertex is None or len(prim.vertex_index) == 0:
                continue
            tris = prim.vertex[prim.vertex_index] * unit
            uv = None
            if prim.texcoordset and len(prim.texcoordset) > 0:
                uv = prim.texcoordset[0][prim.texcoord_indexset[0]]
            image, rgba = None, (0.7, 0.7, 0.7, 1.0)
            mat = prim.material
            effect = getattr(mat, "effect", None) if mat is not None else None
            diffuse = getattr(effect, "diffuse", None) if effect is not None else None
            if isinstance(diffuse, collada.material.Map):
                try:
                    image = os.path.normpath(os.path.join(os.path.dirname(path),
                                                          diffuse.sampler.surface.image.path))
                except Exception:
                    image = None
            elif isinstance(diffuse, tuple):
                rgba = tuple(float(c) for c in diffuse[:3]) + (1.0,)
            yield tris, uv, image, rgba


# ------------------------------------------------------------------ writers
def write_obj(path: str, tris: np.ndarray, uv: np.ndarray | None):
    """Unwelded triangle soup OBJ (v, vt, f). MuJoCo welds/normalises on load."""
    n = len(tris)
    with open(path, "w") as f:
        for p in tris.reshape(-1, 3):
            f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        if uv is not None:
            for t in uv.reshape(-1, 2):
                f.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
            for i in range(n):
                a, b, c = 3 * i + 1, 3 * i + 2, 3 * i + 3
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        else:
            for i in range(n):
                f.write(f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}\n")


def to_png(src: str, dst_dir: str) -> str | None:
    """MuJoCo loads PNG textures: copy PNGs, convert anything else."""
    if not src or not os.path.exists(src):
        return None
    name = re.sub(r"[^A-Za-z0-9_]", "_", os.path.splitext(os.path.basename(src))[0]) + ".png"
    dst = os.path.join(dst_dir, name)
    if not os.path.exists(dst):
        if src.lower().endswith(".png"):
            shutil.copy(src, dst)
        else:
            Image.open(src).convert("RGB").save(dst)
    return name


# ------------------------------------------------------------------ main conversion
def convert(ceiling: str, out_dir: str):
    mesh_dir = os.path.join(out_dir, "meshes")
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(mesh_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)

    world = ET.parse(os.path.join(AWS, "worlds", "small_house.world")).getroot().find("world")
    assets, geoms, lights = [], [], []
    textures_done, n_vis, n_col = set(), 0, 0

    models = world.findall("model")
    # The AWS world ships with its ceiling commented out ("Remove ceiling for easier view").
    # Add it back (pose taken from that comment) unless --ceiling remove.
    if ceiling != "remove":
        models.append(ET.fromstring(
            "<model name='RoomCeiling_01_001'><include><uri>model://aws_robomaker_residential_RoomCeiling_01"
            "</uri></include><pose>0 0 2.5 0 0 0</pose></model>"))

    for model in models:
        inst = model.get("name")
        uri = model.find("include/uri").text.strip().replace("model://", "")
        is_ceiling = "Ceiling" in uri
        if is_ceiling and ceiling == "remove":
            continue
        group = 4 if (is_ceiling and ceiling == "hide") else 0   # 4: ceiling, 3: collision shapes
        T_world = pose_matrix(model.findtext("pose"))
        sdf = ET.parse(os.path.join(MODELS, uri, "model.sdf")).getroot()

        for link in sdf.iter("link"):
            T_link = T_world @ pose_matrix(link.findtext("pose"))
            for kind in ("visual", "collision"):
                for el in link.findall(kind):
                    mesh_uri = el.findtext("geometry/mesh/uri")
                    if not mesh_uri:
                        continue
                    dae = os.path.join(MODELS, mesh_uri.strip().replace("model://", ""))
                    T = T_link @ pose_matrix(el.findtext("pose")) @ scale_matrix(el.findtext("geometry/mesh/scale"))
                    for k, (tris, uv, image, rgba) in enumerate(read_dae(dae)):
                        world_tris = (tris.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3)
                        tag = f"{inst}_{kind[0]}{k}"
                        if kind == "visual":
                            n_vis += 1
                            write_obj(os.path.join(mesh_dir, tag + ".obj"), world_tris, uv)
                            assets.append(f'<mesh name="{tag}" file="meshes/{tag}.obj"/>')
                            png = to_png(image, tex_dir) if uv is not None else None
                            if png:
                                tname = png[:-4]
                                if tname not in textures_done:
                                    assets.append(f'<texture name="{tname}" type="2d" file="textures/{png}"/>')
                                    assets.append(f'<material name="m_{tname}" texture="{tname}"/>')
                                    textures_done.add(tname)
                                mat = f'material="m_{tname}"'
                            else:
                                mat = 'rgba="%.3f %.3f %.3f %.3f"' % rgba
                            geoms.append(f'<geom type="mesh" mesh="{tag}" {mat} group="{group}" '
                                         f'contype="0" conaffinity="0"/>')
                        else:
                            n_col += _collision_geoms(world_tris, tag, mesh_dir, assets, geoms)

    # Lights from the world file
    for light in world.findall("light"):
        p = pose_matrix(light.findtext("pose"))[:3, 3]
        lights.append(f'<light pos="{p[0]:.2f} {p[1]:.2f} {min(p[2], 2.7):.2f}" dir="0 0 -1" '
                      f'diffuse=".4 .4 .4" castshadow="false"/>')

    xml = f"""<mujoco model="aws_small_house">
  <compiler angle="radian" meshdir="." texturedir="."/>
  <default>
    <!-- flat meshes (floor, pictures) have no volume: compute inertia as a thin shell -->
    <mesh inertia="shell"/>
  </default>
  <visual>
    <headlight ambient=".45 .45 .45" diffuse=".3 .3 .3" specular="0 0 0"/>
    <map znear="0.01"/>
    <global offwidth="1920" offheight="1080"/>
  </visual>
  <asset>
    {chr(10).join("    " + a for a in assets).strip()}
  </asset>
  <worldbody>
    {chr(10).join("    " + l for l in lights).strip()}
    {chr(10).join("    " + g for g in geoms).strip()}
  </worldbody>
</mujoco>
"""
    path = os.path.join(out_dir, "house.xml")
    with open(path, "w") as f:
        f.write(xml)
    print(f"{n_vis} visual meshes, {n_col} collision geoms, {len(textures_done)} textures -> {path}")


def _box_geom(part: trimesh.Trimesh, geoms: list, min_half: float = 0.02):
    """Oriented bounding box of a piece as a thin/solid box geom (group 3 = collision only)."""
    T_box, extents = trimesh.bounds.oriented_bounds(part)
    T_box = np.linalg.inv(T_box)                       # box frame -> world
    half = np.maximum(extents / 2, min_half)
    R = T_box[:3, :3].copy()
    if np.linalg.det(R) < 0:                           # OBB can come out mirrored: flip one axis
        R[:, 2] *= -1
    q = Rotation.from_matrix(R).as_quat()              # x y z w
    c = T_box[:3, 3]
    geoms.append(f'<geom type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
                 f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" '
                 f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" group="3" rgba="1 0 0 .3"/>')


def _patch_boxes(patch: trimesh.Trimesh, geoms: list, res: float = 0.05, thick: float = 0.02):
    """Cover a FLAT patch with rectangles that follow its real outline.

    A wall with a doorway is one flat U-shaped patch; its bounding box would close the doorway.
    So: project the patch into its own plane, rasterise it on a res x res grid, merge filled cells
    into rectangles (greedy, row by row), and turn every rectangle into a thin box.
    """
    n = patch.face_normals.mean(axis=0)
    n /= np.linalg.norm(n)
    u = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    o = patch.vertices.mean(axis=0)
    P = (patch.vertices - o) @ np.column_stack([u, v])          # 2D vertices in the plane
    lo, hi = P.min(0), P.max(0)
    nu_, nv_ = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
    gu, gv = np.meshgrid(lo[0] + (np.arange(nu_) + 0.5) * res, lo[1] + (np.arange(nv_) + 0.5) * res, indexing="ij")
    occ = np.zeros((nu_, nv_), bool)
    for a, b, c in P[patch.faces]:                              # fill cells whose centre is inside a triangle
        i0, i1 = int((min(a[0], b[0], c[0]) - lo[0]) / res), int((max(a[0], b[0], c[0]) - lo[0]) / res) + 1
        j0, j1 = int((min(a[1], b[1], c[1]) - lo[1]) / res), int((max(a[1], b[1], c[1]) - lo[1]) / res) + 1
        X, Y = gu[i0:i1, j0:j1], gv[i0:i1, j0:j1]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        occ[i0:i1, j0:j1] |= (l1 >= -1e-6) & (l2 >= -1e-6) & (1 - l1 - l2 >= -1e-6)
    R = np.column_stack([u, v, n])
    q = Rotation.from_matrix(R).as_quat()
    count = 0
    while occ.any():                                           # greedy rectangle cover
        i, j = np.argwhere(occ)[0]
        j2 = j
        while j2 + 1 < nv_ and occ[i, j2 + 1]:
            j2 += 1
        i2 = i
        while i2 + 1 < nu_ and occ[i2 + 1, j:j2 + 1].all():
            i2 += 1
        occ[i:i2 + 1, j:j2 + 1] = False
        cu = lo[0] + (i + i2 + 1) / 2 * res
        cv = lo[1] + (j + j2 + 1) / 2 * res
        c = o + u * cu + v * cv
        hu, hv = (i2 - i + 1) * res / 2, (j2 - j + 1) * res / 2
        geoms.append(f'<geom type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
                     f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" '
                     f'size="{hu:.4f} {hv:.4f} {thick:.4f}" group="3" rgba="1 0 0 .3"/>')
        count += 1
    return count


def _planar_pieces(part: trimesh.Trimesh):
    """Split a (concave) piece into flat patches: faces grouped by plane, then by connectivity."""
    n = np.round(part.face_normals, 2)
    d = np.round(np.einsum("ij,ij->i", part.face_normals, part.triangles_center), 2)
    keys = np.column_stack([n, d])
    _, plane_id = np.unique(keys, axis=0, return_inverse=True)
    for pid in np.unique(plane_id):
        faces = np.where(plane_id == pid)[0]
        sub = part.submesh([faces], append=True)
        for patch in sub.split(only_watertight=False):
            if len(patch.faces):
                yield patch


def _collision_geoms(tris, tag, mesh_dir, assets, geoms) -> int:
    """MuJoCo collides with CONVEX HULLS, so the collision mesh is broken into convex-enough pieces:
       - flat or tiny pieces        -> thin box
       - small solid pieces         -> convex hull (furniture)
       - large concave pieces       -> one thin box per flat patch (walls with corners, L-shapes)
    A large concave piece as one hull would fill the room and trap the drone inside it."""
    mesh = trimesh.Trimesh(vertices=tris.reshape(-1, 3), faces=np.arange(len(tris) * 3).reshape(-1, 3))
    mesh.merge_vertices()
    count = 0
    for j, part in enumerate(mesh.split(only_watertight=False)):
        if len(part.faces) == 0:
            continue
        _, extents = trimesh.bounds.oriented_bounds(part)
        if extents.min() < 0.02 or len(part.faces) <= 12:          # flat panel or simple box
            _box_geom(part, geoms)
            count += 1
            continue
        hull = part.convex_hull
        fill = abs(part.volume) / hull.volume if part.is_watertight and hull.volume > 0 else 0.0
        if extents.max() > 1.0 and fill < 0.6:                     # big and concave -> flat patches
            for patch in _planar_pieces(part):
                _, e = trimesh.bounds.oriented_bounds(patch)
                e = np.sort(e)
                if patch.area > 0.95 * e[1] * e[2]:                # patch fills its box: a plain rectangle
                    _box_geom(patch, geoms)
                    count += 1
                else:                                              # U/L shapes, door openings
                    count += _patch_boxes(patch, geoms)
            continue
        name = f"{tag}_hull{j}"                                    # furniture-sized solid
        hull.export(os.path.join(mesh_dir, name + ".obj"))
        assets.append(f'<mesh name="{name}" file="meshes/{name}.obj"/>')
        geoms.append(f'<geom type="mesh" mesh="{name}" group="3" rgba="1 0 0 .3"/>')
        count += 1
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ceiling", choices=["hide", "keep", "remove"], default="hide",
                    help="hide = geom group 4 (toggle in the viewer: Rendering > Geom groups)")
    ap.add_argument("--out", default=HERE)
    convert(ap.parse_args().ceiling, ap.parse_args().out)
