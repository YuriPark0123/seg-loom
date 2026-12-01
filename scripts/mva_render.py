"""Mesh renderer for the "render the URDF through a calibrated camera" baseline (scripts/baseline_mva.py).

The robot is rebuilt in MuJoCo as one mocap body per robot body, posed from forward kinematics, and drawn through
an arbitrary CameraModel with the same ModelRenderer the dataset was made with, so with the true geometry, true
joints and the true camera it reproduces the dataset's amodal robot labels (render_oracle checks this).

  true   : render_geoms.npz (the MuJoCo geoms the dataset rendered)
  approx : approx.urdf visuals (boxes / cylinders / spheres / meshes, the approximate model the user would have)
"""
from __future__ import annotations

import io
import os
import sys

import mujoco
import numpy as np
import torch
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shadow.camera_model import CV_TO_MJ, CameraModel, ModelRenderer  # noqa: E402
from shadow.learn.geometry import rpy_to_R  # noqa: E402
from shadow.learn.points import G_MESH  # noqa: E402

MJ_TYPE = {2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box"}


def _stl(mesh: trimesh.Trimesh) -> bytes:
    buf = io.BytesIO()
    mesh.export(buf, file_type="stl")
    return buf.getvalue()


def _f(v):
    return " ".join(f"{x:.9g}" for x in np.ravel(v))


def _geoms_true(rdir):
    """(body index, geom xml, assets) from render_geoms.npz: native primitives, meshes as STL."""
    g = np.load(os.path.join(rdir, "render_geoms.npz"))
    out, assets = [], {}
    for i in range(len(g["body"])):
        t, b = int(g["type"][i]), int(g["body"][i])
        pose = f'pos="{_f(g["pos"][i])}" quat="{_f(g["quat"][i])}"'
        if t == G_MESH:
            mid = int(g["mesh"][i])
            name = f"m{mid}.stl"
            if name not in assets:
                assets[name] = _stl(trimesh.Trimesh(g[f"mesh{mid}_v"], g[f"mesh{mid}_f"], process=False))
            out.append((b, f'<geom type="mesh" mesh="m{mid}" {pose}/>', f'<mesh name="m{mid}" file="{name}"/>'))
        else:
            out.append((b, f'<geom type="{MJ_TYPE[t]}" size="{_f(g["size"][i][:3])}" {pose}/>', None))
    return out, assets


def _geoms_approx(rdir, bodies):
    """(body index, geom xml, assets) from approx.urdf visuals (as points.points_from_urdf reads them)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(os.path.join(rdir, "approx.urdf")).getroot()
    idx = {n: i for i, n in enumerate(bodies)}
    vec = lambda s, d: np.array([float(x) for x in s.split()]) if s else np.array(d, float)
    out, assets, k = [], {}, 0
    for link in root.findall("link"):
        ln = link.get("name")
        if ln not in idx:
            continue
        for vis in link.findall("visual"):
            geo = vis.find("geometry")
            if geo is None or len(geo) == 0:
                continue
            g = geo[0]
            o = vis.find("origin")
            xyz = vec(o.get("xyz") if o is not None else None, [0, 0, 0])
            rpy = vec(o.get("rpy") if o is not None else None, [0, 0, 0])
            R = rpy_to_R(torch.tensor(rpy)).numpy()
            q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
            pose = f'pos="{_f(xyz)}" quat="{_f(q)}"'
            if g.tag == "box":
                out.append((idx[ln], f'<geom type="box" size="{_f(vec(g.get("size"), [0, 0, 0]) / 2)}" {pose}/>', None))
            elif g.tag == "cylinder":
                out.append((idx[ln], f'<geom type="cylinder" size="{float(g.get("radius")):.9g} {float(g.get("length")) / 2:.9g}" {pose}/>', None))
            elif g.tag == "sphere":
                out.append((idx[ln], f'<geom type="sphere" size="{float(g.get("radius")):.9g}" {pose}/>', None))
            elif g.tag == "mesh":
                m = trimesh.load(os.path.join(rdir, g.get("filename")), force="mesh")
                if g.get("scale"):
                    m.apply_scale(vec(g.get("scale"), [1, 1, 1]))
                # bake the visual origin into the vertices: MuJoCo re-centres meshes and moves the geom frame to
                # match, which is only exact when the mesh is given in the link frame
                m.apply_transform(np.block([[R, xyz[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
                name = f"a{k}.stl"; k += 1
                assets[name] = _stl(m)
                out.append((idx[ln], f'<geom type="mesh" mesh="{name[:-4]}"/>', f'<mesh name="{name[:-4]}" file="{name}"/>'))
    return out, assets


class RobotMeshScene:
    def __init__(self, rdir, bodies, which="true"):
        geoms, assets = _geoms_true(rdir) if which == "true" else _geoms_approx(rdir, bodies)
        nb = len(bodies)
        mesh_xml = "".join(sorted({m for _, _, m in geoms if m}))
        body_xml = ""
        for b in range(nb):
            gs = "".join(x for bb, x, _ in geoms if bb == b)
            body_xml += f'<body name="b{b}" mocap="true">{gs}</body>'
        xml = (f'<mujoco><compiler meshdir="."/><visual><global offwidth="1600" offheight="1600"/></visual>'
               f'<asset>{mesh_xml}</asset><worldbody><camera name="cam" pos="0 0 0"/>{body_xml}</worldbody></mujoco>')
        self.m = mujoco.MjModel.from_xml_string(xml, assets)
        self.d = mujoco.MjData(self.m)
        self.cam = self.m.camera("cam").id
        self.mocap = [self.m.body_mocapid[self.m.body(f"b{b}").id] for b in range(nb)]
        lut = np.zeros(self.m.ngeom + 1, np.uint8)                       # index -1 -> background
        for gi in range(self.m.ngeom):
            lut[gi] = int(self.m.body(self.m.geom_bodyid[gi]).name[1:]) + 1
        self.lut = lut
        self.opt = mujoco.MjvOption()
        self.renderers, self.pool = {}, {}

    def render(self, T_links, T_base_cam, cam: CameraModel):
        """T_links (nb, 4, 4) body poses in the robot base frame, T_base_cam (4, 4) OpenCV camera pose in the base
        frame -> labels (H, W) uint8 (0 = background, b + 1 = body b)."""
        m, d = self.m, self.d
        for b, mid in enumerate(self.mocap):
            T = T_links[b]
            d.mocap_pos[mid] = T[:3, 3]
            q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).flatten())
            d.mocap_quat[mid] = q
        Rm = T_base_cam[:3, :3] @ CV_TO_MJ
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rm).flatten())
        m.cam_pos[self.cam], m.cam_quat[self.cam] = T_base_cam[:3, 3], q
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        return self.lut[self._lens(cam).geom_ids(d, self.cam, self.opt)]

    def _lens(self, cam: CameraModel):
        """ModelRenderer for this lens on a pooled GL renderer: one mujoco.Renderer per source size S for the whole
        scene (a new GL context per lens -- every frame, with lens noise -- exhausted EGL after ~2 h)."""
        key = (cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.kind, tuple(np.ravel(cam.dist)))
        if key in self.renderers:
            return self.renderers[key]
        if len(self.renderers) > 64:
            self.renderers.clear()                     # lens maps only; the GL renderers stay in self.pool
        real = mujoco.Renderer
        try:                                           # ModelRenderer.__init__ asks for mujoco.Renderer(model, S, S)
            import shadow.camera_model as cmod
            pool = self.pool

            class _Pooled:
                def __new__(cls, model, w, h):
                    if (w, h) not in pool:
                        pool[(w, h)] = real(model, w, h)
                    return pool[(w, h)]
            cmod.mujoco.Renderer = _Pooled
            r = ModelRenderer(self.m, cam)
        finally:
            mujoco.Renderer = real
        self.renderers[key] = r
        return r

    def close(self):
        """Free the GL contexts (mujoco 2.3.7 Renderer has no close())."""
        for rr in self.pool.values():
            rr._gl_context.make_current()
            rr._mjr_context.free()
            rr._gl_context.free()
        self.pool.clear(); self.renderers.clear()
