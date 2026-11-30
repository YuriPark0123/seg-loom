"""Re-render an eval split in SAPIEN 3 (a different renderer from the MuJoCo one the training data came from).

Same robots, trajectories, cameras (incl. Brown / fisheye lenses), tables and objects as the source split; only the
renderer changes. Every --stride-th time step of every episode is kept, and the same frames are also written from
the original MuJoCo render, so the two output splits differ in the pixels only:

  <out>/sapien/<name>/   SAPIEN render (rasterizer, or --shader rt for the ray tracer)
  <out>/mujoco/<name>/   the source split's own frames at the same time steps

Both are ordinary splits (episodes/<ep>/{meta.json, arrays.npz, frames.npz}, robots/ linked), so SegLoomFrames,
eval_stage1.py and baseline_mva.py read them unchanged (use stride 1).

Lenses: like camera_model.ModelRenderer, one wide pinhole render (or a 5-face cube map for wide lenses) remapped
per pixel through CameraModel.ray_map. Labels: SAPIEN per-link segmentation -> robot_bodies index + 1 (vis), a
second robot-only scene for am_r.

    python scripts/sapien_eval_set.py --src data/eval --out data/sapien --stride 20
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import sapien
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shadow.camera_model import CameraModel  # noqa: E402

CAMS = ("top", "front", "wrist")
LABEL_OBJ0, LABEL_TABLE, LABEL_FLOOR = 100, 200, 202
# OpenCV camera axes (x right, y down, z forward) -> SAPIEN camera axes (x forward, y left, z up)
CV_TO_SAPIEN = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
FACES = [np.eye(3),
         np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float).T,
         np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float).T,
         np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float).T,
         np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).T]


def quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def mimic_table(urdf):
    """follower joint -> (master, multiplier, offset)"""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        m = j.find("mimic")
        if m is not None:
            out[j.get("name")] = (m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0)))
    return out


def _geom_trimesh(g, i):
    """render_geoms entry i -> trimesh in the geom frame (MuJoCo sizes: half extents / radius, half length)."""
    import trimesh
    t, sz = int(g["type"][i]), g["size"][i]
    if t == 7:
        return trimesh.Trimesh(g[f"mesh{g['mesh'][i]}_v"], g[f"mesh{g['mesh'][i]}_f"], process=False)
    if t == 6:
        return trimesh.creation.box(extents=2 * np.asarray(sz[:3]))
    if t == 5:
        return trimesh.creation.cylinder(radius=sz[0], height=2 * sz[1], sections=32)
    if t == 3:
        return trimesh.creation.capsule(height=2 * sz[1], radius=sz[0], count=[16, 16])
    if t == 2:
        return trimesh.creation.icosphere(subdivisions=2, radius=sz[0])
    if t == 4:
        m = trimesh.creation.icosphere(subdivisions=2, radius=1.0); m.apply_scale(np.asarray(sz[:3])); return m
    raise ValueError(t)


def parent_table(urdf):
    return {j.find("child").get("link"): j.find("parent").get("link") for j in ET.parse(urdf).getroot().findall("joint")}


class Lens:
    """Pixel lookup from a pinhole render (or cube map) into an arbitrary CameraModel, as ModelRenderer does."""

    def __init__(self, cam: CameraModel, max_src=1600):
        rays = cam.ray_map()
        z = rays[..., 2]
        zc = np.clip(z, 1e-3, None)
        t = max(np.abs(rays[..., 0] / zc).max(), np.abs(rays[..., 1] / zc).max()) if (z > 0.2).all() else np.inf
        if t <= 2.5:
            S = int(min(max_src, max(cam.width, cam.height) * 1.6))
            self.faces = [np.eye(3)]
            fs = (S / 2) / (t * 1.02)
            mx, my = fs * rays[..., 0] / zc + S / 2 - 0.5, fs * rays[..., 1] / zc + S / 2 - 0.5
        else:
            S = int(min(max_src // 2, max(cam.width, cam.height)))
            self.faces = FACES
            fs = S / 2 / 1.05
            loc = np.stack([rays @ F for F in self.faces], 0)
            face = np.argmax(loc[..., 2], 0)
            lf = np.take_along_axis(loc, face[None, ..., None].repeat(3, -1), 0)[0]
            lz = np.clip(lf[..., 2], 1e-3, None)
            mx = fs * lf[..., 0] / lz + S / 2 - 0.5 + face * S
            my = fs * lf[..., 1] / lz + S / 2 - 0.5
            behind = loc[..., 2].max(0) < 1e-3
            mx[behind] = -10; my[behind] = -10
        self.S, self.fs = S, fs
        self.map_x, self.map_y = mx.astype(np.float32), my.astype(np.float32)


class SapienRig:
    def __init__(self, shader="default"):
        if shader == "rt":
            sapien.render.set_camera_shader_dir("rt")
            sapien.render.set_ray_tracing_samples_per_pixel(64)
            sapien.render.set_ray_tracing_denoiser("oidn")
        self.cams = {}

    def build(self, root, robot, meta, spec, robot_only):
        """One scene (table, floor, objects, lights from the episode's scene record) with the robot at the origin."""
        sc = meta["scene"]
        s = sapien.Scene()
        s.set_ambient_light([sc["ambient"]] * 3)
        for i, li in enumerate(sc["lights"]):          # SAPIEN allows one shadow-casting directional light
            s.add_directional_light(li["dir"], [li["diffuse"]] * 3, shadow=(i == 0), shadow_scale=3.0, shadow_map_size=2048)
        rdir = os.path.join(root, "robots", robot)
        ld = s.create_urdf_loader(); ld.fix_root_link = True
        art = ld.load(os.path.join(rdir, "true.urdf"))
        art.set_root_pose(sapien.Pose())
        # robot extras the dataset added on top of the URDF (cables, sensors, ...: render_geoms is_attachment), as
        # kinematic actors that follow their body every frame
        atts = []
        g = np.load(os.path.join(rdir, "render_geoms.npz"))
        bnames = list(g["body_names"])
        mesh_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", ".sapien_mesh_cache", robot)
        for i in np.nonzero(g["is_attachment"])[0]:
            tm = _geom_trimesh(g, i)
            os.makedirs(mesh_dir, exist_ok=True)
            fn = os.path.join(mesh_dir, f"att{i}.obj")
            if not os.path.exists(fn):
                tm.export(fn)
            b = s.create_actor_builder()
            mat = sapien.render.RenderMaterial(base_color=[float(x) for x in g["rgba"][i][:3]] + [1.0], roughness=0.5)
            b.add_visual_from_file(fn, pose=sapien.Pose(g["pos"][i].tolist(), g["quat"][i].tolist()), material=mat)
            atts.append((b.build_kinematic(name=f"att_{bnames[int(g['body'][i])]}"), bnames[int(g["body"][i])]))
        self.atts = atts
        R, rel = float(spec["reach"]), spec.get("base_pos_rel", [0, 0])
        bx, by = rel[0] * R, rel[1] * R
        objs = []
        if not robot_only:
            def box(half, pos, quat, rgba, name, static=True):
                b = s.create_actor_builder()
                mat = sapien.render.RenderMaterial(base_color=list(rgba[:3]) + [1.0], roughness=0.6)
                b.add_box_visual(half_size=list(half), material=mat)
                a = b.build_kinematic(name=name) if not static else b.build_static(name=name)
                a.set_pose(sapien.Pose(list(pos), list(quat)))
                return a
            th = np.array([max(0.8 * R, 0.3), max(0.95 * R, 0.3), 0.025])
            box(th, [0.5 * R - bx, -by, -0.025], [1, 0, 0, 0], sc["table_rgba"], "table")
            fl = sc["floor"][0]
            box([8, 8, 0.01], [0, 0, -0.75 - 0.01], [1, 0, 0, 0], fl + [1], "floor")
            for o in sc["objects"]:
                objs.append(box(o["half"], [0, 0, -5], [1, 0, 0, 0], o["rgba"], o["name"], static=False))
        return s, art, objs, atts

    def camera(self, s, lens, key):
        if (id(s), key) not in self.cams:
            c = s.add_camera(f"cam{key}", lens.S, lens.S, 1.0, 0.01, 30.0)
            c.set_perspective_parameters(0.01, 30.0, lens.fs, lens.fs, lens.S / 2 - 0.5, lens.S / 2 - 0.5, 0.0)
            self.cams[(id(s), key)] = c
        return self.cams[(id(s), key)]


def render(s, cam, lens, T_base_cam, want_rgb):
    """-> (rgb (H, W, 3) uint8 | None, per-scene entity id (H, W) int32, -1 = nothing) through the lens."""
    rgbs, segs = [], []
    for F in lens.faces:
        Rcv = T_base_cam[:3, :3] @ F
        cam.entity.set_pose(sapien.Pose(T_base_cam[:3, 3].tolist(), quat_wxyz(Rcv @ CV_TO_SAPIEN)))
        s.update_render()
        cam.take_picture()
        if want_rgb:
            rgbs.append((np.clip(cam.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8))
        segs.append(cam.get_picture("Segmentation")[..., 1].astype(np.float32))
    seg = cv2.remap(np.concatenate(segs, 1), lens.map_x, lens.map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0).astype(np.int32)
    rgb = cv2.remap(np.concatenate(rgbs, 1), lens.map_x, lens.map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT) if want_rgb else None
    return rgb, seg


def pack_images(imgs, kind):
    """as datagen.pack_images: list of images -> (concatenated encoded bytes, offsets)"""
    bufs = []
    for im in imgs:
        ok, b = cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]) if kind == "jpg" else \
            cv2.imencode(".png", im.astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        bufs.append(b.tobytes())
    off = np.cumsum([0] + [len(b) for b in bufs]).astype(np.int64)
    return np.frombuffer(b"".join(bufs), np.uint8), off


def unpack_image(buf, off, i, kind):
    b = buf[off[i]:off[i + 1]]
    im = cv2.imdecode(b, cv2.IMREAD_COLOR if kind == "jpg" else cv2.IMREAD_UNCHANGED)
    return im[..., ::-1] if kind == "jpg" else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/sapien")
    ap.add_argument("--name", default=None, help="output split name (default: src path with / -> _)")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--shader", default="default", choices=["default", "rt"])
    ap.add_argument("--limit", type=int, default=None, help="first N episodes (smoke test)")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(__file__))
    name = a.name or a.src.replace("data/", "").replace("/", "_")
    outs = {k: os.path.join(a.out, k, name) for k in ("sapien", "mujoco")}
    src_man = {json.loads(l)["episode"]: json.loads(l) for l in open(os.path.join(a.src, "manifest.jsonl"))}
    eps = sorted(e for e in src_man if os.path.isdir(os.path.join(a.src, "episodes", e)))[:a.limit]
    for o in outs.values():
        os.makedirs(os.path.join(o, "episodes"), exist_ok=True)
        if not os.path.exists(os.path.join(o, "robots")):
            os.symlink(os.path.abspath(os.path.join(a.src, "robots")), os.path.join(o, "robots"))
        cfg = json.load(open(os.path.join(a.src, "config.json")))
        json.dump(dict(cfg, resampled_from=a.src, stride=a.stride, renderer=os.path.basename(os.path.dirname(o)),
                       shader=a.shader), open(os.path.join(o, "config.json"), "w"), indent=1)
    rig = SapienRig(a.shader)
    man = {k: open(os.path.join(o, "manifest.jsonl"), "a") for k, o in outs.items()}
    done = {l.strip() for l in open(os.path.join(outs["sapien"], ".done")).readlines()} \
        if os.path.exists(os.path.join(outs["sapien"], ".done")) else set()
    t0 = time.time()
    for n, ep in enumerate(eps):
        if ep in done:
            continue
        edir = os.path.join(a.src, "episodes", ep)
        meta = json.load(open(os.path.join(edir, "meta.json")))
        A = dict(np.load(os.path.join(edir, "arrays.npz")))
        F = np.load(os.path.join(edir, "frames.npz"))
        T = A["q_true"].shape[0]
        ts = list(range(0, T, a.stride))
        robot = meta["robot"]
        rdir = os.path.join(a.src, "robots", robot)
        spec = yaml.safe_load(open(os.path.join(rdir, "spec.yaml")))
        bodies = meta["robot_bodies"]
        lab_of = {b: i + 1 for i, b in enumerate(bodies)}
        par = parent_table(os.path.join(rdir, "true.urdf"))
        mim = mimic_table(os.path.join(rdir, "true.urdf"))
        scenes = {k: rig.build(a.src, robot, meta, spec, robot_only=(k == "robot")) for k in ("full", "robot")}
        # per-scene entity id -> label
        luts = {}
        for k, (s, art, objs, atts) in scenes.items():
            lut = {}
            for ln in art.get_links():
                b = ln.name
                while b not in lab_of and b in par:          # fixed child links MuJoCo merged into a parent body
                    b = par[b]
                for e in [ln.entity]:
                    lut[e.per_scene_id] = lab_of.get(b, 0)
            for i, o in enumerate(objs):
                lut[o.per_scene_id] = LABEL_OBJ0 + i
            for e, b in atts:
                lut[e.per_scene_id] = lab_of.get(b, 0)
            for e in s.entities:
                if e.name == "table":
                    lut[e.per_scene_id] = LABEL_TABLE
                elif e.name == "floor":
                    lut[e.per_scene_id] = LABEL_FLOOR
            mx = max(list(lut) + [0]) + 1
            arr = np.zeros(mx + 1, np.uint8)
            for i, v in lut.items():
                arr[i] = v
            luts[k] = arr
        nq = A["q_true"].shape[1]                        # q columns, as shadow.learn.data.q_names
        names = meta["joint_names"] if len(meta["joint_names"]) == nq else list(meta["arm_joints"]) + list(meta["gripper_joints"])
        assert len(names) == nq, (robot, nq, names)
        lenses = {c: Lens(CameraModel(**{k: v for k, v in meta["cameras"][c]["model"].items() if k != "dist"},
                                      dist=np.asarray(meta["cameras"][c]["model"]["dist"], float))) for c in CAMS}
        frames = {k: {c: dict(rgb=[], vis=[], am_r=[], am_o=[]) for c in CAMS} for k in outs}
        for t in ts:
            q = dict(zip(names, A["q_true"][t]))
            for k, (s, art, objs, atts) in scenes.items():
                qp = []
                for j in art.get_active_joints():
                    if j.name in q:
                        qp.append(q[j.name])
                    elif j.name in mim and mim[j.name][0] in q:
                        mj, mu, of = mim[j.name]; qp.append(q[mj] * mu + of)
                    else:
                        qp.append(0.0)
                art.set_qpos(np.array(qp, np.float32))
                if atts:
                    lp = {ln.name: ln.entity_pose for ln in art.get_links()}
                    for e, b in atts:
                        e.set_pose(lp[b])
                for i, o in enumerate(objs):
                    p = A["obj_pose"][t, i]
                    o.set_pose(sapien.Pose(p[:3].tolist(), [p[6], p[3], p[4], p[5]]))
            for c in CAMS:
                Tbc = A[f"T_base_cam_{c}"][t].astype(np.float64)
                lens = lenses[c]
                sf = scenes["full"][0]; sr = scenes["robot"][0]
                rgb, seg = render(sf, rig.camera(sf, lens, c), lens, Tbc, True)
                _, segr = render(sr, rig.camera(sr, lens, c), lens, Tbc, False)
                vis = luts["full"][np.clip(seg, 0, len(luts["full"]) - 1)]
                amr = luts["robot"][np.clip(segr, 0, len(luts["robot"]) - 1)]
                amr = np.where(amr <= len(bodies), amr, 0).astype(np.uint8)
                fr = frames["sapien"][c]
                fr["rgb"].append(rgb); fr["vis"].append(vis); fr["am_r"].append(amr); fr["am_o"].append(np.zeros_like(amr))
                fm = frames["mujoco"][c]
                for key, kind in (("rgb", "jpg"), ("vis", "png"), ("am_r", "png"), ("am_o", "png")):
                    fm[key].append(unpack_image(F[f"{c}_{key}"], F[f"{c}_{key}_off"], t, kind))
        sub = {k: (v[ts] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T else v) for k, v in A.items()}
        m2 = dict(meta, T=len(ts), resampled=dict(src=a.src, stride=a.stride, t=ts))
        for k, o in outs.items():
            od = os.path.join(o, "episodes", ep)
            os.makedirs(od, exist_ok=True)
            json.dump(m2, open(os.path.join(od, "meta.json"), "w"), indent=1)
            np.savez_compressed(os.path.join(od, "arrays.npz"), **sub)
            packed = {}
            for c, f in frames[k].items():
                for key, kind in (("rgb", "jpg"), ("vis", "png"), ("am_r", "png"), ("am_o", "png")):
                    b, off = pack_images(f[key], kind)
                    packed[f"{c}_{key}"] = b; packed[f"{c}_{key}_off"] = off
            np.savez(os.path.join(od, "frames.npz"), **packed)
            man[k].write(json.dumps(dict(src_man[ep], T=len(ts))) + "\n"); man[k].flush()
        with open(os.path.join(outs["sapien"], ".done"), "a") as f:
            f.write(ep + "\n")
        for s, *_ in scenes.values():
            for key in [kk for kk in rig.cams if kk[0] == id(s)]:
                rig.cams.pop(key)
        del scenes
        if (n + 1) % 20 == 0:
            print(f"{a.src}: {n + 1}/{len(eps)} episodes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"{a.src}: done, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
