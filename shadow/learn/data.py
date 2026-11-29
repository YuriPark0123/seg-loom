"""torch Dataset over generated splits (docs/DATASET.md).

One item = one time step t of one episode, all three cameras:

  rgb      (C, 3, H, W) uint8     clean RGB (apply camera_model.degrade-style augmentation on top if wanted)
  am_r     (C, H, W)    uint8     amodal robot labels (0 bg, 1..Nb robot_bodies index + 1)
  vis      (C, H, W)    uint8     visible labels (robot 1..Nb, objects 100+k, table 200/201, floor 202, clutter: desk distractors 210+k, walls/furniture/occluders 250)
  valid    (C, H, W)    bool      False on padding (images are padded to a common size)
  ray      (C, 3, H, W) float16   unit ray per pixel (lens-independent camera representation, M0)
  cam_K    (C, 4)  cam_dist (C, 5)  cam_kind (C,)  cam_size (C, 2)   for shadow.learn.camera.project
  T_base_cam (C, 4, 4)            camera pose in the robot base frame (ground truth)
  skel2d   (C, K, 3)  skel3d (K, 3)
  q_enc, q_true (J,) padded to max_joints, q_mask (J,)    (order: joint_names = q_names(meta))
  robot (str), robot_bodies, joint_names (lists), episode (str), t (int), split root (str)

Images can be downscaled with `scale` (intrinsics follow CameraModel.scaled). Robot-level data (URDF kinematics,
surface points) is not per item: use RobotBank, keyed by (root, robot).

Reading frames.npz pulls a whole camera stream per key, so use EpisodeChunkSampler: it yields `chunk`
time steps of the same episode back to back and every worker keeps the last few episodes cached.
"""
from __future__ import annotations

import json
import os
import time
import random
from collections import OrderedDict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from shadow.datagen import unpack_image

from .camera import KINDS, ray_map_np

CAMS = ("top", "front", "wrist")


def scale_model(m: dict, s: float) -> dict:
    if s == 1:
        return dict(m)
    return dict(m, width=int(round(m["width"] * s)), height=int(round(m["height"] * s)), fx=m["fx"] * s, fy=m["fy"] * s,
                cx=(m["cx"] + 0.5) * s - 0.5, cy=(m["cy"] + 0.5) * s - 0.5)


CAMERA_V2_SINCE = time.strptime("2026-11-28 15:41", "%Y-%m-%d %H:%M")   # 3090 commit 59dcde1 (new camera models)


def camera_v1(root) -> bool:
    """True if `root` was generated with the old camera models: config.json "camera_model" < 2 if present, else its
    "started" time before CAMERA_V2_SINCE (no config.json: old)."""
    p = os.path.join(root, "config.json")
    if not os.path.exists(p):
        return True
    cfg = json.load(open(p))
    if "camera_model" in cfg:
        return int(cfg["camera_model"]) < 2
    try:
        return time.strptime(cfg["started"], "%a %b %d %H:%M:%S %Y") < CAMERA_V2_SINCE
    except (KeyError, ValueError):
        return True


def noisy_model(m: dict, rng, level=1.0) -> dict:
    """A lens as a ChArUco calibration would report it (scripts/charuco_calib.py, results/charuco/README.md): focal
    x (1 + N(0, 0.4 %)) shared + N(0, 0.1 %) per axis, principal point N(0, f tan 0.3 deg) px, distortion coefficients
    + N(0, 2 % |k| + 0.001). level scales all of it (0 = the true lens)."""
    if level <= 0:
        return dict(m)
    g = rng.normal(0, 0.004 * level)
    fx = m["fx"] * (1 + g + rng.normal(0, 0.001 * level))
    fy = m["fy"] * (1 + g + rng.normal(0, 0.001 * level))
    pp = np.tan(np.deg2rad(0.3)) * level
    d = np.asarray(m["dist"], float)
    d = d + rng.normal(0, 1, d.shape) * (0.02 * np.abs(d) + 0.001) * level
    return dict(m, fx=fx, fy=fy, cx=m["cx"] + rng.normal(0, pp * m["fx"]), cy=m["cy"] + rng.normal(0, pp * m["fy"]),
                dist=d.tolist())


class _LRU(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = fn()
        self[key] = v
        if len(self) > self.n:
            self.popitem(last=False)
        return v


def q_names(meta, nq):
    """Names of the q_enc / q_true columns. Older data: meta joint_names (all robot joints, = the q columns). Real
    robots with passive gripper linkages (xarm, interbotix, ...): joint_names lists every model joint but q holds
    only arm_joints + gripper_joints; the followers are URDF mimic joints that FK fills from their master."""
    jn = meta["joint_names"]
    if len(jn) == nq:
        return jn
    qn = list(meta["arm_joints"]) + list(meta["gripper_joints"])
    assert len(qn) == nq, f"{meta['robot']}: q has {nq} columns, joint_names {len(jn)}, arm+gripper {len(qn)}"
    return qn


class SegLoomFrames(Dataset):
    def __init__(self, roots, robots=None, exclude_robots=None, modes=None, scale=1.0, pad_hw=None, max_joints=16,
                 cache_episodes=4, with_rgb=True, hypothesis: dict | None = None, seed=0, deterministic=False):
        """hypothesis: if given, every item also carries a render of the APPROX URDF at q_enc through a perturbed
        camera pose, computed on the CPU in the loader worker (keeps the shared GPU free):
            dict(rot_deg=3.0, trans_m=0.03, wrist_trans_scale=0.25, spacing=0.003, r_max=3)
        adds hyp_lab (C, H, W) uint8, hyp_dep (C, H, W) float32, T_noisy (C, 4, 4).
          target="approx" (default): flow target = approx point (approx FK at q_enc) seen by the true camera
                 (self-consistent with the approx URDF, so it hides the joint-zero / length errors)
          target="surface": where that link point really is (TRUE FK at q_true, same link-local point), kept only
                 where the true visible-label map shows that link (scripts/diag_pose_dq.py)
          lens_noise=L: ray map, hypothesis render and cam_K / cam_dist use a calibrated-like lens (noisy_model,
                 fixed per episode and camera); cam_K_true / cam_dist_true keep the true lens (flow target)."""
        roots = [roots] if isinstance(roots, str) else list(roots)
        self.scale, self.max_joints, self.with_rgb = scale, max_joints, with_rgb
        # deterministic: the hypothesis noise / correspondence sampling of item idx depends only on (seed, idx), so
        # every evaluation of every checkpoint sees exactly the same perturbations
        self.hyp, self.seed, self._bank, self._rng, self.det = hypothesis, seed, None, None, deterministic
        self._T_init = None
        self.pad_hw = pad_hw or (int(round(320 * scale)), int(round(320 * scale)))
        self.episodes = []                         # (root, episode, robot, T)
        self.v1 = {r: camera_v1(r) for r in roots}
        for r in roots:
            for line in open(os.path.join(r, "manifest.jsonl")):
                e = json.loads(line)
                if robots is not None and e["robot"] not in robots:
                    continue
                if exclude_robots is not None and e["robot"] in exclude_robots:
                    continue
                if modes is not None and e["mode"] not in modes:
                    continue
                self.episodes.append((r, e["episode"], e["robot"], int(e["T"])))
        self.items = [(i, t) for i, (_, _, _, T) in enumerate(self.episodes) for t in range(T)]
        self._ep = _LRU(cache_episodes)
        self._ray = _LRU(cache_episodes * 6)

    def __len__(self):
        return len(self.items)

    def robots(self):
        return sorted({(r, rb) for r, _, rb, _ in self.episodes})

    def _load(self, i):
        root, ep, _, _ = self.episodes[i]
        d = os.path.join(root, "episodes", ep)
        meta = json.load(open(os.path.join(d, "meta.json")))
        A = dict(np.load(os.path.join(d, "arrays.npz")))
        F = np.load(os.path.join(d, "frames.npz"))
        streams = {}
        keys = [f"{c}_{k}" for c in CAMS for k in (("rgb", "am_r", "vis") if self.with_rgb else ("am_r", "vis"))]
        for k in keys:
            streams[k] = (F[k], F[k + "_off"])
        return meta, A, streams

    def _fold(self, i, c, m):
        def f():
            if self.v1[self.episodes[i][0]]:
                from shadow.camera_model_v1 import CameraModel
            else:
                from shadow.camera_model import CameraModel
            return CameraModel(m["width"], m["height"], m["fx"], m["fy"], m["cx"], m["cy"], m["kind"],
                               np.asarray(m["dist"], float)).fold_radius()
        return self._ray.get_or((i, c, "fold"), f)

    def _img(self, streams, key, t, kind, hw):
        buf, off = streams[key]
        im = unpack_image(buf, off, t, kind)
        if self.scale != 1:
            im = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_AREA if kind == "jpg" else cv2.INTER_NEAREST)
        return im

    def item_with_init(self, idx, T_init):
        """Item idx with the hypothesis rendered from camera poses T_init (C, 4, 4) base<-cam instead of a random
        perturbation of the true cameras (None: as __getitem__). For sequential / tracking evaluation."""
        self._T_init = T_init
        try:
            return self[idx]
        finally:
            self._T_init = None

    def __getitem__(self, idx):
        i, t = self.items[idx]
        meta, A, S = self._ep.get_or(i, lambda: self._load(i))
        Hp, Wp = self.pad_hw
        C = len(CAMS)
        out = dict(rgb=torch.zeros(C, 3, Hp, Wp, dtype=torch.uint8), am_r=torch.zeros(C, Hp, Wp, dtype=torch.uint8),
                   vis=torch.zeros(C, Hp, Wp, dtype=torch.uint8), valid=torch.zeros(C, Hp, Wp, dtype=torch.bool),
                   ray=torch.zeros(C, 3, Hp, Wp, dtype=torch.float16))
        K, dist, kind, size, Tbc, s2d, Kt, dt_ = [], [], [], [], [], [], [], []
        for ci, c in enumerate(CAMS):
            m_true = scale_model(meta["cameras"][c]["model"], self.scale)
            ln = (self.hyp or {}).get("lens_noise", 0.0)
            m = noisy_model(m_true, np.random.default_rng([self.seed, 99, i, ci]), ln) if ln else m_true
            Kt.append([m_true["fx"], m_true["fy"], m_true["cx"], m_true["cy"]])
            dt_.append((list(m_true["dist"]) + [0] * 5)[:5])
            h, w = m["height"], m["width"]
            assert h <= Hp and w <= Wp, f"image {h}x{w} larger than pad {Hp}x{Wp}"
            if self.with_rgb:
                out["rgb"][ci, :, :h, :w] = torch.from_numpy(np.ascontiguousarray(self._img(S, f"{c}_rgb", t, "jpg", (h, w)))).permute(2, 0, 1)
            out["am_r"][ci, :h, :w] = torch.from_numpy(self._img(S, f"{c}_am_r", t, "png", (h, w)))
            out["vis"][ci, :h, :w] = torch.from_numpy(self._img(S, f"{c}_vis", t, "png", (h, w)))
            out["valid"][ci, :h, :w] = True
            v1 = self.v1[self.episodes[i][0]]
            ray = self._ray.get_or((i, c), lambda: torch.from_numpy(ray_map_np(m, v1)).permute(2, 0, 1).half())
            out["ray"][ci, :, :h, :w] = ray
            K.append([m["fx"], m["fy"], m["cx"], m["cy"]])
            dist.append((list(m["dist"]) + [0] * 5)[:5])
            kind.append(KINDS[m["kind"]])
            size.append([w, h])
            Tbc.append(A[f"T_base_cam_{c}"][t])
            sk = A[f"skel2d_{c}"][t].copy()
            sk[:, :2] = (sk[:, :2] + 0.5) * self.scale - 0.5
            # splits generated before the lens-fold fix flag some far-off points as inside: recompute the flag
            T = A[f"T_base_cam_{c}"][t]
            pc = (A["skel3d"][t] - T[:3, 3]) @ T[:3, :3]
            z = pc[:, 2]
            r = np.linalg.norm(pc[:, :2], axis=1) / np.where(z > 1e-6, z, 1.0)
            sk[:, 2] *= (z > 1e-6) & (r < self._fold(i, c, m_true))
            s2d.append(sk)
        J = self.max_joints
        nq = A["q_enc"].shape[1]
        qe = torch.zeros(J); qt = torch.zeros(J); qm = torch.zeros(J, dtype=torch.bool)
        qe[:nq] = torch.from_numpy(A["q_enc"][t]); qt[:nq] = torch.from_numpy(A["q_true"][t]); qm[:nq] = True
        out.update(cam_K=torch.tensor(K, dtype=torch.float32), cam_dist=torch.tensor(dist, dtype=torch.float32),
                   cam_kind=torch.tensor(kind), cam_size=torch.tensor(size),
                   cam_K_true=torch.tensor(Kt, dtype=torch.float32), cam_dist_true=torch.tensor(dt_, dtype=torch.float32),
                   T_base_cam=torch.from_numpy(np.stack(Tbc)).float(), skel2d=torch.from_numpy(np.stack(s2d)).float(),
                   skel3d=torch.from_numpy(A["skel3d"][t]).float(), q_enc=qe, q_true=qt, q_mask=qm,
                   n_bodies=len(meta["robot_bodies"]), robot_bodies=meta["robot_bodies"],
                   joint_names=q_names(meta, nq), robot=meta["robot"], episode=self.episodes[i][1],
                   root=self.episodes[i][0], t=t)
        if self.hyp is not None:
            if self.det:
                self._rng = np.random.default_rng([self.seed, idx])
            out.update(self._hypothesis(out, A, meta, t))
        return out

    def _hypothesis(self, out, A, meta, t):
        from .geometry import inv_T, make_T, so3_exp, transform
        from .points import splat_labels, world_points
        h = self.hyp
        if self._bank is None:
            torch.set_num_threads(1)
            try:
                import cv2; cv2.setNumThreads(1)
            except ImportError:
                pass
            self._bank = RobotBank(h.get("spacing", 0.003), "cpu", kin_only=h.get("gpu") == "pose" and not h.get("keypoints"))
            wi = torch.utils.data.get_worker_info()
            if not self.det:
                self._rng = np.random.default_rng([self.seed, wi.id if wi else 0, os.getpid()])
        R = self._bank.get(out["root"], out["robot"], meta["robot_bodies"])
        C = len(CAMS)
        src = "true" if h.get("use_true") else "approx"        # use_true: oracle URDF + q_true (debug / upper bound)
        q = torch.from_numpy(A["q_true" if src == "true" else "q_enc"][t]).float()[None]
        names = q_names(meta, q.shape[1])
        Tl = R[f"kin_{src}"].fk(q, names)[:, R[f"body_idx_{src}"]]
        pose_only = h.get("gpu") == "pose"                      # GpuBank makes the points from the link poses
        if not pose_only:
            pw, nw = world_points(Tl, R[f"pts_{src}"], R[f"link_{src}"], R[f"nrm_{src}"])
        pw_tgt, Tlt = None, None
        if h.get("target", "approx") == "surface" and src == "approx":
            qt = torch.from_numpy(A["q_true"][t]).float()[None]
            Tlt = R["kin_true"].fk(qt, names)[:, R["body_idx_true"]]
            if not pose_only:
                pw_tgt = world_points(Tlt, R["pts_approx"], R["link_approx"])
        # per-view noise magnitude ~ U(lo, hi) x sigma, so the refiner also sees small residuals (later iterations)
        mag = self._rng.uniform(*h.get("mag_range", (1.0, 1.0)), (C, 1))
        w = torch.from_numpy(self._rng.normal(0, np.deg2rad(h.get("rot_deg", 3.0)), (C, 3)) * mag).float()
        sig = np.array([h.get("trans_m", 0.03) * (h.get("wrist_trans_scale", 0.25) if c == "wrist" else 1) for c in CAMS])
        tr = torch.from_numpy(self._rng.normal(0, 1, (C, 3)) * sig[:, None] * mag).float()
        T_noisy = out["T_base_cam"] @ make_T(so3_exp(w), tr)
        if self._T_init is not None:                            # sequential eval: hypothesis camera given by the caller
            T_noisy = self._T_init.to(T_noisy.dtype)
        if h.get("gpu") == "pose":                              # only the link poses: points live on the GPU (GpuBank)
            return dict(T_noisy=T_noisy, hp_Tl=Tl[0], hp_Tlt=(Tl if Tlt is None else Tlt)[0])
        if h.get("gpu"):                                        # splat + matches later, batched on the GPU
            L = R[f"link_{src}"]
            return dict(T_noisy=T_noisy, hp_pw=pw[0], hp_nw=nw[0], hp_lab=L + 1,
                        hp_tgt=(pw if pw_tgt is None else pw_tgt)[0], hp_P=R[f"pts_{src}"])
        Tcb = inv_T(T_noisy)
        pc = transform(Tcb, pw.expand(C, -1, -1))
        nc = nw.expand(C, -1, -1) @ Tcb[:, :3, :3].transpose(-1, -2)
        cams = dict(K=out["cam_K"], dist=out["cam_dist"], kind=out["cam_kind"], size=out["cam_size"])
        Hp, Wp = self.pad_hw
        lab, dep = splat_labels(pc, R[f"link_{src}"] + 1, cams, Hp, Wp, self._bank.spacing,
                                r_max=h.get("r_max", 3), n_cam=nc)
        lab = lab * out["valid"]
        res = dict(hyp_lab=lab, hyp_dep=dep * out["valid"], T_noisy=T_noisy)
        if h.get("corr", 0):
            res.update(self._correspondences(pw, pc, nc, dep, out, cams, h["corr"], pw_tgt=pw_tgt,
                                             P=R[f"pts_{src}"], L=R[f"link_{src}"]))
        if h.get("keypoints") and src == "approx":
            res.update(self._keypoints(A, R, names, Tl, Tcb, cams, out))
        return res

    KP_MAX, KP_BODIES = 24, 32

    def _keypoints(self, A, R, names, Tl, Tcb, cams, out):
        """Skeleton keypoints (eval only): for each true skeleton point k (skel3d / skel2d) and each body b it is
        rigid on (offset in b's true frame constant over the episode, < 2 mm std), the pixel of that offset carried
        by the APPROX body pose at q_enc through the hypothesis camera (kp_uvh: where the URDF + rough camera put it).
        kp_uvt = the true skel2d (u, v, inside flag). Padded to KP_MAX points x KP_BODIES bodies."""
        from .camera import project
        from .geometry import transform
        C = Tcb.shape[0]
        Tall = R["kin_true"].fk(torch.from_numpy(A["q_true"]).float(), names)[:, R["body_idx_true"]]   # (T, B, 4, 4)
        S = torch.from_numpy(A["skel3d"]).float()                                                       # (T, K, 3)
        Rm, tt = Tall[..., :3, :3], Tall[..., :3, 3]
        loc = torch.einsum("tkbi,tbij->tkbj", S[:, :, None] - tt[:, None], Rm)                          # (T, K, B, 3)
        K, B = loc.shape[1], loc.shape[2]
        cand = loc.std(0).norm(dim=-1) < 0.002                                                          # (K, B)
        t = out["t"]
        pa = (loc[t][..., None, :] @ Tl[0, :, :3, :3].transpose(-1, -2))[..., 0, :] + Tl[0, :, :3, 3]  # (K, B, 3)
        uv, ok = project(transform(Tcb, pa.reshape(1, -1, 3).expand(C, -1, -1)), cams)
        UV = torch.zeros(C, self.KP_MAX, self.KP_BODIES, 2)
        CA = torch.zeros(C, self.KP_MAX, self.KP_BODIES, dtype=torch.bool)
        UT = torch.zeros(C, self.KP_MAX, 3)
        k, b = min(K, self.KP_MAX), min(B, self.KP_BODIES)
        UV[:, :k, :b] = uv.reshape(C, K, B, 2)[:, :k, :b]
        CA[:, :k, :b] = cand[None, :k, :b] & ok.reshape(C, K, B)[:, :k, :b]
        UT[:, :k] = out["skel2d"][:, :k]
        return dict(kp_uvh=UV, kp_cand=CA, kp_uvt=UT)


    def _correspondences(self, pw, pc, nc, dep, out, cams, M, pw_tgt=None, P=None, L=None):
        """M hypothesis-visible robot points per view: base-frame X, pixel in the hypothesis (noisy camera) and in
        the true camera. Their difference is the 2D displacement the refiner predicts; the pose then follows from
        the 2D-3D matches (Gauss-Newton), so the network never regresses a 6-DoF pose directly."""
        from .camera import project
        from .geometry import inv_T, transform
        C = pc.shape[0]
        uvh, okh = project(pc, cams)
        Hp, Wp = dep.shape[-2:]
        ui, vi = uvh[..., 0].round().long(), uvh[..., 1].round().long()
        inside = okh & (ui >= 0) & (vi >= 0) & (ui < cams["size"][:, None, 0]) & (vi < cams["size"][:, None, 1])
        ui, vi = ui.clamp(0, Wp - 1), vi.clamp(0, Hp - 1)
        zbuf = dep[torch.arange(C)[:, None], vi, ui]
        vis = inside & ((nc * pc).sum(-1) < 0) & (zbuf > 0) & ((pc[..., 2] - zbuf).abs() < 0.01 + 0.02 * zbuf)
        cams_t = dict(cams, K=out["cam_K_true"], dist=out["cam_dist_true"])     # the image comes from the TRUE lens
        tgt = pw if pw_tgt is None else pw_tgt
        uvt, okt = project(transform(inv_T(out["T_base_cam"]), tgt.expand(C, -1, -1)), cams_t)
        vis = vis & okt
        if pw_tgt is not None:                        # the true image must show that link at the target pixel
            ut, vt = uvt[..., 0].round().long(), uvt[..., 1].round().long()
            int_ = (ut >= 0) & (vt >= 0) & (ut < cams["size"][:, None, 0]) & (vt < cams["size"][:, None, 1])
            lab = out["vis"][torch.arange(C)[:, None], vt.clamp(0, Hp - 1), ut.clamp(0, Wp - 1)].long()
            vis = vis & int_ & (lab == (L + 1)[None])
        X = torch.zeros(C, M, 3); UH = torch.zeros(C, M, 2); UT = torch.zeros(C, M, 2); W = torch.zeros(C, M)
        PL = torch.zeros(C, M, 3); LL = torch.zeros(C, M, dtype=torch.long)
        for c in range(C):
            idx = torch.nonzero(vis[c])[:, 0]
            if len(idx) == 0:
                continue
            sel = idx[torch.from_numpy(self._rng.choice(len(idx), min(M, len(idx)), replace=False))]
            n = len(sel)
            X[c, :n] = pw[0, sel]; UH[c, :n] = uvh[c, sel]; UT[c, :n] = uvt[c, sel]; W[c, :n] = 1
            if P is not None:
                PL[c, :n] = P[sel]; LL[c, :n] = L[sel]
        # corr_P / corr_L: link-local point and link (robot_bodies order) of each match, for solves that move the
        # links (camera + joint zero offsets, register.solve_pose_dq)
        return dict(corr_X=X, corr_uvh=UH, corr_uvt=UT, corr_w=W, corr_P=PL, corr_L=LL)


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        if k == "skel2d" or k == "skel3d":
            out[k] = v                                   # K differs per robot
        elif k.startswith("hp_"):                        # per-robot point sets: pad to the longest (label 0 = pad)
            n = max(len(x) for x in v)
            out[k] = torch.stack([torch.cat([x, x.new_zeros((n - len(x),) + x.shape[1:])]) for x in v])
        elif isinstance(v[0], torch.Tensor):
            out[k] = torch.stack(v)
        elif isinstance(v[0], (int, float)):
            out[k] = torch.tensor(v)
        else:
            out[k] = v
    return out


def bank_cache_file(root, robot, spacing, bodies):
    """RobotBank cache file: keyed by root, robot, spacing, body list AND the approx.urdf content (a split
    re-made in place gets new files instead of silently reusing points of the old URDF). The hash covers
    approx.urdf, the meshes it references and render_geoms.npz."""
    import hashlib
    bh = hashlib.md5("|".join(bodies).encode()).hexdigest()[:8]
    import re
    d = os.path.join(root, "robots", robot)
    h = hashlib.md5()
    urdf = open(os.path.join(d, "approx.urdf"), "rb").read()
    h.update(urdf)
    for fn in sorted(set(re.findall(rb'filename="([^"]+)"', urdf))):    # the meshes it references
        f = os.path.join(d, fn.decode())
        if os.path.exists(f):
            h.update(fn); h.update(open(f, "rb").read())
    rg = os.path.join(d, "render_geoms.npz")                           # true-shape points (pts_true)
    if os.path.exists(rg):
        h.update(open(rg, "rb").read())
    uh = h.hexdigest()[:8]
    return os.path.join(BANK_CACHE, os.path.abspath(root).strip("/").replace("/", "__"), f"{robot}_{spacing:g}_{bh}_u{uh}.npz")


def collate_dedup(batch):
    """collate, but the ray maps (one per episode and camera: same for every frame of an episode) are sent once
    per episode: ray (U, C, 3, H, W) + ray_idx (B,) (train_stage1.prepare expands them on the GPU)."""
    rays = [b.pop("ray") for b in batch]
    out = collate(batch)
    keys, uniq, idx = {}, [], []
    for b, r in zip(batch, rays):
        k = (b["root"], b["episode"])
        if k not in keys:
            keys[k] = len(uniq); uniq.append(r)
        idx.append(keys[k])
    out["ray"], out["ray_idx"] = torch.stack(uniq), torch.tensor(idx)
    return out


class EpisodeChunkSampler(Sampler):
    """Shuffled chunks of `chunk` consecutive-in-storage time steps from one episode (random order inside)."""

    def __init__(self, ds: SegLoomFrames, chunk=8, seed=0):
        self.ds, self.chunk, self.seed, self.epoch = ds, chunk, seed, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        by_ep = {}
        for idx, (i, _) in enumerate(self.ds.items):
            by_ep.setdefault(i, []).append(idx)
        chunks = []
        for idxs in by_ep.values():
            idxs = idxs[:]
            rng.shuffle(idxs)
            chunks += [idxs[k:k + self.chunk] for k in range(0, len(idxs), self.chunk)]
        rng.shuffle(chunks)
        for c in chunks:
            yield from c

    def __len__(self):
        return len(self.ds)


class MixedChunkSampler(Sampler):
    """Endless stream over several datasets joined with ConcatDataset (in the same order): each chunk of `chunk`
    time steps comes from one episode of dataset k with probability weights[k], so a batch mixes the sources at
    about those ratios regardless of their sizes. Each source reshuffles its episode chunks when exhausted."""

    def __init__(self, datasets, weights, chunk=4, seed=0):
        self.ds, self.chunk, self.seed = datasets, chunk, seed
        w = np.asarray(weights, float)
        self.w = w / w.sum()
        self.off = np.cumsum([0] + [len(d) for d in datasets])[:-1]

    def _chunks(self, k, rng):
        by_ep = {}
        for idx, (i, _) in enumerate(self.ds[k].items):
            by_ep.setdefault(i, []).append(idx + int(self.off[k]))
        while True:
            ch = []
            for idxs in by_ep.values():
                idxs = idxs[:]
                rng.shuffle(idxs)
                ch += [idxs[j:j + self.chunk] for j in range(0, len(idxs), self.chunk)]
            rng.shuffle(ch)
            yield from ch

    def __iter__(self):
        rng = random.Random(self.seed)
        gens = [self._chunks(k, random.Random(self.seed * 1000 + k)) for k in range(len(self.ds))]
        while True:
            k = rng.choices(range(len(self.ds)), weights=self.w)[0]
            yield from next(gens[k])

    def __len__(self):
        return sum(len(d) for d in self.ds)


BANK_CACHE = os.environ.get("SEGLOOM_BANK_CACHE", os.path.expanduser("~/yuri/seg-loom/data/bank_cache"))


class RobotBank:
    """Per-robot static data on a device: kinematics of approx/true URDF and surface points."""

    def __init__(self, spacing=0.0015, device="cpu", kin_only=False):
        self.spacing, self.dev, self.c = spacing, device, {}
        self.write_cache = True
        self.kin_only = kin_only            # kinematics only, no surface points (workers of hypothesis gpu="pose")

    def get(self, root, robot, bodies=None):
        key = (root, robot)
        if key not in self.c:
            from .fk import URDFKinematics
            from .points import points_from_render_geoms, points_from_urdf
            d = os.path.join(root, "robots", robot)
            kt = URDFKinematics.from_file(os.path.join(d, "true.urdf"))
            ka = URDFKinematics.from_file(os.path.join(d, "approx.urdf"))
            bodies = bodies or kt.links
            if self.kin_only:
                self.c[key] = dict(kin_true=kt, kin_approx=ka, bodies=bodies,
                                   body_idx_approx=[ka.links.index(b) for b in bodies],
                                   body_idx_true=[kt.links.index(b) for b in bodies])
                return self.c[key]
            default = True
            # surface points are computed once per robot and body list, then read from this cache
            cf = bank_cache_file(root, robot, self.spacing, bodies)
            if default and os.path.exists(cf):
                z = np.load(cf)
                Pa, Na, La, Pg, Ng, Lg = (z[k] for k in ("Pa", "Na", "La", "Pg", "Ng", "Lg"))
            else:
                Pa, Na, La = points_from_urdf(ka, self.spacing, link_names=bodies)
                Pg, Ng, Lg, _ = points_from_render_geoms(os.path.join(d, "render_geoms.npz"), self.spacing)
                if default and self.write_cache:
                    os.makedirs(os.path.dirname(cf), exist_ok=True)
                    tmp = cf + f".{os.getpid()}.tmp.npz"
                    np.savez(tmp, Pa=Pa, Na=Na, La=La, Pg=Pg, Ng=Ng, Lg=Lg); os.replace(tmp, cf)
            t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=self.dev)
            self.c[key] = dict(kin_true=kt, kin_approx=ka, bodies=bodies,
                               pts_approx=t(Pa), nrm_approx=t(Na), link_approx=t(La, torch.long),
                               pts_true=t(Pg), nrm_true=t(Ng), link_true=t(Lg, torch.long),
                               body_idx_approx=[ka.links.index(b) for b in bodies],
                               body_idx_true=[kt.links.index(b) for b in bodies])
        return self.c[key]


class GpuBank:
    """Approx-URDF surface points (link frame), normals and link index of every robot, kept on the GPU after the
    first use (read from the RobotBank cache file; computed through RobotBank if missing)."""

    def __init__(self, spacing, dev):
        self.spacing, self.dev, self.c, self.cpu = spacing, dev, {}, None

    def get(self, root, robot, bodies):
        key = (root, robot)
        if key not in self.c:
            cf = bank_cache_file(root, robot, self.spacing, bodies)
            if os.path.exists(cf):
                z = np.load(cf)
                Pa, Na, La = z["Pa"], z["Na"], z["La"]
            else:
                self.cpu = self.cpu or RobotBank(self.spacing)
                R = self.cpu.get(root, robot, bodies)
                Pa, Na, La = R["pts_approx"], R["nrm_approx"], R["link_approx"]
                self.cpu.c.pop(key, None)
            t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt).to(self.dev)
            self.c[key] = (t(Pa), t(Na), t(La, torch.long))
        return self.c[key]

    def batch(self, b):
        """(B, N, 3) world points / normals / target points, labels (B, N) (0 = pad), link-frame points (B, N, 3)
        from the workers' link poses hp_Tl (approx, q_enc) and hp_Tlt (true, q_true)."""
        dev = self.dev
        Tl, Tlt = b["hp_Tl"].to(dev, non_blocking=True), b["hp_Tlt"].to(dev, non_blocking=True)
        sets = [self.get(r, rb, bo) for r, rb, bo in zip(b["root"], b["robot"], b["robot_bodies"])]
        n = [len(x[0]) for x in sets]
        B, N = len(sets), max(n)
        P, Nr, L = (torch.cat([x[i] for x in sets]) for i in range(3))
        bi = torch.repeat_interleave(torch.arange(B, device=dev), torch.tensor(n, device=dev))
        pos = torch.cat([torch.arange(k, device=dev) for k in n])
        T, Tt = Tl[bi, L], Tlt[bi, L]
        rot = lambda T, X: (T[:, :3, :3] @ X[:, :, None])[..., 0]
        out = [torch.zeros(B, N, 3, device=dev) for _ in range(4)]
        for o, val in zip(out, (rot(T, P) + T[:, :3, 3], rot(T, Nr), rot(Tt, P) + Tt[:, :3, 3], P)):
            o[bi, pos] = val
        lab = torch.zeros(B, N, dtype=torch.long, device=dev)
        lab[bi, pos] = L + 1
        return out[0], out[1], lab, out[2], out[3]


def hypothesis_gpu(b, spacing, r_max, M, surface, dev, bank=None):
    """GPU version of SegLoomFrames._hypothesis + _correspondences for a whole batch made with hypothesis
    gpu=True (the workers only return the robot points and the noisy camera) or gpu="pose" (only the link poses;
    the points come from `bank`, a GpuBank). Returns (B, C, ...) tensors under the same keys as the CPU path."""
    from .camera import project
    from .geometry import inv_T
    from .points import splat_labels
    g = lambda k: b[k].to(dev, non_blocking=True)
    if "hp_Tl" in b:
        pw, nw, lab_p, tgt, P = bank.batch(b)
    else:
        pw, nw, lab_p, tgt, P = g("hp_pw"), g("hp_nw"), g("hp_lab"), g("hp_tgt"), g("hp_P")
    Tn, Tg = g("T_noisy"), g("T_base_cam")
    B, C = Tn.shape[:2]
    N = pw.shape[1]
    V = B * C
    fl = lambda x: x.flatten(0, 1)
    def to_cam(T, X):                                       # T (B, C, 4, 4), X (B, N, 3) -> (B*C, N, 3)
        Ti = inv_T(T.flatten(0, 1)).view(B, C, 4, 4)
        return fl(torch.einsum("bcij,bnj->bcni", Ti[..., :3, :3], X) + Ti[:, :, None, :3, 3])
    pc = to_cam(Tn, pw)
    Rcb = inv_T(Tn.flatten(0, 1)).view(B, C, 4, 4)[..., :3, :3]
    nc = fl(torch.einsum("bcij,bnj->bcni", Rcb, nw))
    labs = lab_p[:, None].expand(B, C, N).flatten(0, 1)
    mask = labs > 0
    cams = dict(K=fl(g("cam_K")), dist=fl(g("cam_dist")), kind=fl(g("cam_kind")), size=fl(g("cam_size")))
    valid = fl(g("valid"))
    Hp, Wp = valid.shape[-2:]
    lab, dep = splat_nosync(pc, labs.clamp(0, 255), cams, Hp, Wp, spacing, r_max, mask & ((nc * pc).sum(-1) < 0))
    lab = lab * valid
    dep = dep * valid
    out = dict(hyp_lab=lab.view(B, C, Hp, Wp), hyp_dep=dep.view(B, C, Hp, Wp))
    if not M:
        return out
    uvh, okh = project(pc, cams)
    ui, vi = uvh[..., 0].round().long(), uvh[..., 1].round().long()
    W_, H_ = cams["size"][:, None, 0], cams["size"][:, None, 1]
    inside = okh & mask & (ui >= 0) & (vi >= 0) & (ui < W_) & (vi < H_)
    ar = torch.arange(V, device=dev)[:, None]
    zbuf = dep[ar, vi.clamp(0, Hp - 1), ui.clamp(0, Wp - 1)]
    vis = inside & ((nc * pc).sum(-1) < 0) & (zbuf > 0) & ((pc[..., 2] - zbuf).abs() < 0.01 + 0.02 * zbuf)
    cams_t = dict(cams, K=fl(g("cam_K_true")), dist=fl(g("cam_dist_true")))
    uvt, okt = project(to_cam(Tg, tgt), cams_t)
    vis = vis & okt
    if surface:
        ut, vt = uvt[..., 0].round().long(), uvt[..., 1].round().long()
        it = (ut >= 0) & (vt >= 0) & (ut < W_) & (vt < H_)
        lt = fl(g("vis"))[ar, vt.clamp(0, Hp - 1), ut.clamp(0, Wp - 1)].long()
        vis = vis & it & (lt == labs)
    score = torch.where(vis, torch.rand(vis.shape, device=dev), torch.full(vis.shape, -1.0, device=dev))
    k = min(M, N)
    top, idx = score.topk(k, dim=1)
    w = (top >= 0).float()
    bi = torch.arange(B, device=dev).repeat_interleave(C)[:, None]
    pad = lambda x: torch.cat([x, x.new_zeros((V, M - k) + x.shape[2:])], 1) if k < M else x
    X = pad(pw[bi, idx] * w[..., None]); PL = pad(P[bi, idx] * w[..., None]); LL = pad((labs[ar, idx] - 1).clamp_min(0) * w.long())
    UH = pad(uvh[ar, idx] * w[..., None]); UT = pad(uvt[ar, idx] * w[..., None]); w = pad(w)
    v = lambda x: x.view(B, C, *x.shape[1:])
    out.update(corr_X=v(X), corr_uvh=v(UH), corr_uvt=v(UT), corr_w=v(w), corr_P=v(PL), corr_L=v(LL))
    return out


def splat_nosync(p_cam, labels, cams, H, W, spacing, r_max, mask, k=1.2):
    """points.splat_labels with one host sync (points compacted once, fixed offset range, no per-offset
    compaction): same output. Matters when the GPU is time-shared: every sync waits for a time slice."""
    from .camera import project
    B, N, _ = p_cam.shape
    dev = p_cam.device
    uv, valid = project(p_cam, cams)
    u0, v0 = uv[..., 0].round().long(), uv[..., 1].round().long()
    R = int(r_max)
    valid = valid & mask & (u0 >= -R) & (u0 < W + R) & (v0 >= -R) & (v0 < H + R)
    bi, ni = valid.nonzero(as_tuple=True)                                       # the one sync
    P, uvx, uvy, u0, v0, lab = p_cam[bi, ni], uv[bi, ni, 0], uv[bi, ni, 1], u0[bi, ni], v0[bi, ni], labels[bi, ni]
    f = cams["K"][bi, :2].mean(-1)
    z = P[:, 2].clamp_min(1e-6)
    r2 = ((spacing * f / z * k).clamp(0, r_max)) ** 2
    key = ((z * 1e4).long().clamp(0, (1 << 40) - 1) << 8) | lab.long()
    big = torch.iinfo(torch.long).max
    M = len(bi)
    buf = torch.full((B * H * W + M,), big, dtype=torch.long, device=dev)       # tail: one dump slot per point
    dump = B * H * W + torch.arange(M, device=dev)
    base = bi * (H * W)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            dmin2 = max(0.0, abs(dx) - 0.5) ** 2 + max(0.0, abs(dy) - 0.5) ** 2
            u, v = u0 + dx, v0 + dy
            ok = (r2 >= dmin2) & ((uvx - u) ** 2 + (uvy - v) ** 2 <= r2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            flat = torch.where(ok, base + v.clamp(0, H - 1) * W + u.clamp(0, W - 1), dump)
            buf.scatter_reduce_(0, flat, key, reduce="amin")
    buf = buf[:B * H * W].view(B, H, W)
    hit = buf != big
    lab = torch.where(hit, buf & 255, torch.zeros_like(buf)).to(torch.uint8)
    depth = torch.where(hit, (buf >> 8).float() * 1e-4, torch.zeros_like(buf, dtype=torch.float))
    return lab, depth
