"""Baselines from "Masked Visual Actions for Unified World Modeling" (arXiv 2607.19343) on our eval splits.

That paper gets the robot mask either by
  (a) SAM 3 with a text prompt ("A robotic arm") on the image: no robot model, no calibration, but only for
      frames that already exist (it cannot draw a motion that has not happened), and no link labels;
  (b) rendering the robot URDF at the joint states through a calibrated camera (AprilTag): works for planned
      motions, needs the robot model + calibration.
Both are scored with the metric train_stage1.evaluate uses (pixel-pooled IoU over the valid pixels, groups
all / real / procgen / <group>/<cam>), on the same frames eval_link2d.py uses (seed 20261126, every --stride-th
frame, scale 0.5), so the stage-1 network can be put next to them:

  sam3                 SAM 3 text prompt -> one robot mask                       (visible; amodal for reference)
  render_oracle        true geometry + q_true + true camera + true lens          (sanity check: must be ~1)
  render_calib         true geometry + q_enc + calibration-size camera/lens error (paper (b): exact robot model)
  render_calib_approx  approx URDF + q_enc + calibration-size error              (paper (b) with an approx URDF)
  render_rough         approx URDF + q_enc + rough camera (training noise)       (no calibration at all)

Renders are mesh renders (scripts/mva_render.py, the dataset's own MuJoCo renderer) at full resolution, downscaled
like the dataset labels. Calibration-size error: rotation N(0, 0.2 deg), translation N(0, 3 mm) per axis (wrist
x 0.25, as in training), ChArUco-like lens error (data.noisy_model level 1; results/charuco). Renders are amodal;
their visible mask is render & not-occluded-in-the-true-image (a renderer with perfect scene depth).

    python scripts/baseline_mva.py --data data/eval data/eval_real/i000 data/eval_real2/i000 --out results/mva/base.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from shadow.camera_model import CameraModel  # noqa: E402
from shadow.learn.data import CAMS, RobotBank, SegLoomFrames, noisy_model, q_names  # noqa: E402
from shadow.learn.geometry import make_T, so3_exp  # noqa: E402
from train_stage1 import is_real  # noqa: E402

RENDERS = {   # geometry, joints, camera rotation (deg), translation (m), lens noise level
    "render_oracle": ("true", "q_true", 0.0, 0.0, 0.0),
    "render_calib": ("true", "q_enc", 0.2, 0.003, 1.0),
    "render_calib_approx": ("approx", "q_enc", 0.2, 0.003, 1.0),
    "render_rough": ("approx", "q_enc", 3.0, 0.03, 1.0),
}


def acc_add(acc, key, name, inter, union):
    a = acc.setdefault(key, {}).setdefault(name, [0.0, 0.0])
    a[0] += inter; a[1] += union


def iou_parts(pred, y, valid):
    p, y = pred & valid, y & valid
    return float((p & y).sum()), float((p | y).sum())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/eval"])
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--methods", nargs="+", default=["sam3", *RENDERS])
    ap.add_argument("--prompt", default="robotic arm")
    ap.add_argument("--sam-thr", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=None, help="first N frames per split only (smoke test)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="+", default=None, help="only combine these .sums files (one per run) into --out")
    a = ap.parse_args()
    if a.merge:
        acc = {}
        for f in a.merge:
            for k, d in json.load(open(f))["sums"].items():
                for s_, v in d.items():
                    acc_add(acc, k.split("|")[0] + "|" + k.split("|")[1], s_, *v)
        a.data = a.merge
        return report(acc, a)
    dev = "cuda"
    renders = [m for m in a.methods if m in RENDERS]
    sam = proc = tok = None
    if "sam3" in a.methods:
        from transformers import Sam3Model, Sam3Processor
        proc = Sam3Processor.from_pretrained("facebook/sam3")
        sam = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
        tok = proc(text=a.prompt, return_tensors="pt").to(dev)
    from mva_render import RobotMeshScene
    acc, t0 = {}, time.time()
    bank = RobotBank(0.003, "cpu", kin_only=True)
    scenes = {}
    for root in a.data:
        ds = SegLoomFrames([root], scale=a.scale, seed=20261126, deterministic=True)
        idx = list(range(0, len(ds), a.stride))[:a.limit]
        start = 0
        if a.out and os.path.exists(a.out + ".sums"):           # resume: running sums + position of a killed run
            st = json.load(open(a.out + ".sums"))
            if root in st.get("done", []):
                acc = st["sums"]
                print(f"{root}: already done (resumed sums)", flush=True)
                continue
            if st.get("root") == root:
                acc, start = st["sums"], st["next"]
                print(f"{root}: resuming at frame {start}/{len(idx)}", flush=True)
        for n_done, k in enumerate(idx):
            if n_done < start:
                continue
            b = ds[k]
            g = "real" if is_real(b["robot"]) else "procgen"
            nb = int(b["n_bodies"])
            edir = os.path.join(root, "episodes", b["episode"])
            meta = json.load(open(os.path.join(edir, "meta.json")))
            rdir = os.path.join(root, "robots", b["robot"])
            if renders:
                R = bank.get(root, b["robot"], b["robot_bodies"])
                A = np.load(os.path.join(edir, "arrays.npz"))
                names = q_names(meta, A["q_enc"].shape[1])
                Tl = {}
                for which, qk in {(RENDERS[m][0], RENDERS[m][1]) for m in renders}:
                    q = torch.from_numpy(A[qk][b["t"]]).float()[None]
                    Tl[(which, qk)] = R[f"kin_{which}"].fk(q, names)[0, R[f"body_idx_{which}"]].double().numpy()
                need = [w_ for w_ in {RENDERS[m][0] for m in renders} if (rdir, w_) not in scenes]
                if need and len(scenes) > 16:                     # free GL contexts of earlier robots, not this one's
                    for k_ in [k_ for k_ in scenes if k_[0] != rdir]:
                        scenes.pop(k_).close()
                for which in need:
                    scenes[(rdir, which)] = RobotMeshScene(rdir, b["robot_bodies"], which)
            for c, cam in enumerate(CAMS):
                valid = b["valid"][c]
                am = (b["am_r"][c] >= 1) & (b["am_r"][c] <= nb)
                vs = (b["vis"][c] >= 1) & (b["vis"][c] <= nb)
                occl = am & ~vs                                   # robot pixels hidden by the scene in the true image
                preds = {}
                if sam is not None:
                    pm = sam_mask(sam, proc, tok, b["rgb"][c], valid, a.sam_thr, dev)
                    preds["sam3"] = (pm, pm)
                h, w = int(b["cam_size"][c][1]), int(b["cam_size"][c][0])
                m_true = meta["cameras"][cam]["model"]
                for name in renders:
                    which, qk, rot, tr, ln = RENDERS[name]
                    rng = np.random.default_rng([20261126, k, c, 7])
                    w_ = torch.from_numpy(rng.normal(0, np.deg2rad(rot), 3)).float()
                    t_ = torch.from_numpy(rng.normal(0, tr * (0.25 if cam == "wrist" else 1.0), 3)).float()
                    Tn = A[f"T_base_cam_{cam}"][b["t"]] @ make_T(so3_exp(w_[None]), t_[None])[0].double().numpy()
                    mm = noisy_model(m_true, rng, ln) if ln else m_true
                    cm = CameraModel(mm["width"], mm["height"], mm["fx"], mm["fy"], mm["cx"], mm["cy"], mm["kind"],
                                     np.asarray(mm["dist"], float))
                    lab = scenes[(rdir, which)].render(Tl[(which, qk)], Tn, cm)
                    if a.scale != 1:
                        lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
                    pa = torch.zeros_like(am)
                    pa[:h, :w] = torch.from_numpy(lab > 0)
                    preds[name] = (pa & ~occl, pa)
                for name, (pv, pa) in preds.items():
                    for key in ("all", g, f"{g}/{cam}"):
                        acc_add(acc, f"{name}|{key}", "iou_visible", *iou_parts(pv, vs, valid))
                        acc_add(acc, f"{name}|{key}", "iou_amodal", *iou_parts(pa, am, valid))
            if (n_done + 1) % 100 == 0:
                print(f"{root}: {n_done + 1}/{len(idx)} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
            if a.out and (n_done + 1) % 200 == 0:
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                json.dump(dict(done=a.data[:a.data.index(root)], root=root, next=n_done + 1, sums=acc),
                          open(a.out + ".sums.tmp", "w"))
                os.replace(a.out + ".sums.tmp", a.out + ".sums")
        print(f"{root}: {len(idx)} frames done, {(time.time() - t0) / 60:.1f} min", flush=True)
        if a.out:                                              # running sums so far (a crash keeps finished splits)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(dict(done=a.data[:a.data.index(root) + 1], sums=acc), open(a.out + ".sums", "w"))

    report(acc, a)


def report(acc, a):
    out = {}
    for k, d in acc.items():
        m, g = k.split("|")
        out.setdefault(m, {})[g] = {s: v[0] / max(v[1], 1) for s, v in d.items()}
    print(f"\n{'method':20s} {'group':16s} {'IoU visible':>11s} {'IoU amodal':>11s}")
    for m in out:
        for g in sorted(out[m], key=lambda g: (g.count("/"), g)):
            r = out[m][g]
            print(f"{m:20s} {g:16s} {r['iou_visible']:11.3f} {r['iou_amodal']:11.3f}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(data=a.data, stride=a.stride, scale=a.scale, prompt=a.prompt, renders=RENDERS, methods=out),
                  open(a.out, "w"), indent=1)


def sam_mask(sam, proc, tok, rgb, valid, thr, dev):
    """Union of the SAM 3 instances for the text prompt, on the valid (unpadded) part of the image."""
    ys, xs = torch.nonzero(valid, as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    img = rgb[:, y0:y1, x0:x1].permute(1, 2, 0).numpy()
    inp = proc(images=img, return_tensors="pt").to(dev)
    o = sam(pixel_values=inp.pixel_values.to(torch.bfloat16), input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
    r = proc.post_process_instance_segmentation(o, threshold=thr, mask_threshold=0.5,
                                                target_sizes=inp.get("original_sizes").tolist())[0]
    m = torch.zeros(valid.shape, dtype=torch.bool)
    if len(r["masks"]):
        m[y0:y1, x0:x1] = r["masks"].any(0).cpu()
    return m


if __name__ == "__main__":
    main()
