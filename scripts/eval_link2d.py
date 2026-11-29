"""2D link-point accuracy of a stage-1 checkpoint, without any camera-pose solve.

For robot points sampled on each link (visible in the true image), compare in pixels:
  rough  = where the approx URDF at the encoder angles lands through the rough (perturbed) camera  (input only)
  net    = rough + the network's displacement                                                       (our output)
  truth  = where that link point really is (true FK / camera / lens)
Per point and per link (centroid of the link's points in one view). This is what matters when the output is
"which pixels are the robot and where each link is", whatever the URDF / pose errors behind it.

    python scripts/eval_link2d.py out/surf_check/last.pt --data data/eval --out out/link2d/surf.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from shadow.learn.data import SegLoomFrames, collate  # noqa: E402
from train_stage1 import CAMS, Stage1Net, is_real, prepare, sample_flow  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", nargs="+", default=["data/eval"])
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lens-noise", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda"
    s = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ta = s["args"]
    net = Stage1Net(pretrained=False).to(dev).eval()
    net.load_state_dict(s["net"])
    # target "surface" whatever the checkpoint was trained on: uvt = the TRUE pixel of the link point
    hyp = dict(rot_deg=ta["rot_deg"], trans_m=ta["trans_m"], spacing=ta["spacing"], r_max=ta["r_max"], corr=ta["corr"],
               target="surface", lens_noise=a.lens_noise, keypoints=True)
    ds = SegLoomFrames(a.data, scale=ta["scale"], hypothesis=hyp, seed=20261126, deterministic=True)
    dl = DataLoader(Subset(ds, list(range(0, len(ds), a.stride))), a.batch, num_workers=a.workers, collate_fn=collate)
    acc = {}   # group -> dict(pt_rough, pt_net, ln_rough, ln_net)

    def add(g, k, v):
        acc.setdefault(g, {}).setdefault(k, []).extend(v)
    for b in dl:
        x, t = prepare(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, flow = net(x)
        disp = sample_flow(flow.float(), t["uvh"], *x.shape[-2:])
        uvh, uvt, w, L = t["uvh"], t["uvt"], t["w"] > 0, t["L"]
        e_r, e_n = (uvh - uvt).norm(dim=-1), (uvh + disp - uvt).norm(dim=-1)
        KU, KC, KT = (b[k].to(dev).flatten(0, 1) for k in ("kp_uvh", "kp_cand", "kp_uvt"))
        pred = uvh + disp
        for v in range(uvh.shape[0]):
            m = w[v]
            robot, cam = b["robot"][v // len(CAMS)], CAMS[v % len(CAMS)]
            gs = ("all", "real" if is_real(robot) else "procgen")
            gs = gs + tuple(f"{g}/{cam}" for g in gs[1:])
            if cam == "wrist":
                kn_ = {0: "pinhole", 1: "brown", 2: "fisheye"}[int(t["cams"]["kind"][v])]
                gs = gs + (f"{gs[1]}/wrist_{kn_}",)
            # skeleton keypoints: carry the URDF keypoint with the 2D similarity that maps its link's points
            # (rough pixel -> network pixel); the link with the most visible points among those it is rigid on
            kr, kn, found, n_cand = [], [], 0, 0
            ks = torch.nonzero(KT[v, :, 2] > 0)[:, 0]
            for k in ks.tolist():
                bs = torch.nonzero(KC[v, k])[:, 0]
                if len(bs) == 0:
                    continue
                cnt = torch.stack([(m & (L[v] == bb)).sum() for bb in bs])
                bb = int(bs[cnt.argmax()])
                gt = KT[v, k, :2]
                n_cand += 1
                if cnt.max() < 3:
                    continue
                found += 1
                kr.append(float((KU[v, k, bb] - gt).norm()))      # same keypoints as kp_net (fair comparison)
                ml = m & (L[v] == bb)
                zs = torch.complex(uvh[v][ml][:, 0], uvh[v][ml][:, 1]); zd = torch.complex(pred[v][ml][:, 0], pred[v][ml][:, 1])
                ms, md = zs.mean(), zd.mean()
                den = ((zs - ms).abs() ** 2).sum()
                zk = torch.complex(KU[v, k, bb, 0], KU[v, k, bb, 1])
                if den > 4.0 * len(zs):          # points spread > ~2 px: similarity (rotation + scale + shift)
                    al = ((zs - ms).conj() * (zd - md)).sum() / den
                    zp = al * (zk - ms) + md
                else:                            # tiny patch: shift only
                    zp = zk + (md - ms)
                kn.append(float((torch.stack([zp.real, zp.imag]) - gt).norm()))
            for g in gs:
                add(g, "kp_rough", kr); add(g, "kp_net", kn); add(g, "kp_found", [found / n_cand] if n_cand else [])
            if m.sum() == 0:
                continue
            lr, ln = [], []
            for l in L[v][m].unique():
                ml = m & (L[v] == l)
                if ml.sum() < 3:
                    continue
                c_t = uvt[v][ml].mean(0)
                lr.append(float((uvh[v][ml].mean(0) - c_t).norm())); ln.append(float(((uvh + disp)[v][ml].mean(0) - c_t).norm()))
            for g in gs:
                add(g, "pt_rough", e_r[v][m].tolist()); add(g, "pt_net", e_n[v][m].tolist())
                add(g, "ln_rough", lr); add(g, "ln_net", ln)
    out = {}
    for g, d in acc.items():
        r = {}
        for k, v in d.items():
            v = np.asarray(v)
            if len(v) == 0:
                continue
            r[k] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), lt3=float((v < 3).mean()),
                        lt5=float((v < 5).mean()), n=len(v))
        out[g] = r
    print(f"{a.ckpt} (step {s['step']}, flow target {ta.get('flow_target', 'approx')}) on {a.data}")
    print(f"{'group':16s} | {'rough pt med/p90':>17s} | {'net pt med/p90':>15s} {'<3px':>5s} {'<5px':>5s} | "
          f"{'rough link':>10s} | {'net link med/p90':>16s} {'<3px':>5s}")
    for g in sorted(out, key=lambda g: (g.count("/"), g)):
        r = out[g]
        if "pt_net" not in r or "ln_net" not in r:
            continue
        print(f"{g:16s} | {r['pt_rough']['median']:7.2f} / {r['pt_rough']['p90']:6.2f} | {r['pt_net']['median']:6.2f} / "
              f"{r['pt_net']['p90']:6.2f} {r['pt_net']['lt3']:5.0%} {r['pt_net']['lt5']:5.0%} | "
              f"{r['ln_rough']['median']:10.2f} | {r['ln_net']['median']:7.2f} / {r['ln_net']['p90']:6.2f} {r['ln_net']['lt3']:5.0%}")
    print(f"\nskeleton keypoints (px vs true skel2d; found = keypoint's link has >= 3 visible points)")
    print(f"{'group':16s} | {'rough med/p90':>14s} | {'net med/p90':>13s} {'<3px':>5s} {'<5px':>5s} | found")
    for g in sorted(out, key=lambda g: (g.count("/"), g)):
        r = out[g]
        if "kp_net" not in r or not r["kp_net"]["n"]:
            continue
        print(f"{g:16s} | {r['kp_rough']['median']:6.2f} / {r['kp_rough']['p90']:5.2f} | {r['kp_net']['median']:5.2f} / "
              f"{r['kp_net']['p90']:5.2f} {r['kp_net']['lt3']:5.0%} {r['kp_net']['lt5']:5.0%} | {np.mean(acc[g]['kp_found']):.0%}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(ckpt=a.ckpt, step=s["step"], data=a.data, metrics=out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
