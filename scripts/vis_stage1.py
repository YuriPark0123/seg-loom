"""Result images of a stage-1 checkpoint: one PNG per sample, one row per camera (top / front / wrist), panels
  input | ground-truth seg | predicted seg | skeleton (truth green, rough start red, network cyan).
Seg colours: visible robot = magenta, occluded part of the amodal mask = blue.
Skeleton points are carried from the approx URDF with the 2D similarity of their link's points (as in eval_link2d).

    python scripts/vis_stage1.py out/stage1_ft_r2/last.pt --data data/v2/eval --n 4 --out out/vis/eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from shadow.learn.data import SegLoomFrames, collate  # noqa: E402
from train_stage1 import CAMS, Stage1Net, prepare, sample_flow  # noqa: E402


def skel_edges(names):
    fing = [i for i, n in enumerate(names) if n.startswith("finger")]
    chain = [i for i in range(len(names)) if i not in fing]
    e = list(zip(chain[:-1], chain[1:]))
    hub = names.index("tcp") if "tcp" in names else chain[-1]
    return e + [(hub, f) for f in fing]


def carry_keypoints(v, KU, KC, KT, uvh, pred, m, L):
    """(K, 2) network / rough keypoints and a found flag, same rule as eval_link2d."""
    K = KT.shape[1]
    net, rough, ok = np.zeros((K, 2)), np.zeros((K, 2)), np.zeros(K, bool)
    for k in torch.nonzero(KT[v, :, 2] > 0)[:, 0].tolist():
        bs = torch.nonzero(KC[v, k])[:, 0]
        if len(bs) == 0:
            continue
        cnt = torch.stack([(m & (L[v] == bb)).sum() for bb in bs])
        if cnt.max() < 3:
            continue
        bb = int(bs[cnt.argmax()])
        ml = m & (L[v] == bb)
        zs = torch.complex(uvh[v][ml][:, 0], uvh[v][ml][:, 1]); zd = torch.complex(pred[v][ml][:, 0], pred[v][ml][:, 1])
        ms, md = zs.mean(), zd.mean()
        den = ((zs - ms).abs() ** 2).sum()
        zk = torch.complex(KU[v, k, bb, 0], KU[v, k, bb, 1])
        zp = (((zs - ms).conj() * (zd - md)).sum() / den) * (zk - ms) + md if den > 4.0 * len(zs) else zk + (md - ms)
        net[k] = [float(zp.real), float(zp.imag)]; rough[k] = KU[v, k, bb].tolist(); ok[k] = True
    return net, rough, ok


def overlay(img, vis, am, a=0.5):
    o = img.copy()
    occ = am & ~vis
    o[vis] = (1 - a) * o[vis] + a * np.array([255, 0, 200])
    o[occ] = (1 - a) * o[occ] + a * np.array([0, 140, 255])
    return o


def draw_skel(img, uv, ok, edges, col, r=3, th=2):
    for i, j in edges:
        if ok[i] and ok[j]:
            cv2.line(img, tuple(int(x) for x in uv[i]), tuple(int(x) for x in uv[j]), col, th, cv2.LINE_AA)
    for i in np.nonzero(ok)[0]:
        cv2.circle(img, tuple(int(x) for x in uv[i]), r, col, -1, cv2.LINE_AA)


def label(img, lines):
    for j, s in enumerate(lines):
        cv2.putText(img, s, (6, 20 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (6, 20 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=4, help="samples (spread evenly over the set)")
    ap.add_argument("--h", type=int, default=360, help="panel height in px (each panel is cropped around the robot)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    s = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ta = s["args"]
    net = Stage1Net(pretrained=False).to(dev).eval(); net.load_state_dict(s["net"])
    hyp = dict(rot_deg=ta["rot_deg"], trans_m=ta["trans_m"], spacing=ta["spacing"], r_max=ta["r_max"], corr=ta["corr"],
               target="surface", lens_noise=0.0, keypoints=True)
    ds = SegLoomFrames([a.data], scale=ta["scale"], hypothesis=hyp, seed=20261126, deterministic=True)
    idx = np.linspace(0, len(ds) - 1, a.n * 10 + 2)[1:-1].astype(int).tolist()     # candidates; keep samples whose
    done = 0                                                                         # robot shows in every camera
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for i in idx:
        if done >= a.n:
            break
        smp = ds[i]
        nbv = int(smp["n_bodies"])
        if any((((smp["am_r"][v] >= 1) & (smp["am_r"][v] <= nbv)).sum()) < 200 for v in range(len(CAMS))):
            continue
        done += 1
        b = collate([smp])
        x, t = prepare(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seg, flow = net(x)
        seg = seg.float()
        disp = sample_flow(flow.float(), t["uvh"], *x.shape[-2:])
        uvh, uvt, w, L = t["uvh"], t["uvt"], t["w"] > 0, t["L"]
        pred = uvh + disp
        KU, KC, KT = (b[k].to(dev).flatten(0, 1) for k in ("kp_uvh", "kp_cand", "kp_uvt"))
        robot = b["robot"][0]
        ep = b["episode"][0] if "episode" in b else None
        try:
            names = json.load(open(os.path.join(a.data, "episodes", ep, "meta.json")))["skeleton_names"]
        except Exception:
            names = [f"k{j}" for j in range(int((KT[0, :, 2] > 0).sum()))]
        edges = [(p, q) for p, q in skel_edges(names) if max(p, q) < KT.shape[1]]
        rgb = b["rgb"][0].permute(0, 2, 3, 1).numpy()                       # (C, H, W, 3) RGB uint8
        rows, info = [], dict(robot=robot, sample=i, views={})
        for v, cam in enumerate(CAMS):
            img = rgb[v].astype(np.float32)
            valid = t["valid"][v].bool().cpu().numpy()
            gv, ga = t["vis"][v].bool().cpu().numpy(), t["am"][v].bool().cpu().numpy()
            pv, pa = (seg[v, 1] > 0).cpu().numpy() & valid, (seg[v, 0] > 0).cpu().numpy() & valid
            iou = lambda p, g: (p & g & valid).sum() / max(((p | g) & valid).sum(), 1)
            i_a, i_v = iou(pa, ga), iou(pv, gv)
            kn, kr, ok = carry_keypoints(v, KU, KC, KT, uvh, pred, w[v], L)
            gt = KT[v, :, :2].cpu().numpy(); gok = (KT[v, :, 2] > 0).cpu().numpy()
            e_n = np.linalg.norm(kn - gt, axis=1)[ok]; e_r = np.linalg.norm(kr - gt, axis=1)[ok]
            # crop: around the robot (truth + prediction + keypoints) inside the valid image area, then scale to a.h px
            ys, xs = np.nonzero(valid)
            vy0, vy1, vx0, vx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            ry, rx = np.nonzero(ga | pa)
            pts = np.concatenate([gt[gok], kn[ok], kr[ok]], 0) if (gok.any() or ok.any()) else np.zeros((0, 2))
            if len(ry):
                ax, ay = np.concatenate([rx, pts[:, 0]]), np.concatenate([ry, pts[:, 1]])
                cx, cy = (ax.min() + ax.max()) / 2, (ay.min() + ay.max()) / 2
                hh = max(ay.max() - ay.min(), (ax.max() - ax.min()) * 0.75) * 1.35 + 16       # 4:3 crop, 35 % margin
            else:
                cx, cy, hh = (vx0 + vx1) / 2, (vy0 + vy1) / 2, 1e9
            hh = min(hh, vy1 - vy0, (vx1 - vx0) * 0.75); ww = hh / 0.75
            x0 = int(round(min(max(cx - ww / 2, vx0), vx1 - ww))); y0 = int(round(min(max(cy - hh / 2, vy0), vy1 - hh)))
            x1, y1 = x0 + int(round(ww)), y0 + int(round(hh))
            sc = a.h / (y1 - y0)
            big = lambda im: cv2.resize(np.ascontiguousarray(im[y0:y1, x0:x1]).astype(np.uint8), None, fx=sc, fy=sc,
                                        interpolation=cv2.INTER_LINEAR)
            tr = lambda uv: (uv - np.array([x0, y0])) * sc
            p0, p1, p2 = big(img), big(overlay(img, gv, ga)), big(overlay(img, pv, pa))
            p3 = big(img * 0.6 + 40)
            draw_skel(p3, tr(gt), gok, edges, (40, 200, 40), 7, 6)
            draw_skel(p3, tr(kr), ok, edges, (240, 60, 60), 4)
            draw_skel(p3, tr(kn), ok, edges, (60, 230, 255), 4)
            kind = {0: "pinhole", 1: "brown", 2: "fisheye"}[int(t["cams"]["kind"][v])]
            km = lambda e: f"{np.median(e):.1f}" if len(e) else "-"
            label(p0, [f"{cam} camera ({kind})", robot])
            label(p1, ["ground truth seg", "magenta visible / blue occluded"])
            label(p2, ["predicted seg", f"IoU amodal {i_a:.2f} / visible {i_v:.2f}"])
            label(p3, [f"skeleton: rough {km(e_r)} px -> net {km(e_n)} px", "green truth / red rough / cyan net"])
            sep = np.full((a.h, 4, 3), 255, np.uint8)
            rows.append(np.concatenate([p0, sep, p1, sep, p2, sep, p3], 1))
            info["views"][cam] = dict(kind=kind, iou_amodal=round(float(i_a), 3), iou_visible=round(float(i_v), 3),
                                      kp_rough_px=float(np.median(e_r)) if len(e_r) else None,
                                      kp_net_px=float(np.median(e_n)) if len(e_n) else None)
        W = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        fn = os.path.join(a.out, f"{os.path.basename(a.data.rstrip('/'))}_{i:05d}_{robot}.png")
        cv2.imwrite(fn, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
        info["file"] = os.path.basename(fn); summ.append(info)
        print(fn, json.dumps(info["views"]), flush=True)
    json.dump(dict(ckpt=a.ckpt, step=s["step"], data=a.data, samples=summ),
              open(os.path.join(a.out, f"{os.path.basename(a.data.rstrip('/'))}_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
