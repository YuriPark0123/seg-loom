"""Like precompute_bank.py, but with the body list the training actually asks for (meta.json robot_bodies of the
robot's first episode), so the cache file name (hash of the body list) matches SegLoomFrames' RobotBank.get calls.
Robots whose cache file already exists are skipped without loading anything.

    python scripts/precompute_bank_meta.py data/v2/train_real/i000 ... --procs 96
"""
import argparse, hashlib, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def one(job):
    root, robot, bodies, spacing = job
    import torch, cv2
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from shadow.learn.data import RobotBank
    b = RobotBank(spacing); b.write_cache = True
    b.get(root, robot, bodies)
    return robot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--spacing", type=float, default=0.003)
    ap.add_argument("--procs", type=int, default=96)
    a = ap.parse_args()
    from shadow.learn.data import BANK_CACHE
    jobs, have = [], 0
    for r in a.roots:
        first = {}
        for l in open(os.path.join(r, "manifest.jsonl")):
            e = json.loads(l)
            first.setdefault(e["robot"], e["episode"])
        for rb, ep in sorted(first.items()):
            bodies = json.load(open(os.path.join(r, "episodes", ep, "meta.json")))["robot_bodies"]
            bh = hashlib.md5("|".join(bodies).encode()).hexdigest()[:8]
            cf = os.path.join(BANK_CACHE, os.path.abspath(r).strip("/").replace("/", "__"), f"{rb}_{a.spacing:g}_{bh}.npz")
            if os.path.exists(cf):
                have += 1
            else:
                jobs.append((r, rb, bodies, a.spacing))
    print(f"{len(jobs)} robots to cache ({have} already cached)", flush=True)
    with Pool(a.procs) as p:
        for i, _ in enumerate(p.imap_unordered(one, jobs, chunksize=2)):
            if i % 500 == 0:
                print(i, flush=True)
    print("done", flush=True)
