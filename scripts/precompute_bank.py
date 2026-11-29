"""Precompute RobotBank surface points of every robot of the given roots (cache read by shadow/learn/data.py).

    python scripts/precompute_bank.py data/v2/train/r0000 ... --spacing 0.003 --procs 64
"""
import argparse, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def one(job):
    root, robot, spacing = job
    import torch, cv2
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from shadow.learn.data import RobotBank
    b = RobotBank(spacing); b.write_cache = True
    b.get(root, robot)
    return robot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--spacing", type=float, default=0.003)
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    jobs = [(r, rb, a.spacing) for r in a.roots for rb in sorted(os.listdir(os.path.join(r, "robots")))]
    print(len(jobs), "robots", flush=True)
    with Pool(a.procs) as p:
        for i, _ in enumerate(p.imap_unordered(one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(i, flush=True)
    print("done", flush=True)
