# -*- coding: utf-8 -*-
"""Timing of DASDE-Net.

Same definition as the sec column of the baselines: wall-clock time of a
whole split on a single core, in a single-threaded process with the libraries
already loaded (every process first fits a small synthetic problem, see
warm_up). DASDE-Net fits one fixed configuration, so fit_sec is the complete
procedure: ten networks, each with three teachers and one student. The
prediction time on the test fold (pred_sec) and the size of the delivered
model are recorded as well; params counts the trained parameters of the ten
students plus the entries of the matrix D, which they share.
23 data sets x k 0-2 (the three folds of seed 0) = 69 splits.

Run from the package root:
    python experiments/efficiency/eff_time.py --out timing.csv --jobs 48
The released file is results/efficiency/dasde_net_timing_69.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                     # before numpy and torch

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dasde_net"))

DATA = Path("data/singlelabel")
FIELDS = ["ds", "k", "E", "fit_sec", "pred_sec", "n_tr", "n_te", "params"]


def load(ds):
    raw = np.load(DATA / ds / "raw.npz", allow_pickle=True)
    return (np.asarray(raw["X"], dtype=np.float64),
            np.asarray(raw["y"]).ravel())


def warm_up():
    """Load the libraries of a process; not part of the timing."""
    import dasde_net
    rng = np.random.default_rng(0)
    dasde_net.fit_two_stage(rng.normal(size=(60, 3)), np.arange(60) % 2,
                           np.arange(60), 0)


def one(t):
    ds, k = t
    import dasde_net
    X, y = load(ds)
    fz = np.load(DATA / ds / "folds.npz", allow_pickle=True)
    tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
    seed = int(fz["meta"][k][0])
    t0 = time.time()
    m = dasde_net.fit_dasde_net(X, y, tr, seed)
    fit_sec = time.time() - t0
    t0 = time.time()
    m.predict_proba(X[te])
    pred_sec = time.time() - t0
    params = (sum(p.numel() for s in m.members for p in s.net.parameters())
              + m.members[0]._D.numel())
    return dict(ds=ds, k=k, E=";".join(str(e) for e in m.e_star_),
                fit_sec=round(fit_sec, 2), pred_sec=round(pred_sec, 4),
                n_tr=len(tr), n_te=len(te), params=int(params))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="timing.csv")
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args(argv)
    todo = []
    for d in sorted(p for p in DATA.iterdir() if (p / "raw.npz").exists()):
        _, y = load(d.name)
        todo += [(len(y) * len(np.unique(y)), d.name, k) for k in range(3)]
    todo = [(ds, k) for _, ds, k in sorted(todo, key=lambda t: (-t[0], t[1],
                                                                t[2]))]
    from multiprocessing import Pool
    with Pool(min(a.jobs, len(todo)), initializer=warm_up) as pool, \
            open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in pool.imap_unordered(one, todo, chunksize=1):
            w.writerow(r)
            fh.flush()
            print(f"{r['ds']} k{r['k']} fit={r['fit_sec']}s "
                  f"pred={r['pred_sec']}s params={r['params']}", flush=True)


if __name__ == "__main__":
    main()
