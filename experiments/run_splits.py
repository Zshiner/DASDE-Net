# -*- coding: utf-8 -*-
"""Run one or more model files on the fixed splits (DASDE-Net and its variants).

Run from the package root, for example

    # DASDE-Net on the 690 splits, with its predictions
    python experiments/run_splits.py --models dasde_net/dasde_net.py \
        --out main.csv --preds preds
    # all ablation variants
    python experiments/run_splits.py --models experiments/ablation/*.py \
        --out ablation.csv
    # DASDE-Net on the TCM data set (30 splits)
    python experiments/run_splits.py --models dasde_net/dasde_net.py \
        --data data/tcm --sets piwei_syndrome --out tcm.csv --preds preds_tcm

Every model file provides fit_arm(X, y, tr, seed), which trains on the rows
tr with the seed of the split and returns an object with classes_, e_star_
and predict_proba. Each split is fitted in one single-threaded process; runs
are resumable (rows already in the output file are skipped).

Options
  --models FILE ...  model files; the arm name is the file name without .py
  --out FILE         result file (CSV)
  --preds DIR        also save the test predictions, DIR/<arm>/<ds>_k<k>.npz
                     (pred, proba, te, classes)
  --data DIR         data folder (default data/singlelabel)
  --sets A,B         data sets (default: all folders in --data)
  --only ds:k,...    only these splits
  --shard i/N        run part i of N (tasks sorted by decreasing cost and
                     dealt out in turn, so that the parts are balanced)
  --jobs N           number of processes (default: number of CPU cores)

Columns: arm, ds, k (= 3 x seed + fold), E (the E* of the networks, joined by
semicolons), the seven metrics, and per class, in sorted label order and
joined by semicolons, pc_n (test rows of the class), pc_tp (correct
predictions) and pc_pred (predictions), from which class-wise recall
(tp / n) and F1 (2 tp / (n + pred)) follow.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                     # before numpy and torch

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

FIELDS = ["arm", "ds", "k", "E", "f1_fin", "wf1_fin", "bac_fin", "gm_fin",
          "acc_fin", "auc_fin", "ap_fin", "pc_n", "pc_tp", "pc_pred"]
MODULES = {}


def metrics_of(P, cls, yt):
    """The seven metrics of the paper from class probabilities."""
    from sklearn.metrics import (average_precision_score,
                                 balanced_accuracy_score, f1_score,
                                 recall_score, roc_auc_score)
    pred = np.asarray(cls)[P.argmax(1)]
    rc = recall_score(yt, pred, average=None, labels=cls, zero_division=0)
    o = dict(f1_fin=float(f1_score(yt, pred, average="macro",
                                   zero_division=0)),
             wf1_fin=float(f1_score(yt, pred, average="weighted",
                                    zero_division=0)),
             bac_fin=float(balanced_accuracy_score(yt, pred)),
             gm_fin=float(np.prod(np.maximum(rc, 1e-12))
                          ** (1.0 / len(cls))),
             acc_fin=float((pred == yt).mean()))
    Pn = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    Yb = np.stack([(yt == c).astype(int) for c in cls], 1)
    if len(cls) == 2:
        o["auc_fin"] = float(roc_auc_score(Yb[:, 1], Pn[:, 1]))
        o["ap_fin"] = float(average_precision_score(Yb[:, 1], Pn[:, 1]))
    else:
        keep = Yb.sum(0) > 0
        o["auc_fin"] = float(roc_auc_score(Yb[:, keep], Pn[:, keep],
                                           average="macro"))
        o["ap_fin"] = float(average_precision_score(Yb[:, keep], Pn[:, keep],
                                                    average="macro"))
    return o, pred


def load_model(path):
    """Import a model file under a name of its own."""
    path = str(path)
    if path not in MODULES:
        name = "model_" + Path(path).stem
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        MODULES[path] = mod
    return MODULES[path]


def one_split(task):
    path, data, ds, k, preds = task
    arm = Path(path).stem
    try:
        root = Path(data) / ds
        raw = np.load(root / "raw.npz", allow_pickle=True)
        fz = np.load(root / "folds.npz", allow_pickle=True)
        X = np.asarray(raw["X"], dtype=np.float64)
        y = np.asarray(raw["y"]).ravel()
        tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
        m = load_model(path).fit_arm(X, y, tr, int(fz["meta"][k][0]))
        P = np.asarray(m.predict_proba(X[te]))
        cls = list(m.classes_)
        o, pred = metrics_of(P, cls, y[te])
        if preds:
            d = Path(preds) / arm
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{ds}_k{k}.npz", pred=np.asarray(pred),
                                proba=P, te=np.asarray(te),
                                classes=np.asarray(m.classes_))

        def join(v):
            return ";".join(str(int(x)) for x in v)
        yt = y[te]
        return dict(arm=arm, ds=ds, k=k, E=join(m.e_star_), **o,
                    pc_n=join((yt == c).sum() for c in cls),
                    pc_tp=join(((yt == c) & (pred == c)).sum() for c in cls),
                    pc_pred=join((pred == c).sum() for c in cls))
    except Exception:          # noqa: BLE001
        return dict(arm=arm, ds=ds, k=k, error=traceback.format_exc())


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", default="")
    ap.add_argument("--data", default="data/singlelabel")
    ap.add_argument("--sets", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    models = sorted({p for m in a.models for p in (glob.glob(m) or [m])})
    assert len({Path(p).stem for p in models}) == len(models), "arm names"
    root = Path(a.data)
    sets = ([s.strip() for s in a.sets.split(",") if s.strip()]
            or sorted(p.name for p in root.iterdir()
                      if (p / "raw.npz").exists()))
    only = {(v.split(":")[0], int(v.split(":")[1]))
            for v in a.only.split(",") if v.strip()}
    out = Path(a.out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8", newline="") as fh:
            done = {(r["arm"], r["ds"], int(r["k"]))
                    for r in csv.DictReader(fh)}
    todo = []
    for ds in sets:
        y = np.asarray(np.load(root / ds / "raw.npz",
                               allow_pickle=True)["y"]).ravel()
        cost = len(y) * len(np.unique(y))
        for k in range(len(np.load(root / ds / "folds.npz",
                                   allow_pickle=True)["meta"])):
            if not only or (ds, k) in only:
                todo += [(cost, p, ds, k) for p in models]
    todo.sort(key=lambda t: (-t[0], t[2], t[3], t[1]))
    si, sn = (int(v) for v in a.shard.split("/"))
    tasks = [(p, a.data, ds, k, a.preds) for _, p, ds, k in todo[si::sn]
             if (Path(p).stem, ds, k) not in done]
    print(f"{len(models)} models, {len(sets)} data sets, shard {a.shard}: "
          f"{len(tasks)} fits to run ({len(done)} rows present)", flush=True)
    # imported before the pool starts, so that forked workers share them
    import sklearn.metrics  # noqa: F401
    import sklearn.model_selection  # noqa: F401
    import torch  # noqa: F401
    from multiprocessing import get_context
    ctx = get_context("fork" if sys.platform.startswith("linux") else "spawn")
    header, t0, n, n_err = not out.exists(), time.time(), 0, 0
    with ctx.Pool(min(a.jobs, max(len(tasks), 1))) as pool, \
            open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if header:
            w.writeheader()
        for r in pool.imap_unordered(one_split, tasks):
            n += 1
            if "error" in r:
                n_err += 1
                print(f"ERROR {r['arm']} {r['ds']} k{r['k']}\n{r['error']}",
                      flush=True)
                continue
            w.writerow(r)
            fh.flush()
            if n % 200 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} fits, {n_err} errors, "
                      f"{time.time() - t0:.0f}s", flush=True)
    print(f"finished: {n - n_err} rows written, {n_err} errors", flush=True)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
