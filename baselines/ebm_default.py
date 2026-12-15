"""EBM at the defaults of the interpret library, no search.

``ExplainableBoostingClassifier(random_state=seed, n_jobs=1)``: every
hyperparameter at its library default and the random state set to the split
seed, as for the other baselines. ``n_jobs`` only schedules the bags over
processes and does not change the model; with ``n_jobs=1`` each split is one
single-threaded process, so ``sec`` is comparable with the other classical
baselines. The splits, the fit on the whole training fold and the metric
columns follow ``baselines/classical_tpe.py`` (``classical_tpe.load``, ``classical_tpe.ext_metrics``);
the column order is that of ``results/main/baselines/ebm.csv``.

Usage (from the package root)::

    python baselines/ebm_default.py --data-root data/singlelabel \
        --out ebm.csv [--workers N] [--datasets a,b]

The run is resumable: splits already present in ``--out`` are skipped. With
``WB_PRED_DIR`` set, the test predictions of every split are saved there.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "accuracy",
          "bal_acc", "weighted_f1", "gmean", "auroc", "auprc", "pc_f1",
          "params", "sec"]


def run_split(task):
    root, ds, k = task
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    import classical_tpe
    from interpret.glassbox import ExplainableBoostingClassifier
    from sklearn.metrics import f1_score
    t0 = time.time()
    X, y, tr, te, seed, fold = classical_tpe.load(root, ds, k)
    m = ExplainableBoostingClassifier(random_state=seed, n_jobs=1)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])
    P = m.predict_proba(X[te])
    mf1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
    pred_dir = os.environ.get("WB_PRED_DIR")
    if pred_dir:
        d = os.path.join(pred_dir, "ebm")
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f"{ds}_k{k}.npz"),
                            pred=np.asarray(pred), te=np.asarray(te),
                            classes=np.asarray(m.classes_),
                            proba=np.asarray(P))
    return dict(group="ebm", dataset=ds, seed=seed, fold=fold, macro_f1=mf1,
                params="default", sec=round(time.time() - t0, 1),
                **classical_tpe.ext_metrics(y[te], pred, P, m.classes_))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/singlelabel")
    ap.add_argument("--out", default="ebm.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--datasets", default=None,
                    help="comma-separated subset of the data sets")
    a = ap.parse_args()
    root = Path(a.data_root)
    sets = sorted(p.name for p in root.iterdir() if (p / "folds.npz").exists())
    if a.datasets:
        keep = set(a.datasets.split(","))
        sets = [s for s in sets if s in keep]
    out = Path(a.out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as fh:
            done = {(r["dataset"], int(r["seed"]), int(r["fold"]))
                    for r in csv.DictReader(fh)}
    tasks = []
    for ds in sets:
        raw = np.load(root / ds / "raw.npz", allow_pickle=True)
        cost = raw["X"].shape[0] * raw["X"].shape[1] * len(np.unique(raw["y"]))
        meta = np.load(root / ds / "folds.npz", allow_pickle=True)["meta"]
        for k, (s, f) in enumerate(meta):
            if (ds, int(s), int(f)) not in done:
                tasks.append((cost, ds, k))
    tasks.sort(key=lambda t: -t[0])          # expensive splits first
    print(f"{len(tasks)} splits to run, {len(done)} already done", flush=True)
    header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh, \
            ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if header:
            w.writeheader()
        futs = [ex.submit(run_split, (str(root), ds, k)) for _, ds, k in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            fh.flush()
            print(f"[{i}/{len(futs)}] {row['dataset']} seed {row['seed']} "
                  f"fold {row['fold']} macro_f1 {row['macro_f1']:.4f} "
                  f"{row['sec']} s", flush=True)


if __name__ == "__main__":
    main()
