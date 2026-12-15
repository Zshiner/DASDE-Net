# -*- coding: utf-8 -*-
"""Operating point of each model chosen on inner folds, applied to the test
fold.

For a model and a split, the class probabilities P are corrected for the
class frequencies pi of the training data with strength tau,
    q_c(x) = (p_c(x) / pi_c^tau) / sum_c' (p_c'(x) / pi_c'^tau),
and the predicted class is the argmax of q. tau = 0 leaves the model
unchanged and tau = 1 is the prior correction of
experiments/prior_correction/prior_correct.py. tau is chosen from the grid
-0.5, -0.375, ..., 1.5 by the mean macro-F1 over the three inner folds of the
outer training fold (inner out-of-fold probabilities of op_probs.py, each
inner fold corrected with the class frequencies of its inner training part);
among equal means the value closest to 0 is taken, and the smaller one if two
are equally close. The chosen tau is applied to the test fold with the class
frequencies of the outer training fold. A class absent from an inner
training part cannot be predicted in that inner fold.

Test probabilities: refitted by op_probs.py for the conventional baselines,
EBM, RealMLP and TabPack; for DASDE-Net results/preds/dasde_net.npz; for the
foundation models results/preds/fm_rerun/<arm>.npz, the run of RQ5 that
stored them (results/tcm/preds/ for the TCM data set).

Usage, from the package root:
    python experiments/operating_point/op_select.py --arm xgboost \
        --probs <op_probs output folder> [--data data/tcm]
Output: results/operating_point/<arm>.csv (results/tcm/operating_point/ for
the TCM data set), one row per split: the chosen tau, the mean inner macro-F1
over the grid (inner_curve) and at tau = 0, and the test metrics at the chosen
tau and, with the suffix _t0, at tau = 0.
"""
from __future__ import annotations

import argparse
import csv
import glob
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baselines"))

TAUS = np.round(np.arange(-0.5, 1.5 + 1e-9, 0.125), 3)
FOUND = ("tabpfn3", "tabpfn35", "tabicl", "tabdpt", "kumo")
METS = ("macro_f1", "accuracy", "bal_acc", "weighted_f1", "gmean", "auroc",
        "auprc", "pc_f1")


def correct(P, prior, tau):
    """Probabilities corrected with strength tau; classes with prior 0 get 0."""
    w = np.zeros_like(prior, dtype=float)
    ok = prior > 0
    w[ok] = prior[ok] ** (-tau)
    Q = P * w
    s = Q.sum(1, keepdims=True)
    return Q / np.where(s > 0, s, 1.0)


def macro_f1(y, pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", zero_division=0))


def test_metrics(y, P, cls):
    from classical_tpe import ext_metrics
    pred = cls[P.argmax(1)]
    o = dict(macro_f1=macro_f1(y, pred))
    o.update(ext_metrics(y, pred, P, cls))
    return o


def load_records(probs, arm, data):
    recs = defaultdict(dict)
    for f in sorted(glob.glob(str(Path(probs) / arm / f"{data.name}_s*.pkl"))):
        with open(f, "rb") as fh:
            while True:
                try:
                    r = pickle.load(fh)
                except EOFError:
                    break
                if "error" not in r:
                    recs[(r["ds"], r["k"])][r["part"]] = r
    return recs


def stored_test(arm, data):
    base = ROOT / "results" / ("tcm" if data.name == "tcm" else "")
    f = (base / "preds" / "dasde_net.npz" if arm == "dasde_net"
         else base / "preds" / "fm_rerun" / f"{arm}.npz")
    z = np.load(f, allow_pickle=False)
    out = {}
    for key in z.files:
        ds, k, field = key.split("__")
        out.setdefault((ds, int(k[1:])), {})[field] = z[key]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--probs", required=True)
    ap.add_argument("--data", default="data/singlelabel")
    a = ap.parse_args(argv)
    data = ROOT / a.data
    recs = load_records(a.probs, a.arm, data)
    stored = None if a.arm not in FOUND + ("dasde_net",) else \
        stored_test(a.arm, data)
    rows = []
    for d in sorted(p for p in data.iterdir() if (p / "folds.npz").exists()):
        y = np.asarray(np.load(d / "raw.npz", allow_pickle=True)["y"]).ravel()
        fz = np.load(d / "folds.npz", allow_pickle=True)
        for k, (seed, fold) in enumerate(fz["meta"]):
            parts = recs.get((d.name, k), {})
            assert all(j in parts for j in range(3)), (a.arm, d.name, k)
            tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
            cls = parts[0]["classes"]
            assert np.array_equal(cls, np.unique(y[tr]))
            curve = np.zeros(len(TAUS))
            for j in range(3):
                r = parts[j]
                assert np.array_equal(r["classes"], cls)
                yi = y[tr[r["rows"]]]
                for i, t in enumerate(TAUS):
                    Q = correct(r["oof"], r["prior"], t)
                    curve[i] += macro_f1(yi, cls[Q.argmax(1)]) / 3
            best = curve.max()
            cand = [i for i in range(len(TAUS)) if curve[i] == best]
            i_best = min(cand, key=lambda i: (abs(TAUS[i]), TAUS[i]))
            tau = float(TAUS[i_best])
            if stored is not None:
                z = stored[(d.name, k)]
                assert np.array_equal(z["te"], te), (d.name, k)
                assert np.array_equal(z["classes"], cls), (d.name, k)
                P = np.asarray(z["proba"], dtype=float)
            else:
                r = parts[3]
                assert np.array_equal(r["te"], te)
                P = np.asarray(r["proba"], dtype=float)
            prior = np.array([(y[tr] == c).mean() for c in cls])
            yt = y[te]
            m1 = test_metrics(yt, correct(P, prior, tau), cls)
            m0 = test_metrics(yt, correct(P, prior, 0.0), cls)
            row = dict(dataset=d.name, k=k, seed=int(seed), fold=int(fold),
                       tau=tau, inner_best=float(best),
                       inner_t0=float(curve[list(TAUS).index(0.0)]),
                       inner_curve=";".join(f"{v:.6f}" for v in curve))
            for m in METS:
                row[m] = m1[m]
            for m in METS:
                row[m + "_t0"] = m0[m]
            rows.append(row)
    sub = "tcm/operating_point" if data.name == "tcm" else "operating_point"
    out = ROOT / "results" / sub / f"{a.arm}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    taus = np.array([r["tau"] for r in rows])
    print(f"{a.arm} {data.name}: {len(rows)} splits, median tau "
          f"{np.median(taus):.3f}, macro-F1 {np.mean([r['macro_f1'] for r in rows]):.4f} "
          f"(tau=0 {np.mean([r['macro_f1_t0'] for r in rows]):.4f})")


if __name__ == "__main__":
    main()
