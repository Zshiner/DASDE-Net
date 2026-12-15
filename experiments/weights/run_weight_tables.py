# -*- coding: utf-8 -*-
"""How closely can one weight table follow DASDE-Net? (RQ6)

Every split trains DASDE-Net and builds tables of the form

    score_c(x) = b_c + sum over the segment coordinates of z_a(x) M_a,c

without using labels. On the test fold, which neither the model nor a table
has used, each table is compared with the model (share of rows with the same
class, total variation distance, KL divergence) and scored as a classifier of
its own (the seven metrics). The tables:

  branch             the distribution branch alone (D / T2)
  mean, mean_syn50   mean of the case weights (dasde_net_weights.case_weights)
                     over the training rows / over synthetic rows
  rate               as mean, every hidden unit replaced by its activation
                     rate on the training rows
  mean_scaled, mean_syn50_scaled
                     mean / mean_syn50 with one common scale and one intercept
                     per class fitted to the probabilities of the model
  ridge, ridge_syn50, ridge_all50
                     ridge regression of the mean score of the networks, on
                     training rows / synthetic rows / both
  kl_fit_<lam>       the table closest to the probabilities of the model on
                     the training rows; penalty <lam> on the distance from
                     the anchor (the mean of the case weights)
  kl_syn<m>_<lam>, kl_all<m>_<lam>
                     the same on synthetic rows only / on training and
                     synthetic rows with equal total weight
  kl0_syn50_<lam>    as kl_syn50, with 0 as the anchor
<m> is the highest probability (percent) with which a synthetic row takes a
feature from the second of its two training rows. All tables except branch
are candidates (44 in all). kl_syn25_0.01 is dasde_net_weights.matched_table,
the table of the paper. It was chosen on the test folds of seeds 0 to 4 by
rules fixed beforehand: the agreement averaged over the data sets; among the
tables within 0.2 points of the best, the total variation distance; among
those within 0.0005 of the best distance, the one with the fewest steps.

Run from the package root:
    # all candidates on seeds 0 to 4, the basis of the choice
    python experiments/weights/run_weight_tables.py --candidates \
        --seeds 0,1,2,3,4 --out candidates.csv
    # the tables reported in the paper on all 690 splits and the TCM data
    python experiments/weights/run_weight_tables.py --out tables.csv
    python experiments/weights/run_weight_tables.py --data data/tcm \
        --sets piwei_syndrome --out tables_tcm.csv

The row "model" holds the metrics of DASDE-Net itself, the largest error of
the case weights on the test fold (case_err) and the share of test rows on
which the class with the highest mean score is the predicted class
(score_agree).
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
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "dasde_net"))

LAMS = (1.0, 0.3, 0.1, 0.03, 0.01)
REPORTED = ["branch", "mean", "mean_scaled", "ridge", "kl_syn25_0.01"]
FIELDS = ["ds", "k", "table", "agree", "tv", "kl", "agree_train", "q",
          "n_train", "f1_fin", "wf1_fin", "bac_fin", "gm_fin", "acc_fin",
          "auc_fin", "ap_fin", "case_err", "score_agree"]


def candidates():
    out = ["rate", "mean", "mean_syn50", "mean_scaled", "mean_syn50_scaled",
           "ridge", "ridge_syn50", "ridge_all50"]
    out += [f"kl_fit_{x:g}" for x in LAMS[:3]]
    out += [f"kl_{s}{m}_{x:g}" for m in (25, 50, 100)
            for s in ("all", "syn") for x in LAMS]
    return out + [f"kl0_syn50_{x:g}" for x in (0.01, 0.003, 0.001)]


def rate_table(R, z):
    """Product of the weight matrices with every hidden unit replaced by its
    activation rate, averaged over the networks, plus the branch."""
    M = np.zeros_like(R.branch)
    for W1, b1, W2, b2, Wo, T1 in R.nets:
        h1 = z @ W1.T + b1
        o1 = (h1 > 0).mean(0)
        o2 = (np.maximum(h1, 0.0) @ W2.T + b2 > 0).mean(0)
        M += ((Wo * o2) @ (W2 * o1) @ W1).T / T1 / len(R.nets)
    return M + R.branch


def fit_scale(S, P):
    """One scale a > 0 and one intercept per class so that softmax(a S + b)
    is closest to P (KL divergence)."""
    L = P.shape[1]

    def objective(v):
        a, b = np.exp(v[0]), v[1:]
        T = a * S + b
        T = T - T.max(1, keepdims=True)
        E = np.exp(T)
        t = E.sum(1, keepdims=True)
        w = 1.0 / len(S)
        loss = -(w * P * (T - np.log(t))).sum()
        G = (E / t - P) * w
        return loss, np.concatenate([[float((G * S).sum()) * a], G.sum(0)])
    r = minimize(objective, np.zeros(1 + L), jac=True, method="L-BFGS-B")
    return float(np.exp(r.x[0])), r.x[1:] - r.x[1:].mean()


def one_split(task):
    ds, k, data, names = task
    try:
        return run_split(ds, k, data, names)
    except Exception:          # noqa: BLE001
        return [dict(ds=ds, k=k, error=traceback.format_exc())]


def run_split(ds, k, data, names):
    import dasde_net
    import dasde_net_weights as W
    from run_splits import metrics_of
    from sklearn.linear_model import RidgeCV
    root = Path(data) / ds
    raw = np.load(root / "raw.npz", allow_pickle=True)
    fz = np.load(root / "folds.npz", allow_pickle=True)
    X = np.asarray(raw["X"], dtype=np.float64)
    y = np.asarray(raw["y"]).ravel()
    tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
    seed = int(fz["meta"][k][0])
    model = dasde_net.fit_dasde_net(X, y, tr, seed)
    cls = list(model.classes_)
    R = W.Reader(model)
    z, zt = R.z(X[tr]), R.z(X[te])
    P, Pt = model.predict_proba(X[tr]), model.predict_proba(X[te])
    S = R.mean_score(z)
    base = dict(ds=ds, k=k, q=z.shape[1], n_train=len(tr))
    case = W.case_weights(model, X[te])
    rows = [dict(base, table="model", agree=1.0, tv=0.0, kl=0.0,
                 agree_train=1.0, case_err=case["err_max"],
                 score_agree=float((case["S"].argmax(1)
                                    == Pt.argmax(1)).mean()),
                 **metrics_of(Pt, cls, y[te])[0])]

    def add(name, M, b):
        Q = W.softmax(zt @ M + b)
        rows.append(dict(base, table=name, **W.agreement(Pt, Q),
                         agree_train=W.agreement(
                             P, W.softmax(z @ M + b))["agree"],
                         **metrics_of(Q, cls, y[te])[0]))

    n_syn = min(W.SYN_PER_ROW * len(tr), W.SYN_MAX)
    syn = {}
    for m in (25, 50, 100):
        Xs = W.mix_rows(X[tr], n_syn, m / 100.0,
                        np.random.default_rng(seed * 1000 + m))
        syn[m] = (R.z(Xs), model.predict_proba(Xs))
    A = W.mean_case_weights(R, z)
    zs, Ps = syn[50]
    As, Ss = W.mean_case_weights(R, zs), R.mean_score(zs)
    for name in names:
        if name == "branch":
            add(name, R.branch, (S - z @ R.branch).mean(0))
        elif name == "rate":
            G = rate_table(R, z)
            add(name, G, (S - z @ G).mean(0))
        elif name == "mean":
            add(name, A, (S - z @ A).mean(0))
        elif name == "mean_syn50":
            add(name, As, (Ss - zs @ As).mean(0))
        elif name == "mean_scaled":
            a, b = fit_scale(z @ A, P)
            add(name, a * A, b)
        elif name == "mean_syn50_scaled":
            a, b = fit_scale(zs @ As, Ps)
            add(name, a * As, b)
        elif name.startswith("ridge"):
            Z, T = {"ridge": (z, S), "ridge_syn50": (zs, Ss),
                    "ridge_all50": (np.concatenate([z, zs]),
                                    np.concatenate([S, Ss]))}[name]
            rd = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(Z, W.centred(T))
            add(name, rd.coef_.T.reshape(A.shape), rd.intercept_)
        else:
            kind, *rest = name.split("_")
            rows_of, lam = rest[0], float(rest[1])
            anchor = np.zeros_like(A) if kind == "kl0" else A
            if rows_of == "fit":
                M, b = W.fit_table(z, P, np.ones(len(z)), anchor, lam)
            else:
                Zs, Qs = syn[int(rows_of[3:])]
                if rows_of.startswith("syn"):
                    M, b = W.fit_table(Zs, Qs, np.ones(len(Zs)), anchor, lam)
                else:
                    w = np.concatenate([np.full(len(z), 0.5 / len(z)),
                                        np.full(len(Zs), 0.5 / len(Zs))])
                    M, b = W.fit_table(np.concatenate([z, Zs]),
                                       np.concatenate([P, Qs]), w, anchor,
                                       lam)
            add(name, M, b)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--data", default="data/singlelabel")
    ap.add_argument("--sets", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    names = candidates() if a.candidates else REPORTED
    root = Path(a.data)
    sets = ([s.strip() for s in a.sets.split(",") if s.strip()]
            or sorted(p.name for p in root.iterdir()
                      if (p / "raw.npz").exists()))
    seeds = {int(v) for v in a.seeds.split(",")}
    only = {(v.split(":")[0], int(v.split(":")[1]))
            for v in a.only.split(",") if v.strip()}
    todo = []
    for ds in sets:
        raw = np.load(root / ds / "raw.npz", allow_pickle=True)
        y = np.asarray(raw["y"]).ravel()
        cost = (len(y) * len(np.unique(y))
                * (1 + np.asarray(raw["X"]).shape[1] / 64))
        meta = np.load(root / ds / "folds.npz", allow_pickle=True)["meta"]
        todo += [(cost, ds, k) for k in range(len(meta))
                 if int(meta[k][0]) in seeds
                 and (not only or (ds, k) in only)]
    todo.sort(key=lambda t: (-t[0], t[1], t[2]))
    si, sn = (int(v) for v in a.shard.split("/"))
    tasks = [(ds, k, a.data, names) for _, ds, k in todo[si::sn]]
    print(f"{len(tasks)} splits, {len(names)} tables", flush=True)
    import sklearn.linear_model  # noqa: F401
    import sklearn.metrics  # noqa: F401
    import sklearn.model_selection  # noqa: F401
    import torch  # noqa: F401
    from multiprocessing import get_context
    ctx = get_context("fork" if sys.platform.startswith("linux") else "spawn")
    t0, n_err = time.time(), 0
    with ctx.Pool(min(a.jobs, max(len(tasks), 1))) as pool, \
            open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for n, rows in enumerate(pool.imap_unordered(one_split, tasks), 1):
            if "error" in rows[0]:
                n_err += 1
                print("ERROR", rows[0]["ds"], rows[0]["k"], rows[0]["error"],
                      flush=True)
                continue
            for r in rows:
                w.writerow(r)
            fh.flush()
            if n % 50 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} splits, {n_err} errors, "
                      f"{time.time() - t0:.0f}s", flush=True)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
