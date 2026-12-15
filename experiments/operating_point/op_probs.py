# -*- coding: utf-8 -*-
"""Inner out-of-fold and outer test class probabilities for the comparison at
tuned operating points (analysis/operating_point.py).

For one model and its splits, the model is refitted with the settings of its
main run on each of the three inner folds of the outer training fold, the
folds of the hyperparameter search (StratifiedKFold(3, shuffle=True,
random_state=seed)), and predicts the left-out inner fold. Models whose test
probabilities the main run did not store (the conventional baselines, EBM,
RealMLP and TabPack) are refitted on the whole outer training fold as well and
predict the test fold. For DASDE-Net and the foundation models the analysis
uses the stored test probabilities (results/preds/). SVM has no probability
output and is not included.

Settings of the refits: the hyperparameters of the main run, read from
results/main/baselines/<arm>.csv (results/tcm/baselines/<arm>.csv for the TCM
data set), with the seed of the split; EBM and NaiveBayes at their defaults;
DASDE-Net through fit_arm of dasde_net/dasde_net.py; the foundation models
and TabPack through fit_predict of baselines/new_baselines.py.

Usage, from the package root:
    python experiments/operating_point/op_probs.py --arm xgboost --out op_probs
        [--data data/tcm] [--shard i/N] [--jobs N] [--only ds:k,...]
Each fit is one task. Output: <out>/<arm>/<data>_s<i>of<N>.pkl, a sequence of
pickled records with the keys ds, k, part, classes (sorted labels of the outer
training fold) and sec; for part j = 0, 1, 2 (inner fold j) also rows
(positions of the left-out inner fold within the training indices of
folds.npz), oof (their probabilities, one column per class) and prior (class
frequencies of the inner training part); for part 3 (refitted models only) te
and proba (outer test probabilities). Runs are resumable.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import ast  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CLASSICAL = ("xgboost", "lightgbm", "gradient_boosting", "adaboost",
             "random_forest", "extra_trees", "decision_tree",
             "logistic_regression", "knn", "naive_bayes", "catboost")
GPU = ("tabpfn35", "kumo", "tabpack", "tabpfn3", "tabicl", "tabdpt")
ARMS = CLASSICAL + ("ebm", "realmlp", "dasde_net") + GPU
REFIT_TEST = CLASSICAL + ("ebm", "realmlp", "tabpack")
NO_PARAMS = ("naive_bayes", "ebm", "dasde_net") + GPU

ROOT = None          # package root, set in main()
_DASDE = None


def code_paths(root):
    """Make the runners importable: <root>/baselines and <root>/dasde_net,
    and this folder (the GPU server keeps new_baselines.py next to it)."""
    for p in (root / "baselines", root / "dasde_net", HERE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def dasde():
    global _DASDE
    if _DASDE is None:
        path = ROOT / "dasde_net" / "dasde_net.py"
        spec = importlib.util.spec_from_file_location("model_dasde_net", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DASDE = mod
    return _DASDE


def main_params(arm, data):
    """(dataset, seed, fold) -> hyperparameters of the main run."""
    if arm in NO_PARAMS:
        return {}
    sub = "tcm" if Path(data).name == "tcm" else "main"
    f = ROOT / "results" / sub / "baselines" / f"{arm}.csv"
    out = {}
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["dataset"], int(r["seed"]), int(r["fold"]))] = \
                ast.literal_eval(r["params"]) if r["params"] else {}
    return out


def main_cost(arm, data):
    """(dataset, seed, fold) -> recorded time of the main run (task order)."""
    sub = "tcm" if Path(data).name == "tcm" else "main"
    f = ROOT / "results" / sub / "baselines" / f"{arm}.csv"
    if not f.exists():
        return {}
    out = {}
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                out[(r["dataset"], int(r["seed"]), int(r["fold"]))] = \
                    float(r["sec"])
            except ValueError:
                pass
    return out


def fit_proba(arm, X, y, itr, ite, seed, params):
    """Fit on the rows itr, return (probabilities on ite, classes)."""
    if arm == "dasde_net":
        m = dasde().fit_arm(X, y, itr, seed)
        return np.asarray(m.predict_proba(X[ite]), float), np.asarray(
            m.classes_)
    if arm in GPU:
        import new_baselines
        _, P, cls = new_baselines.fit_predict(arm, X[itr], y[itr], X[ite],
                                              seed)
        return np.asarray(P, float), np.asarray(cls)
    if arm == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        m = ExplainableBoostingClassifier(random_state=seed, n_jobs=1)
    elif arm == "realmlp":
        import realmlp_tpe
        m = realmlp_tpe.make_model(params, seed)
    else:
        import classical_tpe
        m = classical_tpe.make_est(arm, params, seed)
    m.fit(X[itr], y[itr])
    return np.asarray(m.predict_proba(X[ite]), float), np.asarray(m.classes_)


def to_classes(P, cls_in, cls_out):
    """Columns of P (classes cls_in) placed in the order of cls_out."""
    Q = np.zeros((P.shape[0], len(cls_out)))
    pos = np.searchsorted(cls_out, cls_in)
    assert np.array_equal(cls_out[pos], cls_in), (cls_in, cls_out)
    Q[:, pos] = P
    return Q


def one_fit(task):
    arm, data, ds, k, params, part = task
    t0 = time.time()
    try:
        from sklearn.model_selection import StratifiedKFold
        root = Path(data) / ds
        raw = np.load(root / "raw.npz", allow_pickle=True)
        fz = np.load(root / "folds.npz", allow_pickle=True)
        X, y = raw["X"], raw["y"]
        if arm == "dasde_net":       # as experiments/run_splits.py
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y).ravel()
        tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
        seed = int(fz["meta"][k][0])
        cls = np.unique(y[tr])
        rec = dict(ds=ds, k=k, part=part, classes=cls)
        if part < 3:
            cv = StratifiedKFold(3, shuffle=True, random_state=seed)
            a, b = list(cv.split(np.zeros(len(tr)), y[tr]))[part]
            P, c = fit_proba(arm, X, y, tr[a], tr[b], seed, params)
            rec.update(rows=b, oof=to_classes(P, c, cls),
                       prior=np.array([(y[tr[a]] == v).mean() for v in cls]))
        else:
            P, c = fit_proba(arm, X, y, tr, te, seed, params)
            rec.update(te=np.asarray(te), proba=to_classes(P, c, cls))
        rec["sec"] = round(time.time() - t0, 1)
        return rec
    except Exception:            # noqa: BLE001
        return dict(ds=ds, k=k, part=part, error=traceback.format_exc())


def lpt_shards(tasks, cost, n):
    """Longest-processing-time assignment of tasks to n shards."""
    order = sorted(range(len(tasks)), key=lambda i: (-cost[i], i))
    load = [0.0] * n
    out = [[] for _ in range(n)]
    for i in order:
        s = min(range(n), key=lambda b: (load[b], b))
        out[s].append(tasks[i])
        load[s] += cost[i]
    return out


def main(argv=None):
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="data/singlelabel")
    ap.add_argument("--out", default="op_probs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    ROOT = Path(a.root).resolve()
    code_paths(ROOT)
    data = (ROOT / a.data) if not Path(a.data).is_absolute() else Path(a.data)
    params = main_params(a.arm, data)
    cost = main_cost(a.arm, data)
    tasks, costs = [], []
    for d in sorted(p for p in data.iterdir() if (p / "folds.npz").exists()):
        meta = np.load(d / "folds.npz", allow_pickle=True)["meta"]
        n = np.load(d / "raw.npz", allow_pickle=True)["y"].shape[0]
        for k, (r, f) in enumerate(meta):
            key = (d.name, int(r), int(f))
            if a.arm not in NO_PARAMS and key not in params:
                raise SystemExit(f"no main-run settings for {a.arm} {key}")
            parts = 4 if a.arm in REFIT_TEST else 3
            for part in range(parts):
                tasks.append((a.arm, str(data), d.name, k,
                              params.get(key, {}), part))
                costs.append(cost.get(key, float(n)) / parts)
    if a.only:
        want = {(s.split(":")[0], int(s.split(":")[1]))
                for s in a.only.split(",")}
        keep = [i for i, t in enumerate(tasks) if (t[2], t[3]) in want]
        tasks, costs = [tasks[i] for i in keep], [costs[i] for i in keep]
    i, n = (int(v) for v in a.shard.split("/"))
    mine = lpt_shards(tasks, costs, n)[i]
    out = Path(a.out) / a.arm / f"{data.name}_s{i}of{n}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, "rb") as fh:
            while True:
                try:
                    r = pickle.load(fh)
                except EOFError:
                    break
                if "error" not in r:
                    done.add((r["ds"], r["k"], r["part"]))
    todo = [t for t in mine if (t[2], t[3], t[5]) not in done]
    print(f"{a.arm} {data.name} shard {i}/{n}: {len(todo)} of {len(mine)} "
          f"fits to run", flush=True)
    if not todo:
        return
    # import the heavy libraries before forking (shared by the workers)
    import sklearn.model_selection  # noqa: F401
    if a.arm == "dasde_net":
        dasde()
    elif a.arm in GPU:
        import new_baselines  # noqa: F401
    nerr = 0
    with open(out, "ab") as fh:
        if a.jobs > 1:
            from multiprocessing import get_context
            pool = get_context("fork").Pool(a.jobs, maxtasksperchild=1)
            it = pool.imap_unordered(one_fit, todo)
        else:
            pool, it = None, map(one_fit, todo)
        for m, r in enumerate(it, 1):
            pickle.dump(r, fh)
            fh.flush()
            if "error" in r:
                nerr += 1
                print(f"ERROR {r['ds']} k={r['k']} part={r['part']}\n"
                      f"{r['error']}", flush=True)
            if m % 20 == 0 or m == len(todo):
                print(f"[{m}/{len(todo)}] errors {nerr}", flush=True)
        if pool is not None:
            # every result has been written; a fresh worker forked after the
            # last task can block close/join, so the pool is ended directly
            pool.terminate()


if __name__ == "__main__":
    main()
