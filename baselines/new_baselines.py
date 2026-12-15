"""Baselines on a GPU in their own environments: TabPFN-3.5, Kumo-Tabular, TabPack,
and re-runs of TabPFN-3, TabICLv2 and TabDPT v1.2 that store the class
probabilities (used for the post-hoc class-prior correction).

Same splits, data sets and metric columns as baselines/foundation_models.py.
No tuning: one fit and predict per split at the default settings of each
package. TabPack needs a validation set; it is a stratified 20% of the
training fold (random_state = seed of the split), and the model is fitted on
the remaining 80% with that set as its ``extra_set``.

Usage: python new_baselines.py --arm tabpfn35|kumo|tabpack|tabpfn3|tabicl|tabdpt
       [--data-root data/tcm] [--shard i --nshard n]
Output (in the working directory): new_baselines_{arm}[_s{i}].csv and
nb_preds/{arm}/{ds}_k{k}.npz (proba, classes, te, pred). The class
probabilities are bundled per model in results/preds/fm_rerun/<arm>.npz.
Checkpoints (not included, listed in CARDS.md) are read from weights/ next to
this file. Kumo-Tabular loads its weights from the Hugging Face repository
nvidia/Kumo-Tabular (size large) through the package.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parents[1] / "data" / "singlelabel"
W = str(Path(__file__).resolve().parent / "weights")
RUN_TAG = {"tabpfn35": "v3.5_default", "kumo": "large_default",
           "tabpack": "default_val20", "tabpfn3": "v3_default",
           "tabicl": "packaged", "tabdpt": "v1.2_proba_fix"}
CKPT = {
    "tabpfn3": f"{W}/tabpfn_3/tabpfn-v3-classifier-v3_default.ckpt",
    "tabicl": f"{W}/tabicl/tabicl-classifier-v2-20260212.ckpt",
    "tabdpt": f"{W}/tabdpt/tabdpt1_2.safetensors",
    "tabpfn35": f"{W}/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors",
}
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "params",
          "sec", "accuracy", "bal_acc", "weighted_f1", "gmean",
          "auroc", "auprc", "pc_f1"]
_CACHE = {}


def ext_metrics(y_true, pred, P, cls):
    """Identical to baselines/foundation_models.py."""
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score,
                                 roc_auc_score)
    o = {}

    def _try(k, fn):
        try:
            o[k] = float(fn())
        except Exception:
            o[k] = float("nan")

    _try("accuracy", lambda: accuracy_score(y_true, pred))
    _try("bal_acc", lambda: balanced_accuracy_score(y_true, pred))
    _try("weighted_f1", lambda: f1_score(y_true, pred, average="weighted",
                                         zero_division=0))

    def _gm():
        rs = []
        for c in cls:
            mk = (y_true == c)
            if mk.sum():
                rs.append(float((pred[mk] == c).mean()))
        if not rs:
            raise ValueError
        return float(np.exp(np.mean(np.log(np.maximum(rs, 1e-12)))))

    _try("gmean", _gm)

    def _prep():
        Pn = np.asarray(P, dtype=float)
        Pn = Pn / np.maximum(Pn.sum(1, keepdims=True), 1e-12)
        Yb = np.stack([(y_true == c).astype(int) for c in cls], 1)
        return Yb, Pn, Yb.sum(0) > 0

    def _auroc():
        Yb, Pn, keep = _prep()
        if keep.sum() < 2:
            raise ValueError
        if len(cls) == 2:
            return roc_auc_score(Yb[:, 1], Pn[:, 1])
        return roc_auc_score(Yb[:, keep], Pn[:, keep], average="macro")

    def _auprc():
        Yb, Pn, keep = _prep()
        if keep.sum() < 2:
            raise ValueError
        if len(cls) == 2:
            return average_precision_score(Yb[:, 1], Pn[:, 1])
        return average_precision_score(Yb[:, keep], Pn[:, keep],
                                       average="macro")

    if P is None:
        o["auroc"], o["auprc"] = float("nan"), float("nan")
    else:
        _try("auroc", _auroc)
        _try("auprc", _auprc)
    try:
        pc = f1_score(y_true, pred, average=None, labels=list(cls),
                      zero_division=0)
        o["pc_f1"] = ";".join(f"{v:.4f}" for v in pc)
    except Exception:
        o["pc_f1"] = ""
    return o


def get_model(arm):
    if arm in _CACHE:
        return _CACHE[arm]
    if arm in ("tabpfn3", "tabpfn35"):
        from tabpfn import TabPFNClassifier
        m = TabPFNClassifier(model_path=CKPT[arm], device="cuda")
    elif arm == "tabicl":
        from tabicl import TabICLClassifier
        m = TabICLClassifier(model_path=CKPT[arm], device="cuda:0")
    elif arm == "tabdpt":
        from tabdpt import TabDPTClassifier
        m = TabDPTClassifier(model_weight_path=CKPT[arm], device="cuda")
    elif arm == "kumo":
        import sdm
        m = sdm.models.KumoTabular(task="classification", size="large",
                                   device="cuda")
    else:
        m = None  # TabPack is created per split
    _CACHE[arm] = m
    return m


def fit_predict(arm, Xtr, ytr, Xte, seed):
    """Returns (pred, proba, classes)."""
    if arm == "kumo":
        return kumo_fit_predict(Xtr, ytr, Xte, seed)
    if arm == "tabpack":
        return tabpack_fit_predict(Xtr, ytr, Xte, seed)
    m = get_model(arm)
    if arm == "tabdpt":
        Xtr = np.asarray(Xtr, dtype=np.float32)
        Xte = np.asarray(Xte, dtype=np.float32)
        ytr = np.asarray(ytr).ravel()
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    if arm == "tabdpt":
        return pred, m.predict_proba(Xte), np.unique(ytr)
    return pred, m.predict_proba(Xte), np.asarray(m.classes_)


def kumo_fit_predict(Xtr, ytr, Xte, seed):
    """Kumo-Tabular (large) as in the model card: column types inferred on
    the training fold, eight estimators, class probabilities from the
    default recipe (estimator average, then softmax)."""
    import pandas as pd
    import sdm
    import torch
    dev = torch.device("cuda")
    cols = [f"f{j}" for j in range(Xtr.shape[1])]
    dtr = pd.DataFrame(np.asarray(Xtr, dtype=float), columns=cols)
    dtr["target"] = np.asarray(ytr).astype(int)
    dte = pd.DataFrame(np.asarray(Xte, dtype=float), columns=cols)
    st = sdm.infer_stypes(dtr, overrides={"target": "categorical"})
    ttr = sdm.TableTensor.from_pandas(df=dtr, stypes=st, device=dev)
    tte = sdm.TableTensor.from_pandas(
        df=dte, stypes={k: v for k, v in st.items() if k != "target"},
        device=dev)
    m = get_model("kumo")
    g = torch.Generator(device="cuda").manual_seed(int(seed))
    m.fit(x=ttr.drop_columns("target"), y=ttr[:, "target"],
          num_estimators=8, generator=g)
    out = m.predict(tte).to_pandas()
    m.clear()
    cls_ = np.array([int(c) for c in out.columns])
    order = np.argsort(cls_)
    P = out.to_numpy(dtype=float)[:, order]
    cls_ = cls_[order]
    return cls_[P.argmax(1)], P, cls_


def tabpack_fit_predict(Xtr, ytr, Xte, seed):
    """TabPack at its package defaults. The validation set required by the
    package is a stratified 20% of the training fold; classes with fewer
    than two training observations stay in the fitting part."""
    from sklearn.model_selection import train_test_split
    from tabpackage.sklearn import TabPackClassifier
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    ytr = np.asarray(ytr).astype(int)
    cnt = Counter(ytr.tolist())
    rare = np.isin(ytr, [c for c, n in cnt.items() if n < 2])
    idx = np.flatnonzero(~rare)
    i_fit, i_val = train_test_split(idx, test_size=0.2, random_state=seed,
                                    stratify=ytr[idx])
    i_fit = np.concatenate([i_fit, np.flatnonzero(rare)])
    m = TabPackClassifier(random_state=seed, device="cuda",
                          print_progress=False, show_progress_bar=False)
    m.fit(Xtr[i_fit], ytr[i_fit], extra_set=(Xtr[i_val], ytr[i_val]))
    P = np.asarray(m.predict_proba(Xte), dtype=float)
    cls_ = np.asarray(m.classes_)
    return cls_[P.argmax(1)], P, cls_


def run_split(ds, k, arm, pred_dir):
    import torch
    from sklearn.metrics import f1_score
    t0 = time.time()
    p = DATA / ds
    raw = np.load(p / "raw.npz", allow_pickle=True)
    z = np.load(p / "folds.npz", allow_pickle=True)
    r_, f_ = z["meta"][k]
    seed, fold = int(r_), int(f_)
    X, y = raw["X"], raw["y"]
    tr, te = z[f"train_{k}"], z[f"test_{k}"]
    try:
        pred, P_, cls_ = fit_predict(arm, X[tr], y[tr], X[te], seed)
        pred = np.asarray(pred)
        mf1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        np.savez_compressed(pred_dir / f"{ds}_k{k}.npz", proba=P_,
                            classes=np.asarray(cls_), te=te, pred=pred)
        torch.cuda.empty_cache()
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=mf1, params=RUN_TAG[arm],
                    sec=round(time.time() - t0, 1),
                    **ext_metrics(y[te], pred, P_, cls_))
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        _CACHE.pop(arm, None)
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=float("nan"), params="",
                    sec=f"FAILED:{type(e).__name__}:{e}"[:150])


def benchmark_sets():
    sets = []
    for d in sorted(DATA.iterdir()):
        if not (d / "folds.npz").exists():
            continue
        y = np.load(d / "raw.npz", allow_pickle=True)["y"]
        if len(y) >= 2500:
            continue
        c = Counter(y.tolist())
        if max(c.values()) / max(min(c.values()), 1) >= 2.0:
            sets.append(d.name)
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(RUN_TAG))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--only", default=None, help="ds:k,ds:k for a test")
    a = ap.parse_args()
    global DATA
    if a.data_root:
        DATA = Path(a.data_root).resolve()
    tag = "" if a.nshard == 1 else f"_s{a.shard}"
    out = Path(f"new_baselines_{a.arm}{tag}.csv")
    pred_dir = Path(f"nb_preds/{a.arm}")
    pred_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for r in csv.DictReader(open(out, encoding="utf-8")):
            if not str(r["sec"]).startswith("FAILED"):
                done.add((r["dataset"], int(r["seed"]), int(r["fold"])))
    sets = benchmark_sets()
    assert len(sets) == 23 or a.data_root, sets
    todo = []
    for ds in sets:
        z = np.load(DATA / ds / "folds.npz", allow_pickle=True)
        for k, (r_, f_) in enumerate(z["meta"]):
            if int(r_) < 10 and (ds, int(r_), int(f_)) not in done:
                todo.append((ds, k))
    if a.only:
        want = {(s.split(":")[0], int(s.split(":")[1]))
                for s in a.only.split(",")}
        todo = [t for t in todo if t in want]
    todo = todo[a.shard::a.nshard]
    print(f"{a.arm} shard {a.shard}/{a.nshard}: {len(todo)} splits",
          flush=True)
    header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if header:
            w.writeheader()
        for i, (ds, k) in enumerate(todo):
            w.writerow(run_split(ds, k, a.arm, pred_dir))
            fh.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                print(f"[{i+1}/{len(todo)}] {time.strftime('%H:%M:%S')}",
                      flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
