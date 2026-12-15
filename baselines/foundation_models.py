"""Unified evaluation of the tabular foundation models.

The 23 benchmark data sets x seeds 0-9 x 3 folds for each of the three
arms. No tuning: a single fit and predict per split with locally loaded
checkpoints; the extended metric columns and the class probabilities are
saved, so that any later metric can be recomputed offline.
TabDPT (tabdpt 1.2.0): the classifier has no ``classes_`` attribute, so the
class order is that of the sorted training labels (the labels of the
benchmark are 0..C-1). Its ``predict`` returns class indices and by default
averages eight ensemble passes, whereas ``predict_proba`` is a single pass;
the label metrics therefore come from the ensemble prediction and AUROC
and AUPRC from the single-pass probabilities.
Checkpoints (not included, listed in CARDS.md), read from weights/ next to
this file: TabPFN-3 weights/tabpfn_3/tabpfn-v3-classifier-v3_default.ckpt,
TabICLv2 weights/tabicl/tabicl-classifier-v2-20260212.ckpt and TabDPT v1.2
weights/tabdpt/tabdpt1_2.safetensors.

Usage: python foundation_models.py --arm tabpfn3|tabicl|tabdpt
       [--data-root data/tcm]   (the TCM data set instead of the benchmark)
Output (in the working directory): foundation_models_{arm}.csv and
fm_preds/{arm}/{ds}_k{k}.npz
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
# run tag written to the params column of the result file
RUN_TAG = {"tabpfn3": "v3_default", "tabicl": "packaged",
           "tabdpt": "v1.2_proba_fix"}
CKPT = {
    "tabpfn3": f"{W}/tabpfn_3/tabpfn-v3-classifier-v3_default.ckpt",
    "tabicl": f"{W}/tabicl/tabicl-classifier-v2-20260212.ckpt",
    "tabdpt": f"{W}/tabdpt/tabdpt1_2.safetensors",
}
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "params",
          "sec", "accuracy", "bal_acc", "weighted_f1", "gmean",
          "auroc", "auprc", "pc_f1"]
_CACHE = {}


def ext_metrics(y_true, pred, P, cls):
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
    if arm == "tabpfn3":
        from tabpfn import TabPFNClassifier
        m = TabPFNClassifier(model_path=CKPT[arm], device="cuda")
    elif arm == "tabicl":
        from tabicl import TabICLClassifier
        m = TabICLClassifier(model_path=CKPT[arm], device="cuda:0")
    else:
        from tabdpt import TabDPTClassifier
        m = TabDPTClassifier(model_weight_path=CKPT[arm], device="cuda")
    _CACHE[arm] = m
    return m


def run_shard(ds, k, arm, pred_dir):
    t0 = time.time()
    p = DATA / ds
    raw = np.load(p / "raw.npz", allow_pickle=True)
    z = np.load(p / "folds.npz", allow_pickle=True)
    r_, f_ = z["meta"][k]
    seed, fold = int(r_), int(f_)
    X, y = raw["X"], raw["y"]
    tr, te = z[f"train_{k}"], z[f"test_{k}"]
    try:
        import torch
        from sklearn.metrics import f1_score
        m = get_model(arm)
        Xtr, ytr, Xte = X[tr], y[tr], X[te]
        if arm == "tabdpt":
            Xtr = np.asarray(Xtr, dtype=np.float32)
            Xte = np.asarray(Xte, dtype=np.float32)
            ytr = np.asarray(ytr).ravel()
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        if arm == "tabdpt":
            # no classes_ attribute: sorted training labels, see above
            cls_ = np.unique(ytr)
            P_ = m.predict_proba(Xte)
        else:
            try:
                P_, cls_ = m.predict_proba(Xte), m.classes_
            except Exception:
                P_, cls_ = None, np.unique(ytr)
        mf1 = float(f1_score(y[te], pred, average="macro",
                             zero_division=0))
        if P_ is not None:  # save the class probabilities
            np.savez_compressed(
                pred_dir / f"{ds}_k{k}.npz", proba=P_,
                classes=np.asarray(cls_), te=te, pred=pred)
        torch.cuda.empty_cache()
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=mf1, params=RUN_TAG[arm],
                    sec=round(time.time() - t0, 1),
                    **ext_metrics(y[te], pred, P_, cls_))
    except Exception as e:  # noqa: BLE001
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        _CACHE.pop(arm, None)
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=float("nan"), params="",
                    sec=f"FAILED:{type(e).__name__}:{e}"[:150])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["tabpfn3", "tabicl", "tabdpt"])
    ap.add_argument("--data-root", default=None,
                    help="data folder (default data/singlelabel)")
    a = ap.parse_args()
    global DATA
    if a.data_root:
        DATA = Path(a.data_root).resolve()
    out = Path(f"foundation_models_{a.arm}.csv")
    pred_dir = Path(f"fm_preds/{a.arm}")
    pred_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for r in csv.DictReader(open(out, encoding="utf-8")):
            done.add((r["dataset"], int(r["seed"]), int(r["fold"])))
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
    assert len(sets) == 23 or a.data_root, sets
    todo = []
    for ds in sets:
        z = np.load(DATA / ds / "folds.npz", allow_pickle=True)
        for k, (r_, f_) in enumerate(z["meta"]):
            if int(r_) < 10 and (ds, int(r_), int(f_)) not in done:
                todo.append((ds, k))
    print(f"{a.arm}: {len(todo)} splits to run", flush=True)
    header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if header:
            w.writeheader()
        for i, (ds, k) in enumerate(todo):
            w.writerow(run_shard(ds, k, a.arm, pred_dir))
            fh.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                print(f"[{i+1}/{len(todo)}]", flush=True)
    print(f"done, splits processed: {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
