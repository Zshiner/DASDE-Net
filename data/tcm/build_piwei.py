# -*- coding: utf-8 -*-
"""Rebuild raw.npz and folds.npz of the TCM data set from its data.json.

    python data/tcm/build_piwei.py --out <dir> [--check data/tcm/piwei_syndrome]

data.json holds feature_names, label_names, train_samples and
test_samples, each sample as {"features": [...], "labels": [one-hot]}.
raw.npz: X float64 (N, F) with the rows of train_samples followed by those of
test_samples, y int64 in 0..C-1 in the order of label_names. The 775/194
division of data.json is not used by the experiments.
folds.npz: meta (30, 2) int16 rows (seed, fold), train_<k> and test_<k> int32
from StratifiedKFold(3, shuffle=True, random_state=seed) for seeds 0 to 9,
k = 3 * seed + fold, the rule of the benchmark folds in data/singlelabel/.
With --check, the rebuilt arrays are compared with the shipped files and the
script exits with status 1 on any difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

SHA256 = "0ce30b2951266a33ccd4586a6d605b8c5bed35465ca8b9db577d1e7e64393ca8"
HERE = Path(__file__).resolve().parent / "piwei_syndrome"


def build(src: Path):
    raw = src.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "data.json changed"
    d = json.loads(raw.decode("utf-8"))
    rows = d["train_samples"] + d["test_samples"]
    X = np.asarray([r["features"] for r in rows], dtype=np.float64)
    Y = np.asarray([r["labels"] for r in rows])
    assert Y.shape[1] == len(d["label_names"]) and (Y.sum(1) == 1).all()
    y = Y.argmax(1).astype(np.int64)
    folds, meta, k = {}, [], 0
    for seed in range(10):
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            folds[f"train_{k}"] = tr.astype(np.int32)
            folds[f"test_{k}"] = te.astype(np.int32)
            meta.append((seed, fold))
            k += 1
    folds["meta"] = np.asarray(meta, dtype=np.int16)
    return X, y, folds, d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE / "data.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=None)
    a = ap.parse_args(argv)
    X, y, folds, d = build(Path(a.src))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw.npz", X=X, y=y)
    np.savez_compressed(out / "folds.npz", **folds)
    for name, key in (("feature_names.json", "feature_names"),
                      ("label_names.json", "label_names")):
        (out / name).write_text(json.dumps(d[key], ensure_ascii=False),
                                encoding="utf-8")
    print(f"N={len(y)} F={X.shape[1]} classes={np.bincount(y).tolist()} "
          f"splits={len(folds['meta'])} -> {out}")
    if a.check:
        ref = Path(a.check)
        r = np.load(ref / "raw.npz")
        f = np.load(ref / "folds.npz")
        same = (np.array_equal(r["X"], X) and r["X"].dtype == X.dtype
                and np.array_equal(r["y"], y) and r["y"].dtype == y.dtype
                and sorted(f.files) == sorted(folds)
                and all(np.array_equal(f[n], folds[n])
                        and f[n].dtype == folds[n].dtype for n in folds)
                and json.loads((ref / "feature_names.json").read_text(
                    encoding="utf-8")) == d["feature_names"]
                and json.loads((ref / "label_names.json").read_text(
                    encoding="utf-8")) == d["label_names"])
        print("check against", ref, ":", "identical" if same else "DIFFERENT")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
