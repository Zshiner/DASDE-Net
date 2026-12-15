# -*- coding: utf-8 -*-
"""Weights of DASDE-Net on the TCM data set (RQ7).

    python analysis/tcm_weights_case.py [--out DIR]

The protocol of weights_case.py applied to data/tcm/piwei_syndrome: the model
is trained on outer split k = 0 (seed 0), matched_table gives the weight
table, and the explained cases are all 969 cases. The reference case has every
symptom, tongue and pulse indicator absent, the training-fold median of age
and the training-fold modes of sex and disease duration; the value -1 (not
recorded) is left out of these statistics and gets a row of its own.

Feature types: column 0 (年龄, age) continuous, its rows from the first N_CUTS
cut points accepted by component A; columns 1 (性别, sex: 0 female, 1 male)
and 2 (病程, disease duration: four ordered levels) categorical, listed by
value; columns 3 to 270 presence indicators. Weights are class-centred scores.
For a presence indicator the weight is exactly the score when the finding is
present minus the score when it is absent.

Outputs in outputs/tcm_weights/ (labels and class names as in data.json, in
Chinese; names_en.json gives the English names used in the paper)
  piwei_weight_table.csv   row, feature, n cases, one weight per class
  piwei_segment_table.csv  one row per segment of component A
  piwei_top_weights.csv    the ten largest absolute weights per class
  summary.json             agreement, errors, test-fold metrics, versions
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                     # before numpy and torch

import argparse                              # noqa: E402
import csv                                   # noqa: E402
import json                                  # noqa: E402
import sys                                   # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402
import pandas as pd                          # noqa: E402

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "analysis"))

import weights_case as H                     # noqa: E402
import dasde_net_weights as W                 # noqa: E402

DS = "piwei_syndrome"
DATA = PKG / "data" / "tcm" / DS
RELEASE = PKG / "results" / "tcm" / "dasde_net.csv"
OUT_DEFAULT = PKG / "outputs" / "tcm_weights"
TOP_K = 10
MISS = -1.0
LEVELS = {
    1: {0.0: "女", 1.0: "男"},
    2: {1.0: "不足1个月", 2.0: "1-6个月", 3.0: "6个月-5年", 4.0: "5年及以上"},
}


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args([] if argv is None else list(argv))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    started = H.now_bj()
    k = H.FOLD_K
    raw = np.load(DATA / "raw.npz", allow_pickle=True)
    fz = np.load(DATA / "folds.npz", allow_pickle=True)
    X = np.asarray(raw["X"], dtype=np.float64)
    y = np.asarray(raw["y"]).ravel()
    tr, te, seed = fz[f"train_{k}"], fz[f"test_{k}"], int(fz["meta"][k][0])
    names, classes = (json.loads((DATA / f).read_text(encoding="utf-8"))
                      for f in ("feature_names.json", "label_names.json"))
    assert len(names) == X.shape[1] and len(classes) == len(np.unique(y))
    types = (["continuous", "categorical", "categorical"]
             + ["presence"] * (len(names) - 3))
    ref = H.reference_row(X[tr], types, missing=MISS)
    release = pd.read_csv(RELEASE, float_precision="round_trip")
    model, table, P, info = H.fit_and_read(X, y, tr, te, seed, release, DS)
    assert list(model.classes_) == list(range(len(classes)))

    yi = np.unique(y[tr], return_inverse=True)[1]
    rows = []
    for f, name in enumerate(names):
        x = X[:, f]
        miss = MISS if (x == MISS).any() else None
        cuts = None
        if types[f] == "continuous":
            cuts = W.cut_order(X[tr, f], yi)
            H.check_replay(table.reader, f, cuts, X[tr, f])
        for r in W.value_rows(x, ref[f], cuts=cuts, missing=miss,
                              level_names=LEVELS.get(f)):
            if types[f] == "presence":
                lab = (f"{name}（无，参考）" if r["is_reference"]
                       else f"{name}（有）")
            elif r["missing"]:
                lab = f"{name}：未记录"
            else:
                lab = f"{name}：{r['label']}" + (
                    "（参考）" if r["is_reference"] else "")
            rows.append(dict(r, feature=f, name=name, row=lab))
    labels = [r["row"] for r in rows]
    assert len(set(labels)) == len(labels)
    value, n = W.value_table(table, X, [(r["feature"], r["mask"])
                                        for r in rows], ref)
    top = W.top_weights(value, labels, classes, k=TOP_K,
                        rows=[i for i, r in enumerate(rows)
                              if not r["is_reference"]])
    write(out / "piwei_weight_table.csv",
          ["row", "feature", "n", "is_reference"]
          + [f"weight_{c}" for c in classes],
          [[r["row"], r["name"], int(n[i]), int(r["is_reference"])]
           + [f"{v + 0.0:.6f}" for v in value[i]]
           for i, r in enumerate(rows)])
    sw = table.segment_weights()
    write(out / "piwei_segment_table.csv",
          ["feature", "segment", "lower", "upper"]
          + [f"weight_{c}" for c in classes],
          [[names[int(table.feature[j])], int(table.segment[j]),
            f"{table.lo[j]:g}", f"{table.hi[j]:g}"]
           + [f"{v + 0.0:.6f}" for v in sw[j]]
           for j in range(len(sw))])
    write(out / "piwei_top_weights.csv", ["class", "rank", "row", "n",
                                          "weight"],
          [[c, r + 1, lab, int(n[i]), f"{v:.6f}"]
           for c in classes for r, (i, lab, v) in enumerate(top[c])])
    summary = dict(
        task="weights of DASDE-Net on the TCM data set (RQ7)",
        command="python analysis/tcm_weights_case.py",
        started_beijing=started, finished_beijing=H.now_bj(),
        environment=H.versions(), code_sha256=H.code_hashes(),
        dataset=DS, fold_k=k, seed=seed, n=int(len(X)),
        n_features=int(X.shape[1]), n_train=int(len(tr)), classes=classes,
        n_rows=len(rows), n_segments=int(len(sw)),
        reference=dict(age=float(ref[0]), sex=float(ref[1]),
                       duration=float(ref[2])),
        weight_unit="class-centred score", **info)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(f"[{H.now_bj()}] {DS}: test macro-F1 "
          f"{info['test_fold']['macro_f1']:.6f} (difference to the release "
          f"{info['test_fold']['macro_f1_diff']:+.1e}); table agreement test "
          f"{info['table']['agree_test']:.4f}, all "
          f"{info['table']['agree_all']:.4f}; {len(rows)} rows, "
          f"{len(sw)} segments", flush=True)
    for c in classes:
        print("  ", c, "; ".join(f"{lab} {v:+.3f}"
                                 for _, lab, v in top[c][:5]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
