# -*- coding: utf-8 -*-
"""RQ5 comparison with class-weighted baselines.

Seven baselines get their native class-weight option added to the TPE search
space (results/class_weight/), everything else unchanged.
  cw-base  weighted baseline - original baseline (unadjusted p)
  ours-cw  DASDE-Net - weighted baseline, Holm correction over the seven
           comparisons of each metric
  adopt    share of splits on which the search selected a weighted option

XGBoost has a weighting option only on binary tasks; its multiclass splits
repeat the original search. class_weight_xgb_binary.csv repeats the two
XGBoost comparisons on the binary-task splits alone (unadjusted p) and
gives the adoption rate on those splits.

Outputs: outputs/stats/class_weight.csv, class_weight_xgb_binary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (RESULTS, ROOT, STATS, ensure_dirs, holm, load_ours_k,
                    paired_wilcoxon, read_csv)

ARMS = {"xgboost_cw": "xgboost", "lightgbm_cw": "lightgbm",
        "random_forest_cw": "random_forest",
        "extra_trees_cw": "extra_trees",
        "decision_tree_cw": "decision_tree",
        "logistic_regression_cw": "logistic_regression",
        "svm_cw": "svm"}
MET = ["macro_f1", "gmean", "bal_acc", "weighted_f1", "accuracy", "auroc",
       "auprc"]
O2C = {"macro_f1": "f1_fin", "gmean": "gm_fin", "bal_acc": "bac_fin",
       "weighted_f1": "wf1_fin", "accuracy": "acc_fin", "auroc": "auc_fin",
       "auprc": "ap_fin"}


def idx_of(df):
    d = df.copy()
    d["k"] = d.seed * 3 + d.fold
    return d.set_index(["dataset", "k"]).sort_index()


def versus(ref, d_cw, cols):
    """ref - weighted baseline on the common splits, Holm over the arms."""
    res = {}
    for a in ARMS:
        sub = d_cw[a]
        common = ref.index.intersection(sub.index)
        res[a] = {}
        for col in MET:
            x = ref.loc[common, cols[col]].to_numpy(dtype=float)
            y = pd.to_numeric(sub.loc[common, col],
                              errors="coerce").to_numpy()
            m = ~np.isnan(y)
            res[a][col] = (float((x[m] - y[m]).mean()),
                           paired_wilcoxon(x[m], y[m]), int(m.sum()))
    rows = []
    for col in MET:
        hp = holm([res[a][col][1] for a in ARMS])
        for a, h in zip(ARMS, hp):
            d, p, n_ = res[a][col]
            rows.append(dict(arm=a, metric=col, delta=d, p=p,
                             p_holm=float(h), n=n_))
    return rows


def main():
    ensure_dirs()
    cw = read_csv(RESULTS / "class_weight" / "class_weight_690.csv")
    ours = load_ours_k()
    ours.index = ours.index.set_names(["dataset", "k"])
    d_cw = {a: idx_of(cw[cw.group == a]) for a in ARMS}
    for a in ARMS:
        assert len(d_cw[a]) == 690, (a, len(d_cw[a]))
    rows = []

    for a, base in ARMS.items():
        d_b = idx_of(read_csv(RESULTS / "main" / "baselines" / f"{base}.csv"))
        common = d_cw[a].index.intersection(d_b.index)
        for col in MET:
            x = pd.to_numeric(d_cw[a].loc[common, col], errors="coerce")
            y = pd.to_numeric(d_b.loc[common, col], errors="coerce")
            m = x.notna() & y.notna()
            rows.append(dict(line="cw-base", arm=a, metric=col,
                             delta=float((x[m] - y[m]).mean()),
                             p=paired_wilcoxon(x[m], y[m]), n=int(m.sum())))

    rows += [dict(line="ours-cw", **r) for r in versus(ours, d_cw, O2C)]

    for a in ARMS:
        sub = cw[cw.group == a]
        key = "'spw': 'balanced'" if a == "xgboost_cw" else \
            "'class_weight': 'balanced"
        hit = sub.params.astype(str).str.contains(key, regex=False)
        rows.append(dict(line="adopt", arm=a, metric="adoption_rate",
                         delta=float(hit.mean()), p=np.nan, n=len(sub)))
    pd.DataFrame(rows).to_csv(STATS / "class_weight.csv", index=False,
                              lineterminator="\n")

    # XGBoost on the binary-task splits alone
    ncls = read_csv(ROOT / "data" / "datasets.csv").set_index(
        "dataset").n_classes
    xb = d_cw["xgboost_cw"]
    is_bin = np.asarray(
        xb.index.get_level_values("dataset").map(ncls) == 2)
    d_b = idx_of(read_csv(RESULTS / "main" / "baselines" / "xgboost.csv"))
    same = all(np.array_equal(
        pd.to_numeric(xb.loc[~is_bin, c]).to_numpy(),
        pd.to_numeric(d_b.loc[xb.index[~is_bin], c]).to_numpy())
        for c in MET)
    assert same, "multiclass XGBoost rows differ from the original search"
    xi = xb.index[is_bin]
    xrows = []
    for line, ref, cols, sign in (("cw-base", d_b, {c: c for c in MET}, -1),
                                  ("ours-cw", ours, O2C, 1)):
        for col in MET:
            x = pd.to_numeric(ref.loc[xi, cols[col]]).to_numpy(dtype=float)
            y = pd.to_numeric(xb.loc[xi, col]).to_numpy(dtype=float)
            xrows.append(dict(line=line, metric=col,
                              delta=float(sign * (x - y).mean()),
                              p=paired_wilcoxon(x, y), n=len(xi)))
    hit = xb.params.astype(str).str.contains("'spw': 'balanced'",
                                             regex=False).to_numpy()
    assert not hit[~is_bin].any()
    xrows.append(dict(line="adopt", metric="adoption_rate",
                      delta=float(hit[is_bin].mean()), p=np.nan,
                      n=int(is_bin.sum())))
    xrows.append(dict(line="unchanged", metric="multiclass_splits",
                      delta=float((~is_bin).sum()), p=np.nan,
                      n=int((~is_bin).sum())))
    pd.DataFrame(xrows).to_csv(STATS / "class_weight_xgb_binary.csv",
                               index=False, lineterminator="\n")
    print("class-weight statistics written")


if __name__ == "__main__":
    main()
