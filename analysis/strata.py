# -*- coding: utf-8 -*-
"""RQ2 stratified comparisons.

Strata by imbalance ratio IR, sample size n and number of classes. In each
stratum: mean paired difference DASDE-Net - baseline over the splits of the
data sets in the stratum (macro-F1 and G-mean) with an unadjusted two-sided
Wilcoxon p, against four fixed baselines: the three boosted-tree baselines
with the best macro-F1 average rank (XGBoost, GradientBoosting, CatBoost)
and the best-ranked foundation model (Kumo-Tabular). conflict marks a
significant test whose direction differs from the mean (common.conflict);
n_higher and n_lower count the splits on which DASDE-Net is higher or lower,
and top_ds is the data set with the largest absolute mean difference.

Output: outputs/stats/strata.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (STATS, conflict, dataset_meta, ensure_dirs,
                    load_baseline, load_ours, paired_wilcoxon)

FIXED = ["xgboost", "gradient_boosting", "catboost", "kumo"]
M2COL = {"macro_f1": "f1_fin", "gmean": "gm_fin"}


def strata_of(meta, sets):
    m = meta.loc[sets]
    out = {}
    out["IR 2-3"] = m[(m.imbalance >= 2) & (m.imbalance < 3)].index
    out["IR 3-10"] = m[(m.imbalance >= 3) & (m.imbalance < 10)].index
    out["IR>=10"] = m[m.imbalance >= 10].index
    out["n<500"] = m[m.n < 500].index
    out["n 500-1000"] = m[(m.n >= 500) & (m.n < 1000)].index
    out["n>=1000"] = m[m.n >= 1000].index
    out["binary"] = m[m.L == 2].index
    out["multiclass"] = m[m.L > 2].index
    return out


def main():
    ensure_dirs()
    ours = load_ours()
    arms = {g: load_baseline(g) for g in FIXED}
    meta = dataset_meta()
    sets = sorted(ours.index.get_level_values(0).unique())
    strat = strata_of(meta, sets)
    rows = []
    for met, oc in M2COL.items():
        for sname, ds_list in strat.items():
            ds_set = set(ds_list)
            omask = ours.index.get_level_values(0).isin(ds_set)
            for g in FIXED:
                a = arms[g][met].astype(float).dropna()
                common = a.index.intersection(ours.index[omask])
                x = ours.loc[common, oc].to_numpy(dtype=float)
                y = a.loc[common].to_numpy()
                by = pd.Series(x - y, index=common).groupby(level=0).mean()
                top = by.abs().idxmax()
                rows.append(dict(metric=met, stratum=sname,
                                 n_sets=len(ds_list), arm=g,
                                 delta=float(np.mean(x - y)),
                                 p=paired_wilcoxon(x, y),
                                 conflict=conflict(x - y),
                                 n_higher=int((x > y).sum()),
                                 n_lower=int((x < y).sum()), top_ds=top,
                                 top_ds_delta=float(by[top])))
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "strata.csv", index=False, lineterminator="\n")
    print(res.pivot_table(index=["metric", "stratum"], columns="arm",
                          values="delta", sort=False).round(4).to_string())


if __name__ == "__main__":
    main()
