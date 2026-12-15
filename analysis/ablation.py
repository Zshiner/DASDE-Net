# -*- coding: utf-8 -*-
"""RQ3 component ablation on all 690 splits.

Every variant is a model file written by experiments/gen_variants.py into
experiments/ablation/: A (segment encoding), B (distribution branch) and C
(two-stage self-distillation) removed alone or together, and targeted changes
of their parts. For every variant and metric, delta = variant - DASDE-Net
(negative = the variant scores lower). The split-level test is a two-sided
paired Wilcoxon test on the 690 splits, the data-set-level test the same test
on the 23 per-dataset means (columns ds_*); both are unadjusted. ds_lower
counts the data sets on which the variant has the lower mean; conflict marks
a significant split-level test whose direction differs from the mean
(common.conflict).

Output: outputs/stats/ablation.csv
"""
from __future__ import annotations

import pandas as pd

from common import (ABL_ARMS, COL2MET, STATS, conflict, ensure_dirs,
                    load_ours_k, load_variant, paired_wilcoxon)

METS = ["f1_fin", "wf1_fin", "bac_fin", "gm_fin", "acc_fin", "auc_fin",
        "ap_fin"]


def compare(x, y):
    """Variant x minus reference y (both indexed by ds, k)."""
    assert x.index.equals(y.index) and x.notna().all() and y.notna().all()
    mx, my = x.groupby(level=0).mean(), y.groupby(level=0).mean()
    return dict(n=len(x), delta=float((x - y).mean()),
                p=paired_wilcoxon(x, y), conflict=conflict(x - y),
                ds_p=paired_wilcoxon(mx, my),
                ds_lower=int((mx < my).sum()), ds_higher=int((mx > my).sum()))


def main():
    ensure_dirs()
    ours = load_ours_k()
    rows = []
    for arm in ABL_ARMS:
        df = load_variant("ablation", arm).loc[ours.index]
        for m in METS:
            rows.append(dict(arm=arm, metric=COL2MET[m],
                             **compare(df[m].astype(float),
                                       ours[m].astype(float))))
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "ablation.csv", index=False, lineterminator="\n")
    print(res.pivot(index="arm", columns="metric", values="delta")
          .loc[ABL_ARMS].round(4).to_string())


if __name__ == "__main__":
    main()
