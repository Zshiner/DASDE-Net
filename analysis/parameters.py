# -*- coding: utf-8 -*-
"""RQ4 parameter landscape: 12 parameters, 31 one-dimensional variants.

Each variant is a separate model file (experiments/parameters/) that changes
one constant of the fixed configuration. Every variant is paired with DASDE-Net
on all 690 splits (Wilcoxon, seven metrics). A difference is called
substantial when p < 0.05 and |delta| >= 0.002, and a substantial degradation
when, in addition, delta < 0 (all metrics are higher-is-better).

The substantive plateau of a parameter is the contiguous range of tested
values around the frozen value that shows no substantial degradation.

gmean_trend is "up" when the G-mean difference rises strictly over all tested
values of a parameter (the fixed value counts as 0) and at least one variant
has a substantial G-mean difference.

The threshold 0.002 is a practical one; its sensitivity is reported for
0.001, 0.002 and 0.005 (number of variants without any substantial
difference and number of parameters whose plateau covers every tested value).

Outputs: outputs/stats/parameters.csv (variant x metric),
outputs/stats/parameters_plateau.csv (one row per parameter),
outputs/stats/parameters_threshold.csv (threshold sensitivity).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (COL2MET, STATS, conflict, ensure_dirs, load_ours_k,
                    load_variant, paired_wilcoxon, variant_arms)

MET = ["f1_fin", "gm_fin", "bac_fin", "wf1_fin", "acc_fin", "auc_fin",
       "ap_fin"]

# parameter -> (frozen value, [(variant, value), ...])
GROUPS = {
    "A_bins": (16, [("bin4", 4), ("bin8", 8), ("bin32", 32),
                    ("bin64", 64)]),
    "B_ratio": (1.0, [("r05", 0.5), ("r2", 2.0)]),
    "net_number": (10, [("n1", 1), ("n3", 3), ("n5", 5), ("n20", 20)]),
    "net_width": (256, [("h128", 128), ("h512", 512), ("h768", 768)]),
    "net_depth": (2, [("d1", 1), ("d3", 3)]),
    "net_dropout": (0.10, [("dr0", 0.0), ("dr20", 0.20)]),
    "net_lr": (0.001, [("lr05", 0.0005), ("lr20", 0.002)]),
    "C_inner_folds": (3, [("cv5", 5)]),
    "C_epoch_mult": (1.5, [("m100", 1.0), ("m125", 1.25), ("m175", 1.75),
                           ("m200", 2.0), ("m250", 2.5)]),
    "C_soft_mix": (0.2, [("a10", 0.1), ("a40", 0.4)]),
    "C_sharpen": (2.0, [("s10", 1.0), ("s30", 3.0)]),
    "C_ema_decay": (0.95, [("ema90", 0.90), ("ema99", 0.99)]),
}
N_VARIANTS = sum(len(v) for _, v in GROUPS.values())


THR = 0.002
THR_SENS = (0.001, 0.002, 0.005)


def plateaus(res, thr):
    """Plateau rows of every parameter and the number of variants without
    any substantial difference, for a given |delta| threshold."""
    deg = res.p.lt(0.05) & res.delta.le(-thr)
    sub = res.p.lt(0.05) & res.delta.abs().ge(thr)
    prow = []
    for par, (v0, variants) in GROUPS.items():
        bad = {a: bool(deg[res.arm == a].any()) for a, _ in variants}
        vals = sorted([(v0, None)] + [(v, a) for a, v in variants])
        i0 = [i for i, (_, a) in enumerate(vals) if a is None][0]
        lo = i0
        while lo - 1 >= 0 and not bad[vals[lo - 1][1]]:
            lo -= 1
        hi = i0
        while hi + 1 < len(vals) and not bad[vals[hi + 1][1]]:
            hi += 1
        gm = {a: float(res[(res.arm == a) & (res.metric == "gmean")]
                       .delta.iloc[0]) for a, _ in variants}
        seq = [0.0 if a is None else gm[a] for _, a in vals]
        up = all(y > x for x, y in zip(seq[:-1], seq[1:]))
        big = any(bool(sub[(res.arm == a) & (res.metric == "gmean")].any())
                  for a, _ in variants)
        prow.append(dict(parameter=par, frozen=v0,
                         plateau_lo=vals[lo][0], plateau_hi=vals[hi][0],
                         n_values=len(vals),
                         full_plateau=(lo == 0 and hi == len(vals) - 1),
                         gmean_trend="up" if up and big else "",
                         degrading_variants=";".join(
                             a for a, b in bad.items() if b)))
    n_flat = sum(1 for a in res.arm.unique() if not sub[res.arm == a].any())
    return prow, n_flat


def main():
    ensure_dirs()
    ours = load_ours_k()
    arms = [a for _, v in GROUPS.values() for a, _ in v]
    assert sorted(arms) == sorted(variant_arms("parameters"))
    rows = []
    for a in arms:
        sub = load_variant("parameters", a)
        for col in MET:
            x = sub[col].to_numpy(dtype=float)
            y = ours.loc[sub.index, col].to_numpy(dtype=float)
            d = float(np.mean(x - y))
            p = paired_wilcoxon(x, y)
            rows.append(dict(arm=a, metric=COL2MET[col], delta=d, p=p,
                             conflict=conflict(x - y),
                             substantial=(p < 0.05 and abs(d) >= THR),
                             degradation=(p < 0.05 and d <= -THR)))
    res = pd.DataFrame(rows)
    assert res.arm.nunique() == N_VARIANTS == 31 and len(GROUPS) == 12
    assert not (res.conflict & res.substantial).any()
    res.to_csv(STATS / "parameters.csv", index=False, lineterminator="\n")

    prow, n_flat = plateaus(res, THR)
    pd.DataFrame(prow).to_csv(STATS / "parameters_plateau.csv", index=False,
                              lineterminator="\n")
    sens = []
    for thr in THR_SENS:
        pr, nf = plateaus(res, thr)
        sens.append(dict(threshold=thr, n_flat=nf,
                         n_full=sum(r["full_plateau"] for r in pr)))
    pd.DataFrame(sens).to_csv(STATS / "parameters_threshold.csv", index=False,
                              lineterminator="\n")
    print(f"variants without any substantial difference: {n_flat}/"
          f"{N_VARIANTS}")
    print(pd.DataFrame(prow).to_string(index=False))


if __name__ == "__main__":
    main()
