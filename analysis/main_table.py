# -*- coding: utf-8 -*-
"""RQ1 main comparison: DASDE-Net versus the 20 baselines on 690 paired splits.

For every baseline and metric: two-sided paired Wilcoxon signed-rank test on
the common splits and Holm correction over the 20 comparisons of the same
metric (split level). The same test is repeated on the 23 per-dataset means
(columns ds_delta, p_ds, ds_holm_p, ds_sig), because the splits of one data
set share samples and are not independent; ds_win and ds_loss count the data
sets on which DASDE-Net has the higher or the lower mean.
delta = baseline - DASDE-Net, so a negative delta means DASDE-Net is higher.

Outputs
  outputs/stats/main_table.csv      baseline x metric statistics
  outputs/stats/main_ours_mean.csv  DASDE-Net means over the 690 splits
  outputs/stats/main_ranks.csv      21-model macro-F1 average rank and number
                                    of data sets with the highest mean
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (BASELINES, METRICS, OURS_COL, STATS, conflict,
                    ensure_dirs, holm, load_baseline, load_ours,
                    paired_wilcoxon)


def main():
    ensure_dirs()
    ours = load_ours()
    arms = {g: load_baseline(g) for g in BASELINES}

    rows = []
    for met in METRICS:
        oc = OURS_COL[met]
        stats = []
        for g in BASELINES:
            a = arms[g][met].astype(float).dropna()
            common = a.index.intersection(ours.index)
            x = a.loc[common].to_numpy()
            y = ours.loc[common, oc].to_numpy(dtype=float)
            p = paired_wilcoxon(x, y)
            am = a.groupby(level=0).mean()
            om = ours.loc[common, oc].groupby(level=0).mean()
            win = int((om > am.reindex(om.index)).sum())
            loss = int((om < am.reindex(om.index)).sum())
            # dataset level: paired Wilcoxon on the per-dataset means
            amd = am.reindex(om.index).to_numpy(dtype=float)
            omd = om.to_numpy(dtype=float)
            p_ds = paired_wilcoxon(amd, omd)
            assert not conflict(x - y) and not conflict(amd - omd), (met, g)
            stats.append(dict(metric=met, arm=g, n_pair=len(common),
                              mean_arm=float(a.mean()),
                              mean_ours_common=float(np.mean(y)),
                              delta=float(np.mean(x) - np.mean(y)),
                              p=p, ds_win=win, ds_loss=loss,
                              ds_delta=float(np.mean(amd - omd)),
                              p_ds=p_ds))
        hp = holm([s["p"] for s in stats])
        hd = holm([s["p_ds"] for s in stats])
        for s, h, h2 in zip(stats, hp, hd):
            s["holm_p"] = float(h)
            s["sig"] = ("tie" if h >= 0.05
                        else ("win" if s["delta"] > 0 else "lose"))
            s["ds_holm_p"] = float(h2)
            s["ds_sig"] = ("tie" if h2 >= 0.05
                           else ("win" if s["ds_delta"] > 0 else "lose"))
        rows += stats
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "main_table.csv", index=False, lineterminator="\n")

    mean_ours = pd.DataFrame(
        [dict(metric=m, mean=float(ours[OURS_COL[m]].mean()))
         for m in METRICS])
    mean_ours.to_csv(STATS / "main_ours_mean.csv", index=False,
                     lineterminator="\n")

    # 21-model macro-F1 average ranks and wins (per-dataset means)
    per_ds = {g: arms[g]["macro_f1"].astype(float).groupby(level=0).mean()
              for g in BASELINES}
    per_ds["OURS"] = ours["f1_fin"].groupby(level=0).mean()
    tab = pd.DataFrame(per_ds)
    # a data set counts as a win only for a unique highest mean; on
    # analcatdata_authorship TabPFN-3.5 and Kumo-Tabular both reach 1.0, so
    # that data set has no winner
    top = tab.max(axis=1)
    unique = (tab.eq(top, axis=0)).sum(axis=1) == 1
    assert (~unique).sum() == 1, list(tab.index[~unique])
    champ = tab[unique].idxmax(axis=1).value_counts()
    rank = tab.rank(axis=1, ascending=False).mean().sort_values()
    pd.DataFrame(dict(model=rank.index, avg_rank=rank.to_numpy(),
                      champions=[int(champ.get(n, 0)) for n in rank.index])
                 ).to_csv(STATS / "main_ranks.csv", index=False,
                          lineterminator="\n")

    print("DASDE-Net means:", {r.metric: round(r.mean, 4)
                              for r in mean_ours.itertuples()})
    for met in METRICS:
        sub = res[res.metric == met]
        print(f"{met:<12} split level: DASDE-Net higher {int((sub.sig == 'lose').sum())}, "
              f"not significant {int((sub.sig == 'tie').sum())}, "
              f"lower {int((sub.sig == 'win').sum())}; data-set level "
              f"{int((sub.ds_sig == 'lose').sum())}/"
              f"{int((sub.ds_sig == 'tie').sum())}/"
              f"{int((sub.ds_sig == 'win').sum())}")


if __name__ == "__main__":
    main()
