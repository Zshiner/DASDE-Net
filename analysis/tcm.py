# -*- coding: utf-8 -*-
"""RQ7: DASDE-Net and the 20 baselines on the TCM data set (30 splits).

The data set (data/tcm/piwei_syndrome) is evaluated with the protocol of the
benchmark: the same 30 stored splits per data set, the same baselines and
searches. For every metric: two-sided paired Wilcoxon signed-rank test on the
30 splits and Holm correction over the 20 comparisons of the same metric,
the split-level procedure of main_table.py; with a single data set there is
no dataset-level test. Average macro-F1 ranks of the 21 models are computed
within each split (rank 1 is the best, ties share their average rank) and
averaged over the 30 splits. Rarest-class F1 (stomach yin deficiency) follows
perclass.py: baselines from their pc_f1 column (four decimals, sorted label
order), DASDE-Net from its stored predictions rounded to the same four
decimals, paired Wilcoxon with Holm correction over the 20 comparisons.

delta = baseline - DASDE-Net in tcm_main.csv (as in main_table.csv) and
DASDE-Net - baseline in tcm_rare_f1.csv (as in perclass_rare_f1.csv).

Outputs
  outputs/stats/tcm_main.csv       baseline x metric statistics
  outputs/stats/tcm_ours.csv       DASDE-Net mean and SD per metric
  outputs/stats/tcm_ranks.csv      21-model macro-F1 average rank
  outputs/stats/tcm_rare_f1.csv    rarest-class F1 against the baselines
  outputs/stats/tcm_classwise.csv  DASDE-Net class-wise F1 and recall
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (BASELINES, METRICS, OURS_COL, STATS, TCM_DATA, TCM_DS,
                    TCM_RESULTS, conflict, ensure_dirs, holm, load_tcm_baseline,
                    load_tcm_ours, paired_wilcoxon)


def preds_by_k():
    z = np.load(TCM_RESULTS / "preds" / "dasde_net.npz", allow_pickle=False)
    out = {}
    for key in z.files:
        ds, k, field = key.split("__")
        assert ds == TCM_DS
        out.setdefault(int(k[1:]), {})[field] = z[key]
    return out


def main():
    ensure_dirs()
    ours = load_tcm_ours()
    arms = {g: load_tcm_baseline(g) for g in BASELINES}
    keys = list(ours.index)

    rows = []
    for met in METRICS:
        y = ours[OURS_COL[met]].to_numpy(dtype=float)
        stats = []
        for g in BASELINES:
            a = arms[g].loc[keys, met].astype(float)
            assert a.notna().all(), (g, met)
            x = a.to_numpy()
            assert not conflict(x - y), (g, met)
            stats.append(dict(metric=met, arm=g, n_pair=len(x),
                              mean_arm=float(x.mean()),
                              sd_arm=float(x.std(ddof=1)),
                              mean_ours=float(y.mean()),
                              delta=float(x.mean() - y.mean()),
                              p=paired_wilcoxon(x, y)))
        for s, h in zip(stats, holm([s["p"] for s in stats])):
            s["holm_p"] = float(h)
            s["sig"] = ("tie" if h >= 0.05
                        else ("win" if s["delta"] > 0 else "lose"))
        rows += stats
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "tcm_main.csv", index=False, lineterminator="\n")

    pd.DataFrame([dict(metric=m, mean=float(ours[OURS_COL[m]].mean()),
                       sd=float(ours[OURS_COL[m]].std(ddof=1)))
                  for m in METRICS]).to_csv(
        STATS / "tcm_ours.csv", index=False, lineterminator="\n")

    # macro-F1 ranks within each split, averaged over the 30 splits
    tab = pd.DataFrame({g: arms[g].loc[keys, "macro_f1"].astype(float)
                        for g in BASELINES})
    tab["OURS"] = ours["f1_fin"].to_numpy(dtype=float)
    rank = tab.rank(axis=1, ascending=False).mean().sort_values()
    pd.DataFrame(dict(model=rank.index, avg_rank=rank.to_numpy(),
                      mean_macro_f1=[float(tab[m].mean())
                                     for m in rank.index])).to_csv(
        STATS / "tcm_ranks.csv", index=False, lineterminator="\n")

    # class-wise F1 and recall of DASDE-Net from its stored predictions
    y_all = np.asarray(np.load(TCM_DATA / TCM_DS / "raw.npz")["y"]).ravel()
    cls, cnt = np.unique(y_all, return_counts=True)
    rare = int(np.argmin(cnt))
    assert int((cnt == cnt.min()).sum()) == 1
    from sklearn.metrics import f1_score, recall_score
    P = preds_by_k()
    meta = np.load(TCM_DATA / TCM_DS / "folds.npz")["meta"]
    f1_k, rec_k = {}, {}
    for k, z in sorted(P.items()):
        te = z["te"]
        yt, pr = y_all[te], np.asarray(z["pred"])
        key = (int(meta[k][0]), int(meta[k][1]))
        f1_k[key] = f1_score(yt, pr, average=None, labels=list(cls),
                             zero_division=0)
        rec_k[key] = recall_score(yt, pr, average=None, labels=list(cls),
                                  zero_division=0)
    assert sorted(f1_k) == keys
    F1 = np.array([f1_k[k] for k in keys])
    REC = np.array([rec_k[k] for k in keys])
    names = pd.read_json(TCM_DATA / TCM_DS / "label_names.json",
                         typ="series").tolist()
    pd.DataFrame(dict(label=cls, name=names, n=cnt, f1=F1.mean(0),
                      recall=REC.mean(0))).to_csv(
        STATS / "tcm_classwise.csv", index=False, lineterminator="\n")

    # rarest-class F1 against the baselines
    ours_r4 = np.array([float(f"{v:.4f}") for v in F1[:, rare]])
    st = []
    for g in BASELINES:
        pc = arms[g].loc[keys, "pc_f1"].astype(str)
        x = np.array([float(s.split(";")[rare]) for s in pc])
        assert all(len(s.split(";")) == len(cls) for s in pc)
        st.append(dict(arm=g, n_pair=len(x), mean_arm=float(x.mean()),
                       mean_ours=float(ours_r4.mean()),
                       delta=float(ours_r4.mean() - x.mean()),
                       p=paired_wilcoxon(ours_r4, x)))
    for s, h in zip(st, holm([s["p"] for s in st])):
        s["holm_p"] = float(h)
    pd.DataFrame(st).to_csv(STATS / "tcm_rare_f1.csv", index=False,
                            lineterminator="\n")

    print(f"TCM: DASDE-Net macro-F1 {ours['f1_fin'].mean():.4f}, "
          f"rare class {names[rare]} n={int(cnt[rare])}")
    for met in METRICS:
        sub = res[res.metric == met]
        print(f"  {met:<12} DASDE-Net higher {int((sub.sig == 'lose').sum())}, "
              f"not significant {int((sub.sig == 'tie').sum())}, "
              f"lower {int((sub.sig == 'win').sum())}")
    print("  ranks:", {m: round(v, 3) for m, v in rank.head(4).items()})


if __name__ == "__main__":
    main()
