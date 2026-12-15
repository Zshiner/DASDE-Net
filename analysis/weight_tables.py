# -*- coding: utf-8 -*-
"""RQ6 agreement of one weight table with DASDE-Net.

Inputs (experiments/weights/run_weight_tables.py), all on test folds:
  results/weights/candidates_s0_4.csv  44 candidate tables on seeds 0 to 4
  results/weights/tables_690.csv       the tables reported in the paper on
                                       all 690 splits
  results/weights/tables_tcm.csv       the same on the 30 TCM splits
kl_syn25_0.01 is the table of the paper (dasde_net_weights.matched_table). It
was chosen on seeds 0 to 4 only, by the rule of run_weight_tables.py: the
highest agreement (averaged over the splits of a data set, then over the 23
data sets); among the tables within 0.2 points of it the smallest total
variation distance; among those within 0.0005 of that distance the one with
the fewest steps (steps()). This script repeats the choice and stops if it
gives another table.

Outputs
  outputs/stats/weight_candidates.csv  candidates: agreement, distances, steps
  outputs/stats/weight_tables.csv      reported tables on all seeds, seeds 0-4,
                                       seeds 5-9 and the TCM data
  outputs/stats/weight_tables_ds.csv   agreement of the matched table per
                                       data set
  outputs/stats/weight_tables_vs.csv   matched table against the others
                                       (agreement) and against the model
                                       (metrics when used as a classifier)
  outputs/stats/weight_tables_tcm_vs.csv
                                       matched table against the model on the
                                       30 TCM splits (metrics when used as a
                                       classifier)
  outputs/stats/weight_cases.csv       exactness of the case weights
"""
from __future__ import annotations

import pandas as pd

from common import COL2MET, RESULTS, STATS, ensure_dirs, paired_wilcoxon, \
    read_csv

MATCHED = "kl_syn25_0.01"
REPORTED = ["branch", "mean", "mean_scaled", "ridge", MATCHED]
W = RESULTS / "weights"


def steps(t):
    """Number of steps beyond reading the case weights, for the tie break."""
    simple = {"rate": 0, "mean": 0, "mean_syn50": 1, "mean_scaled": 1,
              "mean_syn50_scaled": 2, "ridge": 2, "ridge_syn50": 3,
              "ridge_all50": 3}
    return simple.get(t, 3 if t.startswith("kl_fit") else 4)


def by_dataset(d, cols):
    """Mean over the splits of each data set, then over the data sets."""
    g = d.groupby(["table", "ds"])[cols].mean()
    return g.groupby(level=0).mean()


def main():
    ensure_dirs()
    c = read_csv(W / "candidates_s0_4.csv")
    c = c[c.table != "model"]
    assert (c.k < 15).all() and (c.groupby("table").size() == 345).all()
    s = by_dataset(c, ["agree", "tv", "kl", "agree_train", "f1_fin"])
    s["steps"] = [steps(t) for t in s.index]
    near = s[s.agree >= s.agree.max() - 0.002]
    close = near[near.tv <= near.tv.min() + 0.0005]
    pick = close.sort_values(["steps", "tv"]).index[0]
    assert pick == MATCHED, pick
    s["within_0.2_points"] = s.index.isin(near.index)
    s["chosen"] = s.index == pick
    s = s.sort_values("agree", ascending=False)
    s.reset_index().to_csv(STATS / "weight_candidates.csv", index=False,
                           lineterminator="\n")

    t = read_csv(W / "tables_690.csv")
    u = read_csv(W / "tables_tcm.csv")
    assert (t.groupby("table").size() == 690).all()
    assert (u.groupby("table").size() == 30).all()
    # the candidates repeat the reported tables on seeds 0 to 4
    key = ["ds", "k", "table"]
    a = t[t.k < 15].set_index(key).sort_index()
    b = c.set_index(key)
    same = a.index.intersection(b.index)
    assert len(same) == 345 * (len(REPORTED) - 1)
    assert (a.loc[same, "agree"] == b.loc[same, "agree"]).all()

    cols = ["agree", "tv", "kl", "agree_train", "f1_fin"]
    rows = []
    for name, d in (("all", t), ("seeds0_4", t[t.k < 15]),
                    ("seeds5_9", t[t.k >= 15]), ("tcm", u)):
        m = by_dataset(d, cols)
        for x in ["model"] + REPORTED:
            rows.append(dict(part=name, table=x, **m.loc[x].to_dict()))
    pd.DataFrame(rows).to_csv(STATS / "weight_tables.csv", index=False,
                              lineterminator="\n")

    X = {n: d.set_index(["ds", "k"]).sort_index()
         for n, d in t.groupby("table")}
    ds = X[MATCHED].groupby(level=0).agree.mean().sort_values()
    ds.reset_index().rename(columns={"agree": "agreement"}).to_csv(
        STATS / "weight_tables_ds.csv", index=False, lineterminator="\n")

    vs = []
    for o in [x for x in REPORTED if x != MATCHED]:
        d = X[MATCHED].agree - X[o].agree
        dm = d.groupby(level=0).mean()
        vs.append(dict(other=o, metric="agreement", delta=float(d.mean()),
                       p=paired_wilcoxon(d), ds_higher=int((dm > 0).sum()),
                       ds_lower=int((dm < 0).sum()),
                       ds_p=paired_wilcoxon(dm)))
    for col, met in COL2MET.items():
        d = (X[MATCHED][col] - X["model"][col]).astype(float)
        dm = d.groupby(level=0).mean()
        vs.append(dict(other="model", metric=met, delta=float(d.mean()),
                       p=paired_wilcoxon(d), ds_higher=int((dm > 0).sum()),
                       ds_lower=int((dm < 0).sum()),
                       ds_p=paired_wilcoxon(dm)))
    pd.DataFrame(vs).to_csv(STATS / "weight_tables_vs.csv", index=False,
                            lineterminator="\n")

    Y = {n: d.set_index("k").sort_index() for n, d in u.groupby("table")}
    tv = []
    for col, met in COL2MET.items():
        d = (Y[MATCHED][col] - Y["model"][col]).astype(float)
        tv.append(dict(metric=met, delta=float(d.mean()),
                       p=paired_wilcoxon(d), n_higher=int((d > 0).sum()),
                       n_lower=int((d < 0).sum())))
    pd.DataFrame(tv).to_csv(STATS / "weight_tables_tcm_vs.csv", index=False,
                            lineterminator="\n")

    rows = []
    for name, d in (("public", t), ("tcm", u)):
        m = d[d.table == "model"]
        rows.append(dict(part=name, n_splits=len(m),
                         err_max=float(m.case_err.max()),
                         score_agree=float(
                             m.groupby("ds").score_agree.mean().mean())))
    pd.DataFrame(rows).to_csv(STATS / "weight_cases.csv", index=False,
                              lineterminator="\n")
    print(f"{len(s)} candidates, chosen {pick} "
          f"({s.loc[pick, 'agree']:.4f} on seeds 0-4); "
          f"{int(s['within_0.2_points'].sum())} within 0.2 points of the "
          f"best")
    w = pd.read_csv(STATS / "weight_tables.csv")
    print(w.pivot(index="table", columns="part", values="agree")
          .loc[REPORTED].round(4).to_string())


if __name__ == "__main__":
    main()
