# -*- coding: utf-8 -*-
"""Sensitivity of the significance statements to the test and to the datasets.

1. TCM data set with a test for overlapping training sets. The 30 splits of
   the TCM data set share observations, so the paired Wilcoxon tests of
   tcm.py are repeated with the corrected resampled t-test of Nadeau and
   Bengio (2003) in the repeated cross-validation form of Bouckaert and Frank
   (2004): t = mean(d) / sqrt((1/J + n_te/n_tr) * var(d)), J = 30 splits,
   var with ddof = 1, n_te/n_tr the mean ratio of test to training size over
   the splits, two-sided p from the t distribution with J - 1 degrees of
   freedom, Holm correction over the 20 comparisons of each metric. Metrics:
   the seven metrics of tcm_main.csv and rarest-class F1 (values of
   tcm_rare_f1.csv).
2. Rarest-class F1 at the dataset level: the values of perclass.py averaged
   within each of the 23 data sets, paired Wilcoxon and Holm correction over
   the 20 comparisons, as for the dataset-level columns of main_table.py.
3. The five NASA software-defect data sets (kc1, kc2, pc1, pc3, pc4) are
   described by the same families of static code metrics. The dataset-level
   comparisons of main_table.py (macro-F1 and G-mean) and the 21-model
   macro-F1 average ranks are repeated without them (18 data sets), and the
   ranks are also computed with each single data set left out.
4. Stratum means without their largest contributor: for every row of
   strata.csv, the mean difference over the other data sets of the stratum.
5. Counts behind the TCM weight table: cases by recorded age, the
   cases with the index-finger venule findings (a sign examined in young
   children) by syndrome and age, and the number of the 25 tabulated findings
   recorded in at most 25 cases.

In all files delta is DASDE-Net minus the baseline.

Outputs: outputs/stats/tcm_corrected.csv, perclass_rare_f1_ds.csv,
nasa_excluded.csv, nasa_excluded_ranks.csv, lodo_ranks.csv,
strata_without_top.csv, tcm_counts.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats as st

from common import (BASELINES, DATA, METRICS, OURS_COL, STATS, TCM_DATA,
                    TCM_DS, conflict, ensure_dirs, holm, load_baseline,
                    load_ours, load_ours_k, load_tcm_baseline,
                    load_tcm_ours, paired_wilcoxon, read_csv)

NASA = ["kc1", "kc2", "pc1", "pc3", "pc4"]


def corrected_t(d, ratio):
    """Two-sided p of the corrected resampled t-test on the differences d."""
    d = np.asarray(d, dtype=float)
    J = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return (0.0, 1.0) if d.mean() == 0 else (np.inf, 0.0)
    t = d.mean() / np.sqrt((1.0 / J + ratio) * v)
    return float(t), float(2 * st.t.sf(abs(t), J - 1))


def tcm_rare(keys):
    """Rarest-class F1 on the TCM splits as in tcm.py: DASDE-Net from its
    stored predictions rounded to four decimals, baselines from pc_f1."""
    from sklearn.metrics import f1_score
    y = np.asarray(np.load(TCM_DATA / TCM_DS / "raw.npz")["y"]).ravel()
    cls, cnt = np.unique(y, return_counts=True)
    rare = int(np.argmin(cnt))
    z = np.load(TCM_DATA.parent.parent / "results" / "tcm" / "preds"
                / "dasde_net.npz", allow_pickle=False)
    meta = np.load(TCM_DATA / TCM_DS / "folds.npz")["meta"]
    ours = {}
    for key in z.files:
        ds, k, field = key.split("__")
        if field != "pred":
            continue
        k = int(k[1:])
        te = z[f"{ds}__k{k}__te"]
        f1 = f1_score(y[te], z[key], average=None, labels=list(cls),
                      zero_division=0)
        ours[(int(meta[k][0]), int(meta[k][1]))] = float(f"{f1[rare]:.4f}")
    a = np.array([ours[k] for k in keys])
    base = {}
    for g in BASELINES:
        pc = load_tcm_baseline(g).loc[keys, "pc_f1"].astype(str)
        base[g] = np.array([float(s.split(";")[rare]) for s in pc])
    return a, base


def tcm_corrected():
    fz = np.load(TCM_DATA / TCM_DS / "folds.npz")
    J = len(fz["meta"])
    ratio = float(np.mean([len(fz[f"test_{k}"]) / len(fz[f"train_{k}"])
                           for k in range(J)]))
    ours = load_tcm_ours()
    keys = list(ours.index)
    rare_ours, rare_base = tcm_rare(keys)
    rows = []
    for met in METRICS + ["rare_f1"]:
        res = []
        for g in BASELINES:
            if met == "rare_f1":
                x, b = rare_ours, rare_base[g]
            else:
                x = ours[OURS_COL[met]].to_numpy(dtype=float)
                b = load_tcm_baseline(g).loc[keys, met].astype(float)
                b = b.to_numpy()
            d = x - b
            t, p = corrected_t(d, ratio)
            res.append(dict(metric=met, arm=g, n=len(d),
                            delta=float(d.mean()), t=t, p=p,
                            p_wilcoxon=paired_wilcoxon(x, b)))
        for r, h in zip(res, holm([r["p"] for r in res])):
            r["holm_p"] = float(h)
            r["sig"] = ("tie" if h >= 0.05
                        else ("higher" if r["delta"] > 0 else "lower"))
        rows += res
    out = pd.DataFrame(rows)
    out["ratio"] = ratio
    out.to_csv(STATS / "tcm_corrected.csv", index=False, lineterminator="\n")
    sub = out[out.metric == "macro_f1"]
    print(f"TCM corrected t (n_te/n_tr={ratio:.4f}), macro-F1: DASDE-Net "
          f"higher {int((sub.sig == 'higher').sum())}, "
          f"lower {int((sub.sig == 'lower').sum())}")
    sub = out[out.metric == "rare_f1"]
    print(f"  rarest-class F1: higher {int((sub.sig == 'higher').sum())}, "
          f"lower {int((sub.sig == 'lower').sum())}")


def rare_ds():
    import perclass
    meta = perclass.load_meta()
    mine = perclass.bucket_table(load_ours_k(), meta)["rare_f1_r4"]
    om = mine.groupby(level=0).mean()
    res = []
    for g in BASELINES:
        df = read_csv(DATA.parent.parent / "results" / "main" / "baselines"
                      / f"{g}.csv")
        val = {}
        for r in df.itertuples():
            rare = [i for i, v in meta[r.dataset]["bucket"].items()
                    if v == "rare"][0]
            val[(r.dataset, int(r.seed) * 3 + int(r.fold))] = float(
                str(r.pc_f1).split(";")[rare])
        b = pd.Series(val).loc[list(mine.index)]
        bm = b.groupby(level=0).mean().reindex(om.index)
        d = (om - bm).to_numpy()
        assert not conflict(d), g
        res.append(dict(arm=g, n=len(d), delta=float(d.mean()),
                        p=paired_wilcoxon(om.to_numpy(), bm.to_numpy()),
                        wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    for r, h in zip(res, holm([r["p"] for r in res])):
        r["holm_p"] = float(h)
        r["sig"] = ("tie" if h >= 0.05
                    else ("higher" if r["delta"] > 0 else "lower"))
    out = pd.DataFrame(res)
    out.to_csv(STATS / "perclass_rare_f1_ds.csv", index=False,
               lineterminator="\n")
    print(f"rarest-class F1, dataset level: DASDE-Net higher than "
          f"{int((out.sig == 'higher').sum())}, lower than "
          f"{int((out.sig == 'lower').sum())} of {len(out)}")


def per_dataset(ours, arms, met):
    tab = {g: arms[g][met].astype(float).groupby(level=0).mean()
           for g in BASELINES}
    tab["OURS"] = ours[OURS_COL[met]].astype(float).groupby(level=0).mean()
    return pd.DataFrame(tab)


def nasa():
    ours = load_ours()
    arms = {g: load_baseline(g) for g in BASELINES}
    rows = []
    for met in ("macro_f1", "gmean"):
        tab = per_dataset(ours, arms, met)
        keep = tab.drop(index=NASA)
        res = []
        for g in BASELINES:
            d = (keep["OURS"] - keep[g]).to_numpy()
            assert not conflict(d), (met, g)
            res.append(dict(metric=met, arm=g, n=len(d),
                            delta=float(d.mean()),
                            p=paired_wilcoxon(keep["OURS"].to_numpy(),
                                              keep[g].to_numpy()),
                            wins=int((d > 0).sum()),
                            losses=int((d < 0).sum()),
                            delta_nasa=float((tab.loc[NASA, "OURS"]
                                              - tab.loc[NASA, g]).mean())))
        for r, h in zip(res, holm([r["p"] for r in res])):
            r["holm_p"] = float(h)
            r["sig"] = ("tie" if h >= 0.05
                        else ("higher" if r["delta"] > 0 else "lower"))
        rows += res
    pd.DataFrame(rows).to_csv(STATS / "nasa_excluded.csv", index=False,
                              lineterminator="\n")
    tab = per_dataset(ours, arms, "macro_f1")
    rank = (tab.drop(index=NASA).rank(axis=1, ascending=False).mean()
            .sort_values())
    pd.DataFrame(dict(model=rank.index, avg_rank=rank.to_numpy(),
                      position=np.arange(1, len(rank) + 1))).to_csv(
        STATS / "nasa_excluded_ranks.csv", index=False, lineterminator="\n")
    lodo = []
    for ds in tab.index:
        r = tab.drop(index=ds).rank(axis=1, ascending=False).mean()
        order = list(r.sort_values().index)
        lodo.append(dict(left_out=ds, ours_rank=float(r["OURS"]),
                         ours_position=order.index("OURS") + 1,
                         first=order[0], kumo_rank=float(r["kumo"])))
    lodo = pd.DataFrame(lodo)
    lodo.to_csv(STATS / "lodo_ranks.csv", index=False, lineterminator="\n")
    sub = pd.DataFrame(rows)
    sub = sub[sub.metric == "macro_f1"]
    print(f"without NASA: macro-F1 DASDE-Net higher than "
          f"{int((sub.sig == 'higher').sum())}, lower than "
          f"{int((sub.sig == 'lower').sum())}; position "
          f"{list(rank.index).index('OURS') + 1} of {len(rank)}; leave one "
          f"out: position {lodo.ours_position.min()}-"
          f"{lodo.ours_position.max()}")


def strata_without_top():
    s = read_csv(STATS / "strata.csv")
    s["delta_without_top"] = ((s.delta * s.n_sets - s.top_ds_delta)
                              / (s.n_sets - 1))
    s.to_csv(STATS / "strata_without_top.csv", index=False,
             lineterminator="\n")


def tcm_counts():
    d = TCM_DATA / TCM_DS
    fn = json.loads((d / "feature_names.json").read_text(encoding="utf-8"))
    z = np.load(d / "raw.npz")
    X, y = z["X"], np.asarray(z["y"]).ravel()
    age = X[:, fn.index("年龄")]
    out = dict(n=int(len(y)), age_not_recorded=int((age < 0).sum()),
               age_below_14=int(((age >= 0) & (age < 14)).sum()),
               age_at_most_6=int(((age >= 0) & (age <= 6)).sum()))
    for name, key in (("症状：指纹颜色浅", "venule_pale"),
                      ("症状：指纹颜色紫", "venule_purple")):
        m = X[:, fn.index(name)] > 0
        a = age[m]
        out[key] = dict(n=int(m.sum()),
                        by_class=[int(v) for v in np.bincount(y[m],
                                                              minlength=5)],
                        age_recorded=int((a >= 0).sum()),
                        age_not_recorded=int((a < 0).sum()),
                        age_min=float(a[a >= 0].min()),
                        age_max=float(a[a >= 0].max()))
    top = pd.read_csv(STATS.parent / "tcm_weights" / "piwei_top_weights.csv",
                      encoding="utf-8-sig")
    top = top[top["rank"] <= 5]           # the five per syndrome of the table
    assert len(top) == 25
    out["top25_n_at_most_25"] = int((top.n <= 25).sum())
    out["top25_n_min"] = int(top.n.min())
    (STATS / "tcm_counts.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("TCM counts:", out)


def main():
    ensure_dirs()
    tcm_corrected()
    rare_ds()
    nasa()
    strata_without_top()
    tcm_counts()


if __name__ == "__main__":
    main()
