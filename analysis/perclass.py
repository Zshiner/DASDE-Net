# -*- coding: utf-8 -*-
"""RQ2 and RQ3 class-specific scores.

Class buckets follow the class supports of the complete data set: rare = the
class with the smallest support (the first of them in sorted label order if
several share the minimum), major = the class with the largest support (the
last of them), mid = all other classes (multiclass only). Each split is first
averaged within a bucket, then paired across models.

1. Rarest-class F1 of DASDE-Net against the 20 baselines. The baseline files
   store class-wise F1 with four decimals (column ``pc_f1``, classes in
   sorted label order); DASDE-Net is computed from its class counts and
   rounded to the same four decimals. Paired Wilcoxon with Holm correction
   over the 20 comparisons.
2. Bucket recall and rarest-class F1 of the ablation variants against
   DASDE-Net (both from the class counts, unrounded), paired Wilcoxon,
   unadjusted.

Built-in checks: for CatBoost on ilpd the ``pc_f1`` column is recomputed from
stored predictions (results/preds/catboost_ilpd.npz) to confirm the class
order of that column, and the class counts of DASDE-Net are recomputed from
its stored predictions (results/preds/dasde_net.npz).

Outputs: outputs/stats/perclass_rare_f1.csv, perclass_bucket_recall.csv,
perclass_rare_f1_ablation.csv. In all three files delta is DASDE-Net minus
the other model; the ablation tables of the paper show the opposite sign
(variant minus DASDE-Net).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (ABL_ARMS, BASELINES, DATA, RESULTS, STATS, class_scores,
                    conflict, ensure_dirs, holm, load_ours_k, load_preds, load_variant,
                    paired_wilcoxon, read_csv)


def load_meta():
    meta = {}
    for d in sorted(p.name for p in DATA.iterdir() if p.is_dir()):
        y = np.asarray(np.load(DATA / d / "raw.npz")["y"]).ravel()
        cls, cnt = np.unique(y, return_counts=True)
        order = np.argsort(cnt, kind="stable")
        bucket = {}
        for i, ci in enumerate(order):
            if i == 0:
                bucket[ci] = "rare"
            elif i == len(cls) - 1:
                bucket[ci] = "major"
            else:
                bucket[ci] = "mid"
        meta[d] = dict(y=y, cls=cls, bucket=bucket,
                       tie_min=int((cnt == cnt.min()).sum()),
                       tie_max=int((cnt == cnt.max()).sum()))
    return meta


def bucket_table(df, meta):
    """Bucket recall and F1 of one result table (index ds, k)."""
    rows = []
    for r in df.reset_index().itertuples(index=False):
        rec, f1 = class_scores(r)
        row = dict(ds=r.ds, k=r.k)
        for b in ("rare", "mid", "major"):
            idx = [i for i, v in meta[r.ds]["bucket"].items() if v == b]
            if idx:
                row[f"{b}_rec"] = float(np.mean(rec[idx]))
                row[f"{b}_f1"] = float(np.mean(f1[idx]))
                row[f"{b}_f1_r4"] = float(np.mean(
                    [float(f"{v:.4f}") for v in f1[idx]]))
        rows.append(row)
    return pd.DataFrame(rows).set_index(["ds", "k"]).sort_index()


def check_orders(meta, ours):
    # pc_f1 class order of the baselines (CatBoost on ilpd, 6 splits)
    from sklearn.metrics import f1_score
    ds0 = "ilpd"
    cbp = load_preds("catboost_ilpd")
    cb = read_csv(RESULTS / "main" / "baselines" / "catboost.csv")
    cb = cb[cb.dataset == ds0]
    dmax = 0.0
    for k in sorted(k for _, k in cbp)[:6]:
        z = cbp[(ds0, k)]
        yt = meta[ds0]["y"][z["te"]]
        got = f1_score(yt, np.asarray(z["pred"]), average=None,
                       labels=list(meta[ds0]["cls"]), zero_division=0)
        r = cb[(cb.seed == k // 3) & (cb.fold == k % 3)].iloc[0]
        ref = [float(v) for v in str(r.pc_f1).split(";")]
        dmax = max(dmax, max(abs(a - b) for a, b in zip(got, ref)))
    assert dmax <= 5e-5, "pc_f1 class order assumption failed"
    # class counts of DASDE-Net against its stored predictions
    P = load_preds("dasde_net")
    assert len(P) == 690
    for (ds, k), z in P.items():
        yt = meta[ds]["y"][z["te"]]
        pred, cls = np.asarray(z["pred"]), meta[ds]["cls"]
        assert np.array_equal(z["classes"], cls)
        assert np.array_equal(cls[z["proba"].argmax(1)], pred)
        r = ours.loc[(ds, k)]
        for col, v in (("pc_n", [(yt == c).sum() for c in cls]),
                       ("pc_tp", [((yt == c) & (pred == c)).sum()
                                  for c in cls]),
                       ("pc_pred", [(pred == c).sum() for c in cls])):
            assert r[col] == ";".join(str(int(x)) for x in v), (ds, k, col)
    print(f"class-order check (CatBoost on ilpd, 6 splits): max difference "
          f"{dmax:.1e}; class counts of DASDE-Net equal its stored "
          f"predictions on {len(P)} splits")


def main():
    ensure_dirs()
    meta = load_meta()
    ours = load_ours_k()
    check_orders(meta, ours)
    mine = bucket_table(ours, meta)

    res1 = {}
    for g in BASELINES:
        df = read_csv(RESULTS / "main" / "baselines" / f"{g}.csv")
        val = {}
        for r in df.itertuples():
            vals = [float(v) for v in str(r.pc_f1).split(";")]
            assert len(vals) == len(meta[r.dataset]["cls"])
            rare = [i for i, v in meta[r.dataset]["bucket"].items()
                    if v == "rare"][0]
            val[(r.dataset, int(r.seed) * 3 + int(r.fold))] = vals[rare]
        b = pd.Series(val).loc[list(mine.index)].to_numpy()
        a = mine["rare_f1_r4"].to_numpy()
        assert not conflict(a - b), g
        res1[g] = (float((a - b).mean()), paired_wilcoxon(a, b), len(a),
                   float(b.mean()))
    hp = holm([res1[g][1] for g in BASELINES])
    pd.DataFrame([dict(arm=g, delta=res1[g][0], p=res1[g][1],
                       holm_p=float(h), n=res1[g][2], mean_arm=res1[g][3],
                       mean_ours=float(mine["rare_f1_r4"].mean()))
                  for g, h in zip(BASELINES, hp)]
                 ).to_csv(STATS / "perclass_rare_f1.csv", index=False,
                          lineterminator="\n")
    win = sum(1 for g, h in zip(BASELINES, hp) if h < 0.05 and res1[g][0] > 0)
    print(f"rarest-class F1: DASDE-Net significantly higher than "
          f"{win}/{len(BASELINES)} baselines")

    rows2, rows3 = [], []
    for arm in ABL_ARMS:
        tab = bucket_table(load_variant("ablation", arm), meta)

        def paired(col):
            a = mine[col].dropna()
            b = tab[col].dropna()
            common = a.index.intersection(b.index)
            x, z = a.loc[common].to_numpy(), b.loc[common].to_numpy()
            assert not conflict(x - z), (arm, col)
            return dict(delta=float((x - z).mean()), p=paired_wilcoxon(x, z),
                        n=len(common))
        for b in ("rare", "mid", "major"):
            rows2.append(dict(arm=arm, bucket=b, **paired(f"{b}_rec")))
        rows3.append(dict(arm=arm, **paired("rare_f1")))
    pd.DataFrame(rows2).to_csv(STATS / "perclass_bucket_recall.csv",
                               index=False, lineterminator="\n")
    pd.DataFrame(rows3).to_csv(STATS / "perclass_rare_f1_ablation.csv",
                               index=False, lineterminator="\n")
    ties = {d: (m["tie_min"], m["tie_max"]) for d, m in meta.items()
            if m["tie_min"] > 1 or m["tie_max"] > 1}
    print("data sets with tied smallest or largest class support "
          "(number of tied classes):", ties or "none")


if __name__ == "__main__":
    main()
