# -*- coding: utf-8 -*-
"""RQ7: expert rating of weight directions on the TCM data set.

Three TCM clinicians rated 60 items of the form "syndrome | finding |
direction" on a five-point scale (1 clearly contradicts the pathomechanism, 5
fully consistent). The questionnaire showed neither weights nor the origin of
an item. The items were drawn from the weight table of an earlier version of
the model (data/tcm/piwei_syndrome/expert/source_weight_table.csv):

  target items      per syndrome the five largest positive and the three
                    largest negative weights, direction as given by that
                    model (40 items: 25 positive, 15 negative)
  flipped controls  per syndrome the positive weights ranked sixth and
                    seventh, presented with the opposite direction (10)
  low-weight        per syndrome two findings recorded in at least 10
  controls          cases whose absolute weights are among the lowest
                    30% of those findings, direction assigned at random
                    (10)

1. Ratings. Primary test, fixed in the rating protocol before the
   questionnaires were distributed: two-sided Mann-Whitney U on the item
   means over the three raters, target items against flipped controls, with
   Cliff's delta. The same test per rater, the comparison of target items
   with all 20 controls, the share of target items rated at least 4, and the
   pairwise quadratic-weighted kappa are supporting analyses and carry no
   multiplicity correction.
2. Directions in DASDE-Net, from outputs/tcm_weights/piwei_weight_table.csv
   (tcm_weights_case.py): number of target items whose direction is the same
   and of flipped controls that still show the opposite direction. A post
   hoc comparison over all 60 items sets the items whose shown direction
   agrees with the weight of DASDE-Net against the other items (Mann-Whitney U
   on the item means, Cliff's delta).
3. Coverage of the weights of DASDE-Net: the rules for the target items are
   applied to its weight table, and each weight found in this way is marked
   as rated in the same direction, rated in the opposite direction, or not
   rated. The same is done for the five largest absolute weights per
   syndrome, the rows of the weight table in the paper (part top5).

Inputs (data/tcm/piwei_syndrome/expert/)
  questionnaire.csv        the 60 items as sent to the raters
  item_key.csv             origin, weight and rank of every item in the
                           source table
  source_weight_table.csv  weight table of the earlier model version
  ratings_r1.csv ...       the returned ratings, rater code only

Outputs (outputs/stats/)
  expert_items.csv      item x rater scores, item means, source weight and
                        weight of DASDE-Net
  expert_groups.csv     rater x item group: n, mean, SD, shares
  expert_tests.csv      rater x comparison: U, p, Cliff's delta
  expert_kappa.csv      pairwise quadratic-weighted kappa
  expert_syndromes.csv  syndrome: mean of the target items
  expert_direction.csv  directions in DASDE-Net and the post hoc comparison
  expert_coverage.csv   coverage of the selected weights of DASDE-Net

Built-in checks: the rating files repeat the questionnaire row by row with
integer scores from 1 to 5; the key repeats the questionnaire; the weights of
the key agree with the source table; applying the rules to the source table
gives exactly the target items and the flipped controls.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import STATS, TCM_DATA, TCM_DS, TCM_WEIGHTS, ensure_dirs

EXPERT = TCM_DATA / TCM_DS / "expert"
RATERS = ["r1", "r2", "r3"]
# item origin in item_key.csv -> group code
ORIGIN = {"top正向": "positive", "top负向": "negative",
          "翻转对照": "flipped", "低权值对照": "low"}
GROUPS = {"target": ("positive", "negative"), "positive": ("positive",),
          "negative": ("negative",), "control": ("flipped", "low"),
          "flipped": ("flipped",), "low": ("low",)}
SUPPORT, OPPOSE = "支持该证", "不支持该证"
N_POS, N_NEG, N_FLIP = 5, 3, 2


def read(name):
    return pd.read_csv(EXPERT / name, encoding="utf-8-sig", dtype=str,
                       keep_default_na=False)


def weights_long(path, classes):
    """{(syndrome, row): weight} of a weight table without its reference
    rows, and the list of rows."""
    t = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    ref = (t["is_reference"] == 1 if "is_reference" in t
           else t["row"].str.contains("（无，参考）", regex=False)
           | t["row"].str.contains("(reference, weight 0)", regex=False))
    t = t[~ref].reset_index(drop=True)
    return {(c, r): float(w) for c in classes
            for r, w in zip(t["row"], t[f"weight_{c}"])}, t


def select(t, c):
    """The target items and flipped controls of syndrome c: positions of
    the five largest positive weights, the next two, and the three largest
    negative weights (ties keep the row order)."""
    w = t[f"weight_{c}"].to_numpy(dtype=float)
    up = np.argsort(-w, kind="stable")
    down = np.argsort(w, kind="stable")
    return ([i for i in up[:N_POS] if w[i] > 0],
            [i for i in up[N_POS:N_POS + N_FLIP] if w[i] > 0],
            [i for i in down[:N_NEG] if w[i] < 0])


def load():
    q = read("questionnaire.csv")
    key = read("item_key.csv")
    c_id, c_cls, c_feat, c_dir, c_score, _ = q.columns
    assert len(q) == len(key) == 60 and q[c_id].is_unique
    assert (q[[c_id, c_cls, c_feat, c_dir]].values
            == key[["条目号", "证型", "特征", "呈现方向"]].values).all()
    items = pd.DataFrame({
        "item": key["条目号"], "syndrome": key["证型"],
        "feature": key["特征"], "direction": key["呈现方向"],
        "origin": key["来源"].map(ORIGIN),
        "weight": key["权值"].astype(float)})
    assert items.origin.notna().all()
    for r in RATERS:
        t = read(f"ratings_{r}.csv")
        assert (t[[c_id, c_cls, c_feat, c_dir]].values
                == q[[c_id, c_cls, c_feat, c_dir]].values).all(), r
        assert set(t[c_score]) <= set("12345"), r
        items[r] = t[c_score].astype(int).values
    items["mean"] = items[RATERS].mean(axis=1)
    return items


def check_source(items, classes):
    """The key agrees with the source table and with the drawing rules."""
    src, t = weights_long(EXPERT / "source_weight_table.csv", classes)
    n = items.origin.value_counts().to_dict()
    assert n == {"positive": 25, "negative": 15, "flipped": 10, "low": 10}, n
    assert (items.groupby("syndrome").size() == 12).all()
    for r in items.itertuples():
        w = src[(r.syndrome, r.feature)]
        assert abs(w - r.weight) < 5e-5, (r.item, w, r.weight)
        model_dir = SUPPORT if w > 0 else OPPOSE
        if r.origin in ("positive", "negative"):
            assert r.direction == model_dir, r.item
            assert (r.origin == "positive") == (w > 0), r.item
        elif r.origin == "flipped":
            assert w > 0 and r.direction == OPPOSE, r.item
    for c in classes:
        pos, flip, neg = select(t, c)
        for group, idx in (("positive", pos), ("flipped", flip),
                           ("negative", neg)):
            got = set(items[(items.syndrome == c)
                            & (items.origin == group)].feature)
            assert got == set(t["row"].iloc[idx]), (c, group)


def agg(v):
    v = np.asarray(v, dtype=float)
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                agree=float((v >= 4).mean()), neutral=float((v == 3).mean()),
                contra=float((v <= 2).mean()))


def utest(a, b):
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return dict(u=float(u), p=float(p),
                delta=float(2 * u / (len(a) * len(b)) - 1), n_a=len(a),
                n_b=len(b))


def wkappa(a, b, k=5):
    """quadratic-weighted kappa of two raters on the k-point scale"""
    O = np.zeros((k, k))
    for i, j in zip(np.asarray(a) - 1, np.asarray(b) - 1):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)],
                 dtype=float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


def coverage(items, final, t, classes):
    """Which weights of DASDE-Net were rated, and in which direction."""
    rated = {(r.syndrome, r.feature): (r.item, r.direction, r.origin, r.mean)
             for r in items.itertuples()}
    rows = []
    for c in classes:
        pos, _, neg = select(t, c)
        w = t[f"weight_{c}"].to_numpy(dtype=float)
        top5 = list(np.argsort(-np.abs(w), kind="stable")[:5])
        for part, idx in (("rule", pos + neg), ("top5", top5)):
            for rank, i in enumerate(idx, start=1):
                row = t["row"].iloc[i]
                direction = SUPPORT if w[i] > 0 else OPPOSE
                item, shown, origin, mean = rated.get(
                    (c, row), ("", "", "", float("nan")))
                status = ("not rated" if not item else "same direction"
                          if shown == direction else "opposite direction")
                rows.append(dict(part=part, syndrome=c, rank=rank, row=row,
                                 n=int(t["n"].iloc[i]), weight=float(w[i]),
                                 direction=direction, status=status,
                                 item=item, origin=origin, mean=mean))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    items = load()
    classes = list(dict.fromkeys(items.syndrome))
    check_source(items, classes)
    final, t = weights_long(TCM_WEIGHTS / "piwei_weight_table.csv", classes)
    items["final_weight"] = [final[(r.syndrome, r.feature)]
                             for r in items.itertuples()]
    assert (items.final_weight != 0).all()
    items["direction_kept"] = ((items.final_weight > 0)
                               == (items.weight > 0)).astype(int)
    items.to_csv(STATS / "expert_items.csv", index=False,
                 lineterminator="\n")
    sel = {g: items.origin.isin(o) for g, o in GROUPS.items()}
    groups, tests = [], []
    for r in RATERS + ["mean"]:
        for g in GROUPS:
            groups.append(dict(rater=r, group=g, **agg(items.loc[sel[g], r])))
        for name, other in (("target_vs_flipped", "flipped"),
                            ("target_vs_control", "control")):
            tests.append(dict(rater=r, test=name,
                              **utest(items.loc[sel["target"], r],
                                      items.loc[sel[other], r])))
    pd.DataFrame(groups).to_csv(STATS / "expert_groups.csv", index=False,
                                lineterminator="\n")
    pd.DataFrame(tests).to_csv(STATS / "expert_tests.csv", index=False,
                               lineterminator="\n")
    kap = [dict(pair=f"{a}_{b}", kappa=wkappa(items[a], items[b]))
           for a, b in combinations(RATERS, 2)]
    kap.append(dict(pair="mean", kappa=float(np.mean([k["kappa"]
                                                      for k in kap]))))
    pd.DataFrame(kap).to_csv(STATS / "expert_kappa.csv", index=False,
                             lineterminator="\n")
    syn = []
    for c, sub in items[sel["target"]].groupby("syndrome", sort=False):
        syn.append(dict(syndrome=c, **agg(sub["mean"])))
    pd.DataFrame(syn).to_csv(STATS / "expert_syndromes.csv", index=False,
                             lineterminator="\n")

    # directions in DASDE-Net
    shown = items.direction == SUPPORT
    agree = shown == (items.final_weight > 0)
    a, b = items.loc[agree, "mean"], items.loc[~agree, "mean"]
    kept = {g: int(items.loc[sel[g], "direction_kept"].sum())
            for g in ("target", "flipped", "low")}
    pd.DataFrame([dict(
        target_kept=kept["target"], flipped_kept=kept["flipped"],
        low_kept=kept["low"],
        n_agree=len(a), mean_agree=float(a.mean()),
        n_disagree=len(b), mean_disagree=float(b.mean()),
        **{k: v for k, v in utest(a, b).items()
           if k in ("u", "p", "delta")})]).to_csv(
        STATS / "expert_direction.csv", index=False, lineterminator="\n")
    cov = coverage(items, final, t, classes)
    cov.to_csv(STATS / "expert_coverage.csv", index=False,
               lineterminator="\n")
    tt = pd.DataFrame(tests).set_index(["rater", "test"])
    gg = pd.DataFrame(groups).set_index(["rater", "group"])
    print(f"target items {gg.loc[('mean', 'target'), 'mean']:.2f}, "
          f"flipped controls {gg.loc[('mean', 'flipped'), 'mean']:.2f}, "
          f"p = {tt.loc[('mean', 'target_vs_flipped'), 'p']:.2g}; "
          f"mean kappa {kap[-1]['kappa']:.3f}")
    print(f"direction kept in DASDE-Net: {kept}; shown direction agrees "
          f"{len(a)} items {a.mean():.2f}, otherwise {len(b)} items "
          f"{b.mean():.2f}")
    print(cov.groupby(["part", "status"], sort=False).size().to_string())


if __name__ == "__main__":
    main()
