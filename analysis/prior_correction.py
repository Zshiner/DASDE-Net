# -*- coding: utf-8 -*-
"""Foundation models with a post-hoc class-prior correction (RQ5).

The class probabilities of every foundation model are divided by the class
frequencies of the training fold (experiments/prior_correction/
prior_correct.py, results/prior_correction/). The uncorrected reference is the
same probabilities without the correction, from the run that stored them:
results/prior_correction/<arm>_rerun.csv for TabPFN-3 and TabICLv2,
tabdpt_single.csv for TabDPT v1.2 (single-pass probabilities, as the
corrected labels), and the main-run files of TabPFN-3.5 and Kumo-Tabular,
which come from that run.
  pc-raw    corrected - uncorrected, split level (unadjusted p)
  ours-pc   DASDE-Net - corrected model, split level, Holm correction over
            the five models of each metric
  ours-pc-ds  the same on the dataset means (23 data sets), Holm over the five
  conflict  significant signed-rank test whose direction differs from the
            mean (common.conflict)
  rerun-main  share of the 690 splits with the same macro-F1 as the main run
            (TabPFN-3, TabICLv2, TabDPT v1.2; for TabDPT the eight-pass labels
            of both runs) and the mean absolute difference

Outputs: outputs/stats/prior_correction.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (OURS_COL, RESULTS, STATS, conflict, ensure_dirs,
                    holm, load_baseline, load_ours, paired_wilcoxon,
                    read_csv)

ARMS = ["tabpfn3", "tabicl", "tabdpt", "tabpfn35", "kumo"]
RERUN = ["tabpfn3", "tabicl", "tabdpt"]
MET = ["macro_f1", "gmean", "bal_acc", "weighted_f1", "accuracy", "auroc",
       "auprc"]
IDX = ["dataset", "seed", "fold"]


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def load_pc(arm):
    df = read_csv(RESULTS / "prior_correction" / f"{arm}.csv")
    assert len(df) == 690, (arm, len(df))
    return df.set_index(IDX).sort_index()


def load_rerun(arm):
    df = read_csv(RESULTS / "prior_correction" / f"{arm}_rerun.csv")
    return df.set_index(IDX).sort_index()


def load_raw(arm):
    if arm == "tabdpt":
        df = read_csv(RESULTS / "prior_correction" / "tabdpt_single.csv")
        return df.set_index(IDX).sort_index()
    if arm in RERUN:
        return load_rerun(arm)
    return load_baseline(arm)


def main():
    ensure_dirs()
    rows = []
    ours = load_ours(index=("ds", "seed", "fold"))
    ours.index = ours.index.set_names(IDX)
    pc = {a: load_pc(a) for a in ARMS}
    for a in ARMS:
        raw = load_raw(a)
        assert raw.index.equals(pc[a].index)
        for m in MET:
            x, y = _num(pc[a], m), _num(raw, m)
            ok = ~np.isnan(x) & ~np.isnan(y)
            rows.append(dict(line="pc-raw", arm=a, metric=m,
                             delta=float((x[ok] - y[ok]).mean()),
                             p=paired_wilcoxon(x[ok], y[ok]),
                             p_holm=np.nan, n=int(ok.sum()),
                             conflict=conflict(x[ok] - y[ok])))
    for line, by_ds in (("ours-pc", False), ("ours-pc-ds", True)):
        for m in MET:
            res = []
            for a in ARMS:
                d = pd.DataFrame({
                    "o": ours.loc[pc[a].index, OURS_COL[m]].to_numpy(
                        dtype=float),
                    "b": _num(pc[a], m)}, index=pc[a].index).dropna()
                if by_ds:
                    d = d.groupby(level="dataset").mean()
                res.append((float((d.o - d.b).mean()),
                            paired_wilcoxon(d.o.to_numpy(), d.b.to_numpy()),
                            len(d), int((d.o > d.b).sum()),
                            int((d.o < d.b).sum()),
                            conflict((d.o - d.b).to_numpy())))
            for a, (dl, p, n, w, l, c), h in zip(
                    ARMS, res, holm([r[1] for r in res])):
                rows.append(dict(line=line, arm=a, metric=m, delta=dl, p=p,
                                 p_holm=float(h), n=n, wins=w, losses=l,
                                 conflict=c))
    for a in RERUN:
        r, mrun = load_rerun(a), load_baseline(a)
        x = _num(r, "macro_f1")
        y = _num(mrun.loc[r.index], "macro_f1")
        rows.append(dict(line="rerun-main", arm=a, metric="macro_f1",
                         delta=float(np.abs(x - y).mean()),
                         p=np.nan, p_holm=np.nan,
                         n=int(np.isclose(x, y, rtol=0, atol=1e-12).sum())))
    pd.DataFrame(rows).to_csv(STATS / "prior_correction.csv", index=False,
                              lineterminator="\n")
    print("prior-correction statistics written")


if __name__ == "__main__":
    main()
