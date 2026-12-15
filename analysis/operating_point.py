# -*- coding: utf-8 -*-
"""Comparison at operating points chosen on inner folds (RQ5).

Every model with class probabilities, DASDE-Net and 19 baselines (SVM has
none), has its class-prior correction strength tau chosen on the inner folds
of each outer training fold (experiments/operating_point/op_select.py,
results/operating_point/). The rows of these files give the test metrics at
the chosen tau and, with the suffix _t0, at tau = 0.

  split / ds   DASDE-Net minus each baseline, both at their chosen tau:
               paired Wilcoxon on the 690 splits and on the 23 dataset means,
               Holm over the 19 comparisons of each metric (rare_f1 is the
               rarest-class F1, classes as in perclass.py)
  self         each model at its chosen tau minus the same model at tau = 0,
               split level, unadjusted
  tcm / tcm_t  the same comparison on the 30 TCM splits with the Wilcoxon
               test and with the corrected resampled t-test of
               robustness.py, Holm over 19
Average macro-F1 ranks of the 20 models are computed on the dataset means
(benchmark) and within each split (TCM), at the chosen tau and at tau = 0.
Reproduction: macro-F1 at tau = 0 against the main run (refitted
baselines, DASDE-Net) and against the run that stored the probabilities
(foundation models, see prior_correction.py).

In all files delta is DASDE-Net minus the baseline, except in
operating_point_self, where it is the tuned minus the untuned model.

Outputs: outputs/stats/operating_point.csv, operating_point_self.csv,
operating_point_ranks.csv, operating_point_tau.csv, operating_point_repro.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (BASELINES, FOUND, RESULTS, STATS, TCM_RESULTS, conflict,
                    ensure_dirs, holm, load_baseline, load_ours,
                    load_tcm_baseline, load_tcm_ours, paired_wilcoxon,
                    read_csv)
from robustness import corrected_t

OP_BASE = [a for a in BASELINES if a != "svm"]
MODELS = ["dasde_net"] + OP_BASE
MET = ["macro_f1", "gmean", "bal_acc", "rare_f1", "weighted_f1", "accuracy",
       "auroc", "auprc"]
IDX = ["dataset", "seed", "fold"]


def rare_index_bench():
    import perclass
    meta = perclass.load_meta()
    return {d: [i for i, v in m["bucket"].items() if v == "rare"][0]
            for d, m in meta.items()}


def load_op(arm, tcm=False):
    base = TCM_RESULTS if tcm else RESULTS
    df = read_csv(base / "operating_point" / f"{arm}.csv")
    assert len(df) == (30 if tcm else 690), (arm, len(df))
    if tcm:
        rare = None
        y = np.load(base.parent.parent / "data" / "tcm" / "piwei_syndrome"
                    / "raw.npz")["y"]
        rare = int(np.argmin(np.bincount(np.asarray(y).ravel())))
        ri = {d: rare for d in df.dataset.unique()}
    else:
        ri = RARE
    for suf in ("", "_t0"):
        df["rare_f1" + suf] = [float(str(s).split(";")[ri[d]])
                               for s, d in zip(df["pc_f1" + suf], df.dataset)]
    return df.set_index(IDX).sort_index()


def compare(ops, keys, level, metric_suffix=""):
    """DASDE-Net minus each baseline on the given keys; level split or ds."""
    out = []
    for m in MET:
        res = []
        for a in OP_BASE:
            x = ops["dasde_net"].loc[keys, m + metric_suffix].astype(float)
            b = ops[a].loc[keys, m + metric_suffix].astype(float)
            d = pd.DataFrame({"o": x, "b": b}).dropna()
            if level == "ds":
                d = d.groupby(level="dataset").mean()
            diff = (d.o - d.b).to_numpy()
            res.append(dict(level=level, metric=m, arm=a, n=len(d),
                            delta=float(diff.mean()),
                            p=paired_wilcoxon(d.o.to_numpy(), d.b.to_numpy()),
                            wins=int((diff > 0).sum()),
                            losses=int((diff < 0).sum()),
                            conflict=conflict(diff)))
        for r, h in zip(res, holm([r["p"] for r in res])):
            r["holm_p"] = float(h)
            r["sig"] = ("tie" if h >= 0.05 or r["conflict"]
                        else ("higher" if r["delta"] > 0 else "lower"))
        out += res
    return out


def ranks(ops, col_suffix, tcm=False):
    if tcm:
        tab = pd.DataFrame({a: ops[a]["macro_f1" + col_suffix].astype(float)
                            for a in MODELS})
    else:
        tab = pd.DataFrame({a: ops[a]["macro_f1" + col_suffix].astype(float)
                            .groupby(level="dataset").mean()
                            for a in MODELS})
    r = tab.rank(axis=1, ascending=False).mean().sort_values()
    return pd.DataFrame(dict(model=r.index, avg_rank=r.to_numpy(),
                             position=np.arange(1, len(r) + 1),
                             mean_macro_f1=[float(tab[m].mean())
                                            for m in r.index]))


def main():
    global RARE
    ensure_dirs()
    RARE = rare_index_bench()
    rows, self_rows, rank_rows, tau_rows, rep_rows = [], [], [], [], []
    for scope, tcm in (("bench", False), ("tcm", True)):
        ops = {a: load_op(a, tcm) for a in MODELS}
        keys = ops["dasde_net"].index
        for a in MODELS:
            assert ops[a].index.equals(keys), a
        if not tcm:
            rows += compare(ops, keys, "split")
            rows += compare(ops, keys, "ds")
        else:
            for r in compare(ops, keys, "split"):
                r["level"] = "tcm"
                rows.append(r)
            for m in MET:
                res = []
                for a in OP_BASE:
                    d = (ops["dasde_net"][m].astype(float)
                         - ops[a][m].astype(float)).to_numpy()
                    t, p = corrected_t(d, 0.5)
                    res.append(dict(level="tcm_t", metric=m, arm=a, n=len(d),
                                    delta=float(d.mean()), t=t, p=p))
                for r, h in zip(res, holm([r["p"] for r in res])):
                    r["holm_p"] = float(h)
                    r["sig"] = ("tie" if h >= 0.05 else
                                ("higher" if r["delta"] > 0 else "lower"))
                rows += res
        for a in MODELS:
            for m in MET:
                x = ops[a][m].astype(float)
                y0 = ops[a][m + "_t0"].astype(float)
                d = pd.DataFrame({"x": x, "y": y0}).dropna()
                self_rows.append(dict(scope=scope, arm=a, metric=m,
                                      delta=float((d.x - d.y).mean()),
                                      p=paired_wilcoxon(d.x.to_numpy(),
                                                        d.y.to_numpy())))
            tau = ops[a]["tau"].to_numpy(dtype=float)
            tau_rows.append(dict(scope=scope, arm=a,
                                 median=float(np.median(tau)),
                                 mean=float(tau.mean()),
                                 share_pos=float((tau > 0).mean()),
                                 share_zero=float((tau == 0).mean()),
                                 share_neg=float((tau < 0).mean())))
        for setting, suf in (("tuned", ""), ("t0", "_t0")):
            r = ranks(ops, suf, tcm)
            r.insert(0, "setting", setting)
            r.insert(0, "scope", scope)
            rank_rows.append(r)
        # reproduction of the untuned runs
        for a in MODELS:
            x = ops[a]["macro_f1_t0"].astype(float)
            if a == "dasde_net":
                ref = (load_tcm_ours() if tcm else load_ours())
                ref = ref["f1_fin"]
                if not tcm:
                    ref.index = ref.index.set_names(IDX)
                ref_name = "main"
            elif a in ("tabpfn3", "tabicl", "tabdpt"):
                base = TCM_RESULTS if tcm else RESULTS
                ref = read_csv(base / "prior_correction" / f"{a}_rerun.csv")
                ref = ref.set_index(["seed", "fold"] if tcm else IDX)
                ref = ref["macro_f1"]
                ref_name = "rerun"
            else:
                ref = (load_tcm_baseline(a) if tcm
                       else load_baseline(a))["macro_f1"]
                ref_name = "main"
            if tcm:
                x = x.droplevel("dataset")
            ref = ref.astype(float).reindex(x.index)
            same = np.isclose(x.to_numpy(), ref.to_numpy(), rtol=0,
                              atol=1e-12)
            rep_rows.append(dict(scope=scope, arm=a, reference=ref_name,
                                 n=len(x), n_same=int(same.sum()),
                                 mean_abs=float(np.abs(x - ref).mean())))
    pd.DataFrame(rows).to_csv(STATS / "operating_point.csv", index=False,
                              lineterminator="\n")
    pd.DataFrame(self_rows).to_csv(STATS / "operating_point_self.csv",
                                   index=False, lineterminator="\n")
    pd.concat(rank_rows).to_csv(STATS / "operating_point_ranks.csv",
                                index=False, lineterminator="\n")
    pd.DataFrame(tau_rows).to_csv(STATS / "operating_point_tau.csv",
                                  index=False, lineterminator="\n")
    pd.DataFrame(rep_rows).to_csv(STATS / "operating_point_repro.csv",
                                  index=False, lineterminator="\n")
    res = pd.DataFrame(rows)
    for lev in ("split", "ds", "tcm", "tcm_t"):
        for m in ("macro_f1", "gmean", "bal_acc"):
            s = res[(res.level == lev) & (res.metric == m)]
            print(f"{lev:6s} {m:9s} higher {int((s.sig == 'higher').sum()):2d}"
                  f" lower {int((s.sig == 'lower').sum()):2d}")
    rk = pd.concat(rank_rows)
    for scope in ("bench", "tcm"):
        s = rk[(rk.scope == scope) & (rk.setting == "tuned")]
        print(scope, "tuned ranks:", list(zip(s.model.head(5),
                                               s.avg_rank.round(2).head(5))))


RARE = {}

if __name__ == "__main__":
    main()
