# -*- coding: utf-8 -*-
"""Recorded per-split times, prediction time and delivered parameter count.

DASDE-Net: results/efficiency/dasde_net_timing_69.csv, wall clock of the
complete procedure (ten networks, each with three teachers and one student) in
a single-threaded process on the 69 splits of seed 0 (23 data sets x 3 folds),
plus the prediction time on the whole test fold and the number of parameters
of the delivered model. Baselines: the
``sec`` column of their per-split results (wall clock of one split including
the 200-trial search in a single-threaded process, 0.1 s resolution;
NaiveBayes and EBM fit once). The exceptions are the 24 CatBoost splits of
soybean, run with 3 processes of 8 threads
(``baselines/catboost_parallel.py``): their ``sec`` is the CPU time of all
threads, listed with the wall time in results/efficiency/catboost_threads.csv.
The tabular foundation models ran on GPUs; their ``sec`` covers context
fitting and prediction with the released checkpoints. TabPack, also on a GPU,
trains its ensemble of MLPs within ``sec``. TabPack, TabPFN-3.5 and
Kumo-Tabular were timed in a separate run on the 69 splits
of seed 0 with one process per GPU (results/efficiency/new_baselines_timing/),
because their main run shared three GPUs among 36 processes; for them n_all
and the *_all columns refer to these 69 splits.

All models are summarised on the same 69 splits, those on which DASDE-Net was
timed (columns n, sec_med, sec_mean, sec_p90, sec_max), and
``n_ours_faster`` counts the splits on which DASDE-Net took less time than the
model. The baseline statistics over all 690 splits are kept in the columns
n_all, sec_med_all and sec_mean_all.

Outputs: outputs/stats/efficiency.csv, outputs/stats/efficiency_summary.csv
"""
from __future__ import annotations

import pandas as pd

from common import BASELINES, FOUND, RESULTS, STATS, ensure_dirs, read_csv

KEY = ["dataset", "seed", "fold"]
RETIMED = ["tabpack", "tabpfn35", "kumo"]


def summary(s):
    return dict(n=len(s), sec_med=float(s.median()), sec_mean=float(s.mean()),
                sec_p90=float(s.quantile(0.9)), sec_max=float(s.max()))


def main():
    ensure_dirs()
    ours = read_csv(RESULTS / "efficiency" / "dasde_net_timing_69.csv")
    ours = ours.rename(columns={"ds": "dataset"})
    ours["seed"] = ours.k // 3            # k = 3 * seed + fold
    ours["fold"] = ours.k % 3
    assert not ours.duplicated(KEY).any()
    rows = [dict(arm="dasde_net", hardware="single CPU core",
                 **summary(ours.fit_sec), n_all=len(ours),
                 sec_med_all=float(ours.fit_sec.median()),
                 sec_mean_all=float(ours.fit_sec.mean()), n_ours_faster="")]
    # CatBoost splits run with several threads: sec must be their CPU time
    mt = read_csv(RESULTS / "efficiency" / "catboost_threads.csv")
    cb = read_csv(RESULTS / "main" / "baselines" / "catboost.csv")
    j = mt.merge(cb, on=KEY, validate="1:1")
    assert len(j) == len(mt) and (j.cpu_sec == j.sec).all()
    assert mt.processes.nunique() == 1 and mt.threads.nunique() == 1
    for g in BASELINES:
        # the main run of TabPack, TabPFN-3.5 and Kumo-Tabular shared three
        # GPUs among 36 processes; their times come from the separate timing
        # run on the 69 timed splits, one process per GPU
        if g in RETIMED:
            df = read_csv(RESULTS / "efficiency" / "new_baselines_timing"
                          / f"{g}.csv")
        else:
            df = read_csv(RESULTS / "main" / "baselines" / f"{g}.csv")
        df["sec"] = pd.to_numeric(df["sec"], errors="coerce")
        assert df.sec.notna().all(), g
        m = ours[KEY + ["fit_sec"]].merge(df[KEY + ["sec"]], on=KEY,
                                          validate="1:1")
        assert len(m) == len(ours), g
        hw = ("GPU" if g in FOUND or g == "tabpack" else
              "single CPU core, threaded splits"
              if g == "catboost" else "single CPU core")
        rows.append(dict(arm=g, hardware=hw, **summary(m.sec),
                         n_all=len(df), sec_med_all=float(df.sec.median()),
                         sec_mean_all=float(df.sec.mean()),
                         n_ours_faster=int((m.fit_sec < m.sec).sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(STATS / "efficiency.csv", index=False, lineterminator="\n")
    mt_timed = mt.merge(ours[KEY], on=KEY)
    summ = dict(
        catboost_mt_n=len(mt),
        catboost_mt_n_timed=len(mt_timed),
        catboost_mt_processes=int(mt.processes.iloc[0]),
        catboost_mt_threads=int(mt.threads.iloc[0]),
        infer_ms_median=float(ours.pred_sec.median() * 1000),
        params_m_median=float(ours.params.median() / 1e6))
    pd.DataFrame([summ]).to_csv(STATS / "efficiency_summary.csv",
                                index=False, lineterminator="\n")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print({k: round(v, 3) for k, v in summ.items()})


if __name__ == "__main__":
    main()
