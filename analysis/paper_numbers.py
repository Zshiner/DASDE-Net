# -*- coding: utf-8 -*-
"""Number registry for the manuscript.

Every experimental number in the manuscript text is written as
``\\val{<key>@<format>}``. This script builds a registry of all statistics in
outputs/stats (plus data set facts, fixed settings and the weight case
studies), resolves every key used in the manuscript, writes the macro file
``numbers_en.tex`` and a ledger with the source of every number:

    python analysis/paper_numbers.py <path/to/main_en.tex> <path/to/numbers_en.tex>

Formats: d0..d4 fixed decimals, s2..s4 signed (math), a0..a4 absolute value,
pct0/pct1 percent, p (p = ...), plt (p < 10^k), sci, star, int, raw.
Unknown keys stop the script with an error.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT, ROOT, STATS, read_csv

REG: dict[str, tuple[object, str, str]] = {}


def add(key, value, src, loc=""):
    if isinstance(value, (np.integer,)):
        value = int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (bool, np.bool_)):
        value = int(value)
    REG[key] = (value, src, loc)


def sk(s):
    return {"IR 2-3": "ir2_3", "IR 3-10": "ir3_10", "IR>=10": "ir10p",
            "n<500": "n500m", "n 500-1000": "n500_1000",
            "n>=1000": "n1000p", "binary": "binary",
            "multiclass": "multiclass"}[s]


def build():
    S = "outputs/stats/"
    # ---- data sets
    ds = read_csv(ROOT / "data" / "datasets.csv")
    for r in ds.itertuples():
        b = f"ds/{r.dataset}/"
        loc = f"dataset={r.dataset}"
        add(b + "n", r.n_samples, "data/datasets.csv", loc)
        add(b + "f", r.n_features_encoded, "data/datasets.csv", loc)
        add(b + "L", r.n_classes, "data/datasets.csv", loc)
        add(b + "ir", r.imbalance_ratio, "data/datasets.csv", loc)
    add("bench/n_ds", len(ds), "data/datasets.csv", "rows")
    add("bench/n_binary", int((ds.n_classes == 2).sum()),
        "data/datasets.csv", "n_classes==2")
    # binary sets whose positive class (label 1, used by AUPRC) is the majority
    n_pos_major = 0
    for name in ds.dataset[ds.n_classes == 2]:
        y = np.asarray(np.load(ROOT / "data" / "singlelabel" / name
                               / "raw.npz")["y"]).ravel()
        n_pos_major += int((y == 1).sum() > (y == 0).sum())
    add("bench/n_pos_major", n_pos_major, "data/singlelabel/*/raw.npz",
        "binary sets with more label-1 than label-0 samples")
    add("bench/n_multi", int((ds.n_classes > 2).sum()),
        "data/datasets.csv", "n_classes>2")
    add("bench/n_min", int(ds.n_samples.min()), "data/datasets.csv", "min n")
    add("bench/n_max", int(ds.n_samples.max()), "data/datasets.csv", "max n")
    add("bench/ir_min", float(ds.imbalance_ratio.min()),
        "data/datasets.csv", "min IR")
    add("bench/ir_max", float(ds.imbalance_ratio.max()),
        "data/datasets.csv", "max IR")
    add("bench/n_splits", int(ds.n_splits.sum()), "data/datasets.csv",
        "sum n_splits")
    add("bench/n_cc18", int((ds.source == "OpenML-CC18").sum()),
        "data/datasets.csv", "source==OpenML-CC18")
    add("bench/c_max", int(ds.n_classes.max()), "data/datasets.csv",
        "max classes")

    # ---- main comparison
    mt = read_csv(STATS / "main_table.csv")
    from common import (ABL_ARMS, CLASSIC, FOUND, TARGETED_ARMS, UNTUNED,
                        e_star_mean)
    add("bench/n_classic", len(CLASSIC), "analysis/common.py", "len(CLASSIC)")
    add("bench/n_classic_tuned", len(CLASSIC) - len(UNTUNED),
        "analysis/common.py", "len(CLASSIC)-len(UNTUNED)")
    add("bench/n_found", len(FOUND), "analysis/common.py", "len(FOUND)")
    add("bench/n_rivals", len(CLASSIC) + len(FOUND), "analysis/common.py",
        "len(CLASSIC)+len(FOUND)")
    add("bench/n_models", len(CLASSIC) + len(FOUND) + 1,
        "analysis/common.py", "baselines + DASDE-Net")
    add("bench/n_metrics", int(mt.metric.nunique()), S + "main_table.csv",
        "distinct metrics")
    for r in mt.itertuples():
        b = f"main/{r.metric}/{r.arm}/"
        loc = f"metric={r.metric},arm={r.arm}"
        src = S + "main_table.csv"
        add(b + "delta", r.delta, src, loc + ",col=delta")
        add(b + "gain", -r.delta, src, loc + ",col=-delta")
        add(b + "p", r.p, src, loc + ",col=p")
        add(b + "holm", r.holm_p, src, loc + ",col=holm_p")
        add(b + "mean", r.mean_arm, src, loc + ",col=mean_arm")
        add(b + "win", r.ds_win, src, loc + ",col=ds_win")
        add(b + "loss", r.ds_loss, src, loc + ",col=ds_loss")
        add(b + "n", r.n_pair, src, loc + ",col=n_pair")
        add(b + "p_ds", r.p_ds, src, loc + ",col=p_ds")
        add(b + "ds_holm", r.ds_holm_p, src, loc + ",col=ds_holm_p")
    for met, sub in mt.groupby("metric"):
        for gname, grp in (("classic", CLASSIC), ("found", FOUND),
                           ("all", CLASSIC + FOUND)):
            g = sub[sub.arm.isin(grp)]
            for sig in ("lose", "tie", "win"):
                add(f"main/{met}/{gname}/{sig}", int((g.sig == sig).sum()),
                    S + "main_table.csv", f"metric={met},count sig={sig}")
                add(f"main/{met}/{gname}/ds_{sig}",
                    int((g.ds_sig == sig).sum()), S + "main_table.csv",
                    f"metric={met},count ds_sig={sig}")
            add(f"main/{met}/{gname}/gain_min", float((-g.delta).min()),
                S + "main_table.csv", f"metric={met},min(-delta)")
            add(f"main/{met}/{gname}/gain_max", float((-g.delta).max()),
                S + "main_table.csv", f"metric={met},max(-delta)")
    mo = read_csv(STATS / "main_ours_mean.csv")
    for r in mo.itertuples():
        add(f"main/{r.metric}/ours/mean", r.mean, S + "main_ours_mean.csv",
            f"metric={r.metric}")
    rk = read_csv(STATS / "main_ranks.csv")
    for r in rk.itertuples():
        m = "ours" if r.model == "OURS" else r.model
        add(f"rank/{m}/avg", r.avg_rank, S + "main_ranks.csv",
            f"model={r.model}")
        add(f"rank/{m}/champ", r.champions, S + "main_ranks.csv",
            f"model={r.model}")
    # protocol facts read from the released per-split result file
    rk_ = read_csv(ROOT / "results" / "main" / "dasde_net.csv")
    add("proto/n_seeds", int((rk_.k // 3).nunique()),
        "results/main/dasde_net.csv", "distinct k//3")
    add("proto/n_folds", int((rk_.k % 3).nunique()),
        "results/main/dasde_net.csv", "distinct k%3")
    wb = (ROOT / "baselines" / "classical_tpe.py").read_text(encoding="utf-8")
    nt = re.findall(r"n_trials=(\d+)", wb)
    assert len(set(nt)) == 1, nt
    add("proto/tpe_trials", int(nt[0]), "baselines/classical_tpe.py",
        "study.optimize(n_trials=...)")
    # ---- rigor pack
    fr = read_csv(STATS / "friedman.csv")
    for r in fr.itertuples():
        b = f"fried/{r.metric}/"
        loc = f"metric={r.metric}"
        for k, v in (("chi2", r.friedman_chi2), ("p", r.friedman_p),
                     ("F", r.iman_davenport_F), ("pF", r.iman_davenport_p),
                     ("CD", r.CD), ("k", r.k), ("N", r.N)):
            add(b + k, v, S + "friedman.csv", loc)
    ar = read_csv(STATS / "avg_rank.csv")
    for r in ar.itertuples():
        m = "ours" if r.model == "OURS" else r.model
        add(f"arank/{r.metric}/{m}", r.avg_rank, S + "avg_rank.csv",
            f"metric={r.metric},model={r.model}")
    # models whose macro-F1 rank exceeds DASDE-Net's by more than the CD
    f1r = ar[ar.metric == "macro_f1"].set_index("model").avg_rank
    cd = float(fr[fr.metric == "macro_f1"].CD.iloc[0])
    beyond = int((f1r - f1r["OURS"] > cd).sum())
    add("fried/n_beyond_cd", beyond, S + "avg_rank.csv + friedman.csv",
        "count rank(model)-rank(ours)>CD for macro-F1")
    ef = read_csv(STATS / "effect_size.csv")
    for r in ef.itertuples():
        b = f"eff/{r.metric}/{r.arm}/"
        add(b + "win_loss", r.win_loss, S + "effect_size.csv",
            f"metric={r.metric},arm={r.arm}")
        add(b + "rrb", r.rank_biserial, S + "effect_size.csv",
            f"metric={r.metric},arm={r.arm}")

    # ---- strata and failure cases
    st = read_csv(STATS / "strata.csv")
    for r in st.itertuples():
        b = f"strata/{r.metric}/{sk(r.stratum)}/{r.arm}/"
        loc = f"metric={r.metric},stratum={r.stratum},arm={r.arm}"
        add(b + "delta", r.delta, S + "strata.csv", loc)
        add(b + "p", r.p, S + "strata.csv", loc)
        for col in ("conflict", "n_higher", "n_lower", "top_ds",
                    "top_ds_delta"):
            add(b + col, getattr(r, col), S + "strata.csv",
                loc + f",col={col}")
        add(f"strata/{sk(r.stratum)}/nsets", r.n_sets, S + "strata.csv", loc)
    for (met, arm), sub in st.groupby(["metric", "arm"]):
        add(f"strata/{met}/{arm}/n_pos", int((sub.delta > 0).sum()),
            S + "strata.csv", f"metric={met},arm={arm},count delta>0")
        add(f"strata/{met}/{arm}/n_sig_pos",
            int(((sub.delta > 0) & (sub.p < 0.05)).sum()), S + "strata.csv",
            f"metric={met},arm={arm},count delta>0&p<0.05")
        add(f"strata/{met}/{arm}/n_strata", len(sub), S + "strata.csv",
            f"metric={met},arm={arm},rows")
    # ---- per class
    pc = read_csv(STATS / "perclass_rare_f1.csv")
    for r in pc.itertuples():
        b = f"pcr/{r.arm}/"
        loc = f"arm={r.arm}"
        add(b + "gain", r.delta, S + "perclass_rare_f1.csv", loc)
        add(b + "p", r.p, S + "perclass_rare_f1.csv", loc)
        add(b + "holm", r.holm_p, S + "perclass_rare_f1.csv", loc)
    add("pcr/n_win", int(((pc.holm_p < 0.05) & (pc.delta > 0)).sum()),
        S + "perclass_rare_f1.csv", "count holm<0.05 & delta>0")
    add("pcr/ours/mean", float(pc.mean_ours.iloc[0]),
        S + "perclass_rare_f1.csv", "col=mean_ours")
    for gname, grp in (("classic", CLASSIC), ("found", FOUND)):
        g = pc[pc.arm.isin(grp)]
        add(f"pcr/{gname}/gain_min", float(g.delta.min()),
            S + "perclass_rare_f1.csv", f"min delta {gname}")
        add(f"pcr/{gname}/gain_max", float(g.delta.max()),
            S + "perclass_rare_f1.csv", f"max delta {gname}")
    bk = read_csv(STATS / "perclass_bucket_recall.csv")
    for r in bk.itertuples():
        b = f"pcb/{r.arm}/{r.bucket}/"
        loc = f"arm={r.arm},bucket={r.bucket}"
        add(b + "gain", r.delta, S + "perclass_bucket_recall.csv", loc)
        add(b + "delta", -r.delta, S + "perclass_bucket_recall.csv",
            loc + ",negated")
        add(b + "p", r.p, S + "perclass_bucket_recall.csv", loc)
    ra = read_csv(STATS / "perclass_rare_f1_ablation.csv")
    for r in ra.itertuples():
        b = f"pcra/{r.arm}/"
        add(b + "gain", r.delta, S + "perclass_rare_f1_ablation.csv",
            f"arm={r.arm}")
        add(b + "delta", -r.delta, S + "perclass_rare_f1_ablation.csv",
            f"arm={r.arm},negated")
        add(b + "p", r.p, S + "perclass_rare_f1_ablation.csv", f"arm={r.arm}")

    # ---- ablation, interaction, controls
    ab = read_csv(STATS / "ablation.csv")
    for r in ab.itertuples():
        b = f"abl/{r.arm}/{r.metric}/"
        loc = f"arm={r.arm},metric={r.metric}"
        for col in ("delta", "p", "ds_p", "ds_lower", "ds_higher",
                    "conflict"):
            add(b + col, getattr(r, col), S + "ablation.csv",
                loc + f",col={col}")
    for a, sub in ab.groupby("arm"):
        add(f"abl/{a}/n_down_sig",
            int(((sub.p < 0.05) & (sub.delta < 0)).sum()),
            S + "ablation.csv", f"arm={a},count p<0.05 & delta<0")
        add(f"abl/{a}/max_abs", float(sub.delta.abs().max()),
            S + "ablation.csv", f"arm={a},max |delta|")
    add("abl/n_arms", int(ab.arm.nunique()), S + "ablation.csv",
        "distinct arms")
    add("abl/n_targeted", len(TARGETED_ARMS), "analysis/common.py",
        "len(TARGETED_ARMS)")
    assert set(ab.arm.unique()) == set(ABL_ARMS)
    # selected epoch count E* of the variants and of DASDE-Net
    ab_raw = read_csv(ROOT / "results" / "ablation" / "ablation_690.csv")
    ab_raw["E_mean"] = e_star_mean(ab_raw)
    for a_, g_ in ab_raw.groupby("arm"):
        add(f"ablE/{a_}", float(g_.E_mean.mean()),
            "results/ablation/ablation_690.csv",
            f"arm={a_},mean of E over networks and splits")
    add("ablE/full", float(e_star_mean(rk_).mean()),
        "results/main/dasde_net.csv", "mean of E over networks and splits")
    ix = read_csv(STATS / "interaction.csv")
    for r in ix.itertuples():
        b = f"ix/I/{r.pair}/{r.metric}/"
        loc = f"pair={r.pair},metric={r.metric}"
        for col in ("value", "p", "ds_p", "ds_pos"):
            add(b + col, getattr(r, col), S + "interaction.csv",
                loc + f",col={col}")
    for pair, sub in ix.groupby("pair"):
        for tag, mask in (("neg", sub.value < 0), ("pos", sub.value > 0)):
            add(f"ix/I/{pair}/n_{tag}_sig",
                int(((sub.p < 0.05) & mask).sum()), S + "interaction.csv",
                f"pair={pair},count p<0.05 & {tag}")
    ct = read_csv(STATS / "controls.csv")
    for r in ct.itertuples():
        b = f"ctl/{r.arm}/{r.metric}/"
        loc = f"arm={r.arm},metric={r.metric}"
        for col in ("delta", "p", "ds_p", "ds_lower", "ds_higher"):
            add(b + col, getattr(r, col), S + "controls.csv",
                loc + f",col={col}")

    # ---- parameters
    pa = read_csv(STATS / "parameters.csv")
    for r in pa.itertuples():
        b = f"par/{r.arm}/{r.metric}/"
        loc = f"arm={r.arm},metric={r.metric}"
        add(b + "delta", r.delta, S + "parameters.csv", loc)
        add(b + "p", r.p, S + "parameters.csv", loc)
    flat = [a for a in pa.arm.unique()
            if not pa[pa.arm == a].substantial.any()]
    add("par/n_variants", int(pa.arm.nunique()), S + "parameters.csv",
        "distinct arms")
    mf1 = pa[(pa.metric == "macro_f1") & pa.substantial]
    add("par/n_macro", len(mf1), S + "parameters.csv",
        "arms with a substantial macro-F1 difference")
    add("par/n_macro_up", int((mf1.delta > 0).sum()), S + "parameters.csv",
        "of these, delta > 0")
    add("par/n_flat", len(flat), S + "parameters.csv",
        "arms without any substantial difference")
    add("par/n_changed", int(pa.arm.nunique()) - len(flat),
        S + "parameters.csv", "arms with a substantial difference")
    from parameters import GROUPS
    for par, (v0, variants) in GROUPS.items():
        add(f"parval/{par}/frozen", v0, "analysis/parameters.py",
            f"GROUPS[{par}][0]")
        for a, v in variants:
            add(f"parval/{a}", v, "analysis/parameters.py",
                f"GROUPS[{par}] arm {a}")
        add(f"parval/{par}/n_values", len(variants) + 1,
            "analysis/parameters.py", f"len(GROUPS[{par}][1])+1")
    th = read_csv(STATS / "parameters_threshold.csv")
    for r in th.itertuples():
        tag = f"t{int(round(r.threshold * 1000)):03d}"
        add(f"par/thr/{tag}/value", r.threshold, S + "parameters_threshold.csv", f"threshold={r.threshold}")
        add(f"par/thr/{tag}/n_flat", int(r.n_flat), S + "parameters_threshold.csv", f"threshold={r.threshold},col=n_flat")
        add(f"par/thr/{tag}/n_full", int(r.n_full), S + "parameters_threshold.csv", f"threshold={r.threshold},col=n_full")
    pl = pd.read_csv(STATS / "parameters_plateau.csv",
                     keep_default_na=False, float_precision="round_trip")
    pl["full_plateau"] = pl.full_plateau.astype(str) == "True"
    add("par/n_params", len(pl), S + "parameters_plateau.csv", "rows")
    add("par/n_full", int(pl.full_plateau.sum()),
        S + "parameters_plateau.csv", "count full_plateau")
    add("par/n_wide", int((~pl.full_plateau).sum()),
        S + "parameters_plateau.csv", "count not full_plateau")
    add("par/n_rising", int((pl.gmean_trend == "up").sum()),
        S + "parameters_plateau.csv", "count gmean_trend == up")
    for r in pl.itertuples():
        add(f"plateau/{r.parameter}/lo", r.plateau_lo,
            S + "parameters_plateau.csv", f"parameter={r.parameter}")
        add(f"plateau/{r.parameter}/hi", r.plateau_hi,
            S + "parameters_plateau.csv", f"parameter={r.parameter}")
    # ---- class weighting
    cw = read_csv(STATS / "class_weight.csv")
    for r in cw.itertuples():
        if r.line == "adopt":
            add(f"cw/adopt/{r.arm}", r.delta, S + "class_weight.csv",
                f"line=adopt,arm={r.arm}")
            continue
        if math.isnan(r.delta):
            continue
        ln = "base" if r.line == "cw-base" else "ours"
        b = f"cw/{ln}/{r.arm}/{r.metric}/"
        loc = f"line={r.line},arm={r.arm},metric={r.metric}"
        add(b + "delta", r.delta, S + "class_weight.csv", loc)
        add(b + "p", r.p, S + "class_weight.csv", loc)
        if ln == "ours":
            add(b + "holm", r.p_holm, S + "class_weight.csv", loc)
    ad = cw[cw.line == "adopt"]
    add("cw/adopt_min", float(ad.delta.min()), S + "class_weight.csv",
        "min adoption")
    add("cw/adopt_max", float(ad.delta.max()), S + "class_weight.csv",
        "max adoption")
    base = cw[cw.line == "cw-base"].dropna(subset=["delta"])
    for met, sub in base.groupby("metric"):
        add(f"cw/base/{met}/min", float(sub.delta.min()),
            S + "class_weight.csv", f"line=cw-base,metric={met},min")
        add(f"cw/base/{met}/max", float(sub.delta.max()),
            S + "class_weight.csv", f"line=cw-base,metric={met},max")
    ours = cw[cw.line == "ours-cw"].dropna(subset=["delta"])
    for met, sub in ours.groupby("metric"):
        sig = sub.p_holm < 0.05
        add(f"cw/ours/{met}/n_win", int((sig & (sub.delta > 0)).sum()),
            S + "class_weight.csv", f"line=ours-cw,metric={met},holm win")
        add(f"cw/ours/{met}/n_lose", int((sig & (sub.delta < 0)).sum()),
            S + "class_weight.csv", f"line=ours-cw,metric={met},holm lose")
        add(f"cw/ours/{met}/n_tie", int((~sig).sum()),
            S + "class_weight.csv", f"line=ours-cw,metric={met},holm tie")
        add(f"cw/ours/{met}/n_arms", len(sub), S + "class_weight.csv",
            f"line=ours-cw,metric={met},arms with values")
        lose = sub[sig & (sub.delta < 0)]
        if len(lose):
            add(f"cw/ours/{met}/lose_min", float(lose.delta.max()),
                S + "class_weight.csv",
                f"line=ours-cw,metric={met},holm lose,smallest |delta|")
            add(f"cw/ours/{met}/lose_max", float(lose.delta.min()),
                S + "class_weight.csv",
                f"line=ours-cw,metric={met},holm lose,largest |delta|")
    xg = read_csv(STATS / "class_weight_xgb_binary.csv")
    for r in xg.itertuples():
        loc = f"line={r.line},metric={r.metric}"
        if r.line == "adopt":
            add("cwx/adopt", r.delta, S + "class_weight_xgb_binary.csv", loc)
            add("cwx/n_bin", int(r.n), S + "class_weight_xgb_binary.csv",
                loc + ",col=n")
        elif r.line == "unchanged":
            add("cwx/n_multi", int(r.n), S + "class_weight_xgb_binary.csv",
                loc + ",col=n")
        else:
            ln = {"cw-base": "base", "ours-cw": "ours"}[r.line]
            add(f"cwx/{ln}/{r.metric}/delta", r.delta,
                S + "class_weight_xgb_binary.csv", loc)
            add(f"cwx/{ln}/{r.metric}/p", r.p,
                S + "class_weight_xgb_binary.csv", loc)

    # ---- foundation models with the post-hoc class-prior correction
    pcs = read_csv(STATS / "prior_correction.csv")
    src = S + "prior_correction.csv"
    for r in pcs.itertuples():
        b = f"pc/{r.line}/{r.arm}/{r.metric}/"
        loc = f"line={r.line},arm={r.arm},metric={r.metric}"
        add(b + "delta", r.delta, src, loc)
        if r.line == "rerun-main":
            add(b + "n_same", int(r.n), src, loc + ",col=n")
            continue
        add(b + "p", r.p, src, loc)
        if not math.isnan(r.p_holm):
            add(b + "holm", r.p_holm, src, loc)
    for line, sub0 in pcs[pcs.line != "rerun-main"].groupby("line"):
        for met, sub in sub0.groupby("metric"):
            loc = f"line={line},metric={met}"
            add(f"pc/{line}/{met}/min", float(sub.delta.min()), src,
                loc + ",min")
            add(f"pc/{line}/{met}/max", float(sub.delta.max()), src,
                loc + ",max")
            pcol = sub.p if line.endswith("raw") else sub.p_holm
            sig = pcol < 0.05
            add(f"pc/{line}/{met}/n_win", int((sig & (sub.delta > 0)).sum()),
                src, loc + ",significant positive")
            add(f"pc/{line}/{met}/n_lose", int((sig & (sub.delta < 0)).sum()),
                src, loc + ",significant negative")
            add(f"pc/{line}/{met}/n_tie", int((~sig).sum()), src,
                loc + ",not significant")

    # ---- efficiency
    ec = read_csv(STATS / "efficiency.csv")
    for r in ec.itertuples():
        for k in ("sec_med", "sec_mean", "sec_p90", "sec_max", "n",
                  "n_ours_faster", "n_all", "sec_mean_all"):
            v = getattr(r, k)
            if isinstance(v, float) and math.isnan(v):
                continue
            add(f"effc/{r.arm}/{k}", v, S + "efficiency.csv",
                f"arm={r.arm},col={k}")
    es = read_csv(STATS / "efficiency_summary.csv").iloc[0]
    for k, v in es.items():
        add(f"effc/sum/{k}", float(v), S + "efficiency_summary.csv", k)

    # ---- frozen constants
    from make_tables import frozen_constants
    c = frozen_constants()
    for k, v in c.items():
        if isinstance(v, (int, float)):
            add(f"cfg/{k}", v, "dasde_net/*.py", f"constant {k}")

    # ---- weights: agreement of the tables and the case studies
    from weight_tables import MATCHED
    wt = read_csv(STATS / "weight_tables.csv")
    for r in wt.itertuples():
        name = "matched" if r.table == MATCHED else r.table
        for col in ("agree", "tv", "kl", "f1_fin"):
            add(f"wtab/{r.part}/{name}/{col}", getattr(r, col),
                S + "weight_tables.csv",
                f"part={r.part},table={r.table},col={col}")
    wc = read_csv(STATS / "weight_candidates.csv")
    add("wtab/cand/n", len(wc), S + "weight_candidates.csv", "rows")
    add("wtab/cand/n_near", int(wc["within_0.2_points"].sum()),
        S + "weight_candidates.csv", "count within_0.2_points")
    add("wtab/cand/max", float(wc.agree.max()), S + "weight_candidates.csv",
        "max agreement")
    wd = read_csv(STATS / "weight_tables_ds.csv")
    add("wtab/ds/min", float(wd.agreement.min()),
        S + "weight_tables_ds.csv", "min over data sets")
    add("wtab/ds/max", float(wd.agreement.max()),
        S + "weight_tables_ds.csv", "max over data sets")
    add("wtab/ds/min_name", str(wd.ds[wd.agreement.idxmin()]),
        S + "weight_tables_ds.csv", "data set with the lowest agreement")
    add("wtab/ds/n90", int((wd.agreement >= 0.9).sum()),
        S + "weight_tables_ds.csv", "data sets with agreement >= 0.9")
    for r in read_csv(STATS / "weight_tables_vs.csv").itertuples():
        for col in ("delta", "p", "ds_p", "ds_higher", "ds_lower"):
            add(f"wvs/{r.other}/{r.metric}/{col}", getattr(r, col),
                S + "weight_tables_vs.csv",
                f"other={r.other},metric={r.metric},col={col}")
    for r in read_csv(STATS / "weight_tables_tcm_vs.csv").itertuples():
        for col in ("delta", "p", "n_higher", "n_lower"):
            add(f"wvst/{r.metric}/{col}", getattr(r, col),
                S + "weight_tables_tcm_vs.csv",
                f"metric={r.metric},col={col}")
    for r in read_csv(STATS / "weight_cases.csv").itertuples():
        for col in ("err_max", "score_agree", "n_splits"):
            add(f"wcase/{r.part}/{col}", getattr(r, col),
                S + "weight_cases.csv", f"part={r.part},col={col}")
    js = OUT / "weights" / "summary.json"
    _walk(json.loads(js.read_text(encoding="utf-8")), "", "wcs",
          "outputs/weights/summary.json")
    # top-5 rows (wtop) and segment tables (wseg), one key per row and
    # column; spaces and brackets in column names become underscores
    for prefix, pattern in (("wtop", "*_top_weights.csv"),
                            ("wseg", "*_segment_table.csv")):
        for f in sorted((OUT / "weights").glob(pattern)):
            t = read_csv(f)
            for i, r in enumerate(t.to_dict("records")):
                for col, v in r.items():
                    name = re.sub(r"[ ()]+", "_", col).strip("_")
                    if isinstance(v, (bool, np.bool_)):
                        v = str(bool(v))
                    if isinstance(v, float) and math.isnan(v):
                        continue
                    add(f"{prefix}/{f.stem}/{i}/{name}", v,
                        f"outputs/weights/{f.name}", f"row={i} col={col}")
    build_tcm()
    build_expert()
    build_robust()
    build_op()
    return REG


def build_op():
    """Comparison at operating points chosen on inner folds
    (analysis/operating_point.py)."""
    from common import CLASSIC, FOUND
    S = "outputs/stats/"
    op = read_csv(STATS / "operating_point.csv")
    arms = sorted(op.arm.unique())
    add("op/n_rivals", len(arms), S + "operating_point.csv", "distinct arms")
    add("op/n_models", len(arms) + 1, S + "operating_point.csv",
        "distinct arms + DASDE-Net")
    # the tau grid, as defined in the selection script
    src_sel = (ROOT / "experiments" / "operating_point" / "op_select.py"
               ).read_text(encoding="utf-8")
    m = re.search(r"TAUS = np\.round\(np\.arange\(([-\d.]+), ([-\d.]+) \+ "
                  r"1e-9, ([\d.]+)\), 3\)", src_sel)
    lo, hi, step = (float(m.group(i)) for i in (1, 2, 3))
    n_grid = int(round((hi - lo) / step)) + 1
    curve = read_csv(ROOT / "results" / "operating_point" / "dasde_net.csv"
                     ).inner_curve.iloc[0]
    assert len(str(curve).split(";")) == n_grid
    for k, v in (("min", lo), ("max", hi), ("step", step), ("n", n_grid)):
        add(f"op/grid/{k}", v, "experiments/operating_point/op_select.py",
            "TAUS")
    add("op/n_classic", sum(a in CLASSIC for a in arms),
        S + "operating_point.csv", "distinct arms among the task-trained")
    add("op/n_found", sum(a in FOUND for a in arms),
        S + "operating_point.csv", "distinct arms among the foundation models")
    for r in op.itertuples():
        b = f"op/{r.level}/{r.metric}/{r.arm}/"
        loc = f"level={r.level},metric={r.metric},arm={r.arm}"
        for col in ("delta", "p", "holm_p", "wins", "losses"):
            v = getattr(r, col, None)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            add(b + col.replace("_p", ""), v, S + "operating_point.csv",
                f"{loc},col={col}")
        add(b + "gain", -r.delta, S + "operating_point.csv", f"{loc},-delta")
    for (lev, met), g in op.groupby(["level", "metric"]):
        loc = f"level={lev},metric={met}"
        for sig in ("higher", "lower", "tie"):
            add(f"op/{lev}/{met}/{sig}", int((g.sig == sig).sum()),
                S + "operating_point.csv", f"{loc},count sig={sig}")
            for gname, ga in (("classic", CLASSIC), ("found", FOUND)):
                add(f"op/{lev}/{met}/{gname}/{sig}",
                    int((g[g.arm.isin(ga)].sig == sig).sum()),
                    S + "operating_point.csv",
                    f"{loc},{gname},count sig={sig}")
        for gname, ga in (("classic", CLASSIC), ("found", FOUND)):
            sub = g[g.arm.isin(ga)]
            add(f"op/{lev}/{met}/{gname}/gain_min", float((-sub.delta).min()),
                S + "operating_point.csv", f"{loc},{gname},min -delta")
            add(f"op/{lev}/{met}/{gname}/gain_max", float((-sub.delta).max()),
                S + "operating_point.csv", f"{loc},{gname},max -delta")
    sf = read_csv(STATS / "operating_point_self.csv")
    for r in sf.itertuples():
        b = f"op/self/{r.scope}/{r.arm}/{r.metric}/"
        loc = f"scope={r.scope},arm={r.arm},metric={r.metric}"
        add(b + "delta", r.delta, S + "operating_point_self.csv",
            loc + ",col=delta")
        if not math.isnan(r.p):
            add(b + "p", r.p, S + "operating_point_self.csv", loc + ",col=p")
    for (scope, met), g in sf.groupby(["scope", "metric"]):
        loc = f"scope={scope},metric={met}"
        for gname, ga in (("classic", CLASSIC), ("found", FOUND)):
            sub = g[g.arm.isin(ga)]
            add(f"op/self/{scope}/{gname}/{met}/min", float(sub.delta.min()),
                S + "operating_point_self.csv", f"{loc},{gname},min delta")
            add(f"op/self/{scope}/{gname}/{met}/max", float(sub.delta.max()),
                S + "operating_point_self.csv", f"{loc},{gname},max delta")
    for r in read_csv(STATS / "operating_point_ranks.csv").itertuples():
        b = f"op/rank/{r.scope}/{r.setting}/{r.model}/"
        loc = f"scope={r.scope},setting={r.setting},model={r.model}"
        add(b + "avg", r.avg_rank, S + "operating_point_ranks.csv",
            loc + ",col=avg_rank")
        add(b + "pos", r.position, S + "operating_point_ranks.csv",
            loc + ",col=position")
        add(b + "mean", r.mean_macro_f1, S + "operating_point_ranks.csv",
            loc + ",col=mean_macro_f1")
    tau = read_csv(STATS / "operating_point_tau.csv")
    for r in tau.itertuples():
        b = f"op/tau/{r.scope}/{r.arm}/"
        for col in ("median", "mean", "share_pos", "share_zero", "share_neg"):
            add(b + col, getattr(r, col), S + "operating_point_tau.csv",
                f"scope={r.scope},arm={r.arm},col={col}")
    boost5 = ["xgboost", "lightgbm", "catboost", "gradient_boosting",
              "adaboost"]
    for scope, g in tau.groupby("scope"):
        for gname, ga in (("classic", CLASSIC), ("found", FOUND)):
            sub = g[g.arm.isin(ga)]
            for agg in ("min", "max"):
                add(f"op/tau/{scope}/{gname}/median_{agg}",
                    float(getattr(sub["median"], agg)()),
                    S + "operating_point_tau.csv",
                    f"scope={scope},{gname},{agg} of median")
        sub = g[g.arm.isin(CLASSIC)]
        add(f"op/tau/{scope}/classic/n_median_zero",
            int((sub["median"] == 0).sum()), S + "operating_point_tau.csv",
            f"scope={scope},classic,count median=0")
        sub = g[g.arm.isin(boost5)]
        assert len(sub) == len(boost5)
        for agg in ("min", "max"):
            add(f"op/tau/{scope}/boost/share_zero_{agg}",
                float(getattr(sub["share_zero"], agg)()),
                S + "operating_point_tau.csv",
                f"scope={scope},five boosting methods,{agg} of share_zero")
    for r in read_csv(STATS / "operating_point_repro.csv").itertuples():
        b = f"op/repro/{r.scope}/{r.arm}/"
        for col in ("n", "n_same", "mean_abs"):
            add(b + col, getattr(r, col), S + "operating_point_repro.csv",
                f"scope={r.scope},arm={r.arm},col={col}")


def build_robust():
    """Sensitivity analyses (analysis/robustness.py)."""
    from common import CLASSIC, FOUND
    S = "outputs/stats/"

    def counts(prefix, df, src, loc):
        for sig in ("higher", "lower", "tie"):
            add(f"{prefix}/{sig}", int((df.sig == sig).sum()), src,
                f"{loc},count sig={sig}")
        for gname, arms in (("classic", CLASSIC), ("found", FOUND)):
            g = df[df.arm.isin(arms)]
            add(f"{prefix}/{gname}/higher", int((g.sig == "higher").sum()),
                src, f"{loc},{gname},count sig=higher")

    tc = read_csv(STATS / "tcm_corrected.csv")
    add("robust/tcm/ratio", float(tc.ratio.iloc[0]), S + "tcm_corrected.csv",
        "col=ratio")
    for r in tc.itertuples():
        b = f"robust/tcm/{r.metric}/{r.arm}/"
        loc = f"metric={r.metric},arm={r.arm}"
        for col in ("delta", "t", "p", "holm_p", "p_wilcoxon"):
            add(b + col.replace("_p", ""), getattr(r, col),
                S + "tcm_corrected.csv", f"{loc},col={col}")
    for met, g in tc.groupby("metric"):
        counts(f"robust/tcm/{met}", g, S + "tcm_corrected.csv",
               f"metric={met}")
    rd = read_csv(STATS / "perclass_rare_f1_ds.csv")
    for r in rd.itertuples():
        b = f"robust/rare_ds/{r.arm}/"
        for col in ("delta", "p", "holm_p", "wins", "losses"):
            add(b + col.replace("_p", ""), getattr(r, col),
                S + "perclass_rare_f1_ds.csv", f"arm={r.arm},col={col}")
        # data sets with equal dataset means (neither a win nor a loss)
        add(b + "ties", int(r.n - r.wins - r.losses),
            S + "perclass_rare_f1_ds.csv", f"arm={r.arm},n-wins-losses")
    counts("robust/rare_ds", rd, S + "perclass_rare_f1_ds.csv", "all")
    ne = read_csv(STATS / "nasa_excluded.csv")
    add("robust/nasa/n_ds", int(ne.n.iloc[0]), S + "nasa_excluded.csv",
        "col=n")
    for r in ne.itertuples():
        b = f"robust/nasa/{r.metric}/{r.arm}/"
        loc = f"metric={r.metric},arm={r.arm}"
        for col in ("delta", "p", "holm_p", "wins", "losses", "delta_nasa"):
            add(b + col.replace("_p", ""), getattr(r, col),
                S + "nasa_excluded.csv", f"{loc},col={col}")
    for met, g in ne.groupby("metric"):
        counts(f"robust/nasa/{met}", g, S + "nasa_excluded.csv",
               f"metric={met}")
    for r in read_csv(STATS / "nasa_excluded_ranks.csv").itertuples():
        add(f"robust/nasa/rank/{r.model.lower()}/avg", r.avg_rank,
            S + "nasa_excluded_ranks.csv", f"model={r.model},col=avg_rank")
        add(f"robust/nasa/rank/{r.model.lower()}/pos", r.position,
            S + "nasa_excluded_ranks.csv", f"model={r.model},col=position")
    lo = read_csv(STATS / "lodo_ranks.csv")
    add("robust/lodo/ours/pos_min", int(lo.ours_position.min()),
        S + "lodo_ranks.csv", "min ours_position")
    add("robust/lodo/ours/pos_max", int(lo.ours_position.max()),
        S + "lodo_ranks.csv", "max ours_position")
    add("robust/lodo/n_first_kumo", int((lo["first"] == "kumo").sum()),
        S + "lodo_ranks.csv", "rows with first=kumo")
    for r in read_csv(STATS / "strata_without_top.csv").itertuples():
        add(f"robust/strata/{r.metric}/{sk(r.stratum)}/{r.arm}/without_top",
            r.delta_without_top, S + "strata_without_top.csv",
            f"metric={r.metric},stratum={r.stratum},arm={r.arm}")
    _walk(json.loads((STATS / "tcm_counts.json").read_text(
        encoding="utf-8")), "", "robust/tcmcount",
        "outputs/stats/tcm_counts.json")


def _walk(obj, path, prefix, src):
    """register every number and string of a JSON object under prefix/path"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(v, f"{path}/{k}", prefix, src)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk(v, f"{path}/{i}", prefix, src)
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, (int, float, str)):
        add(prefix + path, obj, src, path)


def build_tcm():
    """TCM data set (RQ7): data facts, statistics and the weight case."""
    from common import (BASELINES, CLASSIC, FOUND, TCM_DATA, TCM_DS,
                        TCM_WEIGHTS)
    S = "outputs/stats/"
    T = f"data/tcm/{TCM_DS}/"
    d = TCM_DATA / TCM_DS
    classes = json.loads((d / "label_names.json").read_text(
        encoding="utf-8"))
    z = np.load(d / "raw.npz")
    yv = np.asarray(z["y"]).ravel()
    cnt = np.bincount(yv)
    add("tcm/n", len(yv), T + "raw.npz", "rows")
    add("tcm/f", int(z["X"].shape[1]), T + "raw.npz", "columns")
    add("tcm/n_sym", int(z["X"].shape[1]) - 3, T + "raw.npz",
        "columns other than age, sex and duration")
    add("tcm/L", len(cnt), T + "raw.npz", "classes")
    add("tcm/ir", float(cnt.max() / cnt.min()), T + "raw.npz",
        "largest / smallest class")
    for i, c in enumerate(cnt):
        add(f"tcm/class/{i}/n", int(c), T + "raw.npz", f"count of y={i}")
    add("tcm/n_splits", int(len(np.load(d / "folds.npz")["meta"])),
        T + "folds.npz", "rows of meta")
    _walk(json.loads((d / "construction.json").read_text(encoding="utf-8")),
          "", "tcmdata", T + "construction.json")

    tm = read_csv(STATS / "tcm_main.csv")
    for r in tm.itertuples():
        b = f"tcm/main/{r.metric}/{r.arm}/"
        loc = f"metric={r.metric},arm={r.arm}"
        add(b + "mean", r.mean_arm, S + "tcm_main.csv", loc + ",col=mean_arm")
        add(b + "sd", r.sd_arm, S + "tcm_main.csv", loc + ",col=sd_arm")
        add(b + "delta", r.delta, S + "tcm_main.csv", loc + ",col=delta")
        add(b + "gain", -r.delta, S + "tcm_main.csv", loc + ",col=-delta")
        add(b + "p", r.p, S + "tcm_main.csv", loc + ",col=p")
        add(b + "holm", r.holm_p, S + "tcm_main.csv", loc + ",col=holm_p")
    for met, sub in tm.groupby("metric"):
        for gname, grp in (("classic", CLASSIC), ("found", FOUND),
                           ("all", BASELINES)):
            g = sub[sub.arm.isin(grp)]
            for sig in ("lose", "tie", "win"):
                add(f"tcm/main/{met}/{gname}/{sig}", int((g.sig == sig).sum()),
                    S + "tcm_main.csv", f"metric={met},count sig={sig}")
    to = read_csv(STATS / "tcm_ours.csv")
    for r in to.itertuples():
        add(f"tcm/main/{r.metric}/ours/mean", r.mean, S + "tcm_ours.csv",
            f"metric={r.metric},col=mean")
        add(f"tcm/main/{r.metric}/ours/sd", r.sd, S + "tcm_ours.csv",
            f"metric={r.metric},col=sd")
    for r in read_csv(STATS / "tcm_ranks.csv").itertuples():
        m = "ours" if r.model == "OURS" else r.model
        add(f"tcm/rank/{m}/avg", r.avg_rank, S + "tcm_ranks.csv",
            f"model={r.model}")
    pc = read_csv(STATS / "tcm_rare_f1.csv")
    for r in pc.itertuples():
        b = f"tcm/pcr/{r.arm}/"
        add(b + "mean", r.mean_arm, S + "tcm_rare_f1.csv", f"arm={r.arm}")
        add(b + "gain", r.delta, S + "tcm_rare_f1.csv", f"arm={r.arm}")
        add(b + "p", r.p, S + "tcm_rare_f1.csv", f"arm={r.arm}")
        add(b + "holm", r.holm_p, S + "tcm_rare_f1.csv", f"arm={r.arm}")
    add("tcm/pcr/ours/mean", float(pc.mean_ours.iloc[0]),
        S + "tcm_rare_f1.csv", "col=mean_ours")
    add("tcm/pcr/n_win", int(((pc.holm_p < 0.05) & (pc.delta > 0)).sum()),
        S + "tcm_rare_f1.csv", "count holm<0.05 & delta>0")
    add("tcm/pcr/n_lose", int(((pc.holm_p < 0.05) & (pc.delta < 0)).sum()),
        S + "tcm_rare_f1.csv", "count holm<0.05 & delta<0")
    add("tcm/pcr/n_tie", int((pc.holm_p >= 0.05).sum()),
        S + "tcm_rare_f1.csv", "count holm>=0.05")
    for r in read_csv(STATS / "tcm_classwise.csv").itertuples():
        add(f"tcm/cls/{r.label}/f1", r.f1, S + "tcm_classwise.csv",
            f"label={r.label},col=f1")
        add(f"tcm/cls/{r.label}/recall", r.recall, S + "tcm_classwise.csv",
            f"label={r.label},col=recall")

    _walk(json.loads((TCM_WEIGHTS / "summary.json").read_text(
        encoding="utf-8")), "", "tcmw", "outputs/tcm_weights/summary.json")
    t = pd.read_csv(TCM_WEIGHTS / "piwei_top_weights.csv",
                    encoding="utf-8-sig", float_precision="round_trip")
    for r in t.to_dict("records"):
        b = f"tcmtop/{classes.index(r['class'])}/{r['rank']}/"
        for col in ("row", "n", "weight"):
            add(b + col, r[col],
                "outputs/tcm_weights/piwei_top_weights.csv",
                f"class={r['class']},rank={r['rank']},col={col}")


def build_expert():
    """Expert rating of the TCM weight directions (analysis/expert.py)."""
    S = "outputs/stats/"
    it = pd.read_csv(STATS / "expert_items.csv", encoding="utf-8",
                     float_precision="round_trip")
    add("expert/n_items", len(it), S + "expert_items.csv", "rows")
    add("expert/n_raters", sum(c in it.columns for c in ("r1", "r2", "r3")),
        S + "expert_items.csv", "rating columns")
    add("expert/n_syndromes", int(it.syndrome.nunique()),
        S + "expert_items.csv", "distinct syndromes")
    tg = it[it.origin.isin(["positive", "negative"])]
    add("expert/target/n_ge4", int((tg["mean"] >= 4).sum()),
        S + "expert_items.csv", "target items with mean >= 4")
    add("expert/target/n_lt3", int((tg["mean"] < 3).sum()),
        S + "expert_items.csv", "target items with mean < 3")
    fl = it[it.origin == "flipped"]
    add("expert/flipped/n_ge3", int((fl["mean"] >= 3).sum()),
        S + "expert_items.csv", "flipped controls with mean >= 3")
    add("expert/flipped/rest_min", float(fl["mean"][fl["mean"] < 3].min()),
        S + "expert_items.csv", "min mean of flipped controls below 3")
    add("expert/flipped/rest_max", float(fl["mean"][fl["mean"] < 3].max()),
        S + "expert_items.csv", "max mean of flipped controls below 3")
    for r in it.to_dict("records"):
        for col in ("r1", "r2", "r3", "mean", "weight", "final_weight"):
            add(f"expert/item/{r['item']}/{col}", r[col],
                S + "expert_items.csv", f"item={r['item']},col={col}")
    for r in read_csv(STATS / "expert_groups.csv").to_dict("records"):
        b = f"expert/{r['rater']}/{r['group']}/"
        loc = f"rater={r['rater']},group={r['group']}"
        for col in ("n", "mean", "sd", "agree", "neutral", "contra"):
            add(b + col, r[col], S + "expert_groups.csv", loc + f",col={col}")
    for r in read_csv(STATS / "expert_tests.csv").to_dict("records"):
        b = f"expert/{r['rater']}/{r['test']}/"
        loc = f"rater={r['rater']},test={r['test']}"
        for col in ("u", "p", "delta"):
            add(b + col, r[col], S + "expert_tests.csv", loc + f",col={col}")
    kp = read_csv(STATS / "expert_kappa.csv")
    for r in kp.to_dict("records"):
        add(f"expert/kappa/{r['pair']}", r["kappa"], S + "expert_kappa.csv",
            f"pair={r['pair']}")
    pairs = kp[kp.pair != "mean"].kappa
    add("expert/kappa/min", float(pairs.min()), S + "expert_kappa.csv",
        "min over pairs")
    add("expert/kappa/max", float(pairs.max()), S + "expert_kappa.csv",
        "max over pairs")
    dr = read_csv(STATS / "expert_direction.csv").iloc[0]
    for col, v in dr.items():
        add(f"expert/direction/{col}", v, S + "expert_direction.csv",
            f"col={col}")
    cov = pd.read_csv(STATS / "expert_coverage.csv", encoding="utf-8",
                      float_precision="round_trip")
    for part, sub in cov.groupby("part"):
        add(f"expert/coverage/{part}/n", len(sub),
            S + "expert_coverage.csv", f"part={part},rows")
        for status in ("same direction", "opposite direction", "not rated"):
            add(f"expert/coverage/{part}/{status.split()[0]}",
                int((sub.status == status).sum()),
                S + "expert_coverage.csv", f"part={part},status={status}")
    nr = cov[(cov.part == "rule") & (cov.status == "not rated")]
    add("expert/coverage/rule/not_negative", int((nr.weight < 0).sum()),
        S + "expert_coverage.csv", "part=rule,status=not rated,weight<0")
    add("expert/coverage/top5/n_positive",
        int((cov[cov.part == "top5"].weight > 0).sum()),
        S + "expert_coverage.csv", "part=top5,weight>0")
    labels = json.loads((ROOT / "data" / "tcm" / "piwei_syndrome"
                         / "label_names.json").read_text(encoding="utf-8"))
    sy = pd.read_csv(STATS / "expert_syndromes.csv", encoding="utf-8",
                     float_precision="round_trip").set_index("syndrome")
    for i, name in enumerate(labels):
        for col in ("mean", "agree"):
            add(f"expert/syndrome/{i}/{col}", float(sy.loc[name, col]),
                S + "expert_syndromes.csv", f"syndrome={name},col={col}")


# ------------------------------------------------------------------ format
def _num(x, nd):
    s = f"{x:.{nd}f}"
    return f"${s}$" if s.startswith("-") else s


def _sci(p):
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def fmt(v, spec):
    if isinstance(v, str):
        return v
    if spec in ("", "raw"):
        return str(int(v)) if float(v).is_integer() else _num(v, 4)
    if spec == "int":
        return str(int(round(v)))
    if spec == "w":                                 # 0-10 as an English word
        words = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                 "eight", "nine", "ten")
        assert float(v).is_integer() and 0 <= v <= 10, v
        return words[int(v)]
    if spec == "g":                                 # shortest repr, e.g. cut points
        s = np.format_float_positional(float(v), trim="-")
        return f"${s}$" if s.startswith("-") else s
    if re.fullmatch(r"d\d", spec):
        return _num(v, int(spec[1]))
    if re.fullmatch(r"s\d", spec):
        return f"${v:+.{int(spec[1])}f}$"
    if re.fullmatch(r"a\d", spec):
        return f"{abs(v):.{int(spec[1])}f}"
    if spec in ("pct0", "pct1"):
        return f"{v * 100:.{int(spec[-1])}f}\\%"
    if spec == "sci":
        return f"${_sci(v)}$" if v < 1e-3 else f"${v:.3f}$"
    if spec == "p":
        if v < 1e-3:
            return f"$p={_sci(v)}$"
        return f"$p={np.format_float_positional(v, precision=2, unique=False, fractional=False, trim='k')}$"
    if spec == "plt":
        if v >= 1e-3:
            raise ValueError("plt needs p < 0.001")
        return f"$p<10^{{{math.ceil(math.log10(v))}}}$"
    if spec == "star":
        return ("$^{***}$" if v < 1e-3 else "$^{**}$" if v < 1e-2
                else "$^{*}$" if v < 0.05 else "")
    raise ValueError(spec)


VAL = re.compile(r"\\val\{([^}@]+)(?:@([^}]*))?\}")


def strip_comments(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def render(tex_text, reg=None):
    """Resolve every \\val in the manuscript text.

    Returns (numbers.tex content, ledger rows, unknown keys)."""
    reg = build() if reg is None else reg
    tex = strip_comments(tex_text)
    used = sorted(set(VAL.findall(tex)))
    missing = sorted({k for k, _ in used if k not in reg})
    lines = ["% Generated by analysis/paper_numbers.py. Do not edit.",
             "% Every value is traceable in outputs/paper_number_ledger.csv"]
    ledger = []
    for k, spec in used:
        if k in missing:
            continue
        v, src, loc = reg[k]
        s = fmt(v, spec or "")
        name = f"{k}@{spec}" if spec else k
        lines.append(f"\\expandafter\\def\\csname val@{name}\\endcsname"
                     f"{{{s}}}")
        ledger.append(dict(key=k, format=spec or "", text=s, value=v,
                           source=src, locator=loc))
    return "\n".join(lines) + "\n", ledger, missing


def main(argv):
    tex_paths = [Path(a) for a in argv[:-1]]
    out_path = Path(argv[-1])
    reg = build()
    content, ledger, missing = render(
        "\n".join(t.read_text(encoding="utf-8") for t in tex_paths), reg)
    if missing:
        print("unknown keys:\n  " + "\n  ".join(missing))
        sys.exit(1)
    used = ledger
    out_path.write_text(content, encoding="utf-8", newline="\n")
    pd.DataFrame(ledger).to_csv(OUT / "paper_number_ledger.csv", index=False, lineterminator="\n")
    pd.DataFrame([dict(key=k, value=v[0], source=v[1], locator=v[2])
                   for k, v in sorted(reg.items())]).to_csv(
        OUT / "number_registry.csv", index=False, lineterminator="\n")
    print(f"{len(used)} distinct values used, registry {len(reg)} keys")


if __name__ == "__main__":
    main(sys.argv[1:])
