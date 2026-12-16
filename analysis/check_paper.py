# -*- coding: utf-8 -*-
"""Consistency checks between a manuscript folder and this package.

    python analysis/check_paper.py <paper_dir>

1. every table read by the manuscript is a generated table and equals its
   file in outputs/tables
2. the generated figures in <paper_dir>/figs equal their sources in outputs/
3. <paper_dir>/numbers_en.tex equals what paper_numbers.py renders now, and
   the manuscript uses no unknown \\val key
4. qualitative statements of the manuscript hold in the statistics (each
   check names the sentence it belongs to, and that sentence must be present)
5. protocol facts stated in the manuscript hold in the data and result files
6. labels, references, citations, inputs and graphics resolve, and refs.bib
   holds exactly the cited entries

Run analysis/run_all.py first. Exit status 1 if any check fails.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import paper_numbers as pn
from common import (ABL_ARMS, BASELINES, CLASSIC, DATA, FOUND, METRICS,
                    OURS_COL, OUT, RESULTS, ROOT, STATS, TABLES,
                    TARGETED_ARMS, TCM_DATA, TCM_DS, TCM_RESULTS,
                    TCM_WEIGHTS, UNTUNED, read_csv)
from sync_paper import FIGURES, MAIN, NUMBERS
from weight_tables import MATCHED

FAIL = []
N_OK = [0]


def fail(msg):
    FAIL.append(msg)
    print("  FAIL", msg)


def ok(msg):
    N_OK[0] += 1
    print("  ok  ", msg)


def check(desc, cond):
    (ok if cond else fail)(desc)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plain(tex):
    """manuscript text without comments, whitespace normalised"""
    return " ".join(pn.strip_comments(tex).split())


# ------------------------------------------------------------------ claims
def claims(R, text):
    """Statements of the manuscript checked against the statistics.

    Every claim carries an anchor, a fragment of the sentence it checks; a
    missing anchor is a failure, so the list cannot drift from the text.
    """
    def V(key):
        return R[key][0]

    def claim(anchor, cond, desc=None):
        if " ".join(anchor.split()) not in text:
            fail(f"claim sentence not found in the manuscript: {anchor[:70]}")
            return
        (ok if cond else fail)(desc or anchor[:90])

    def sig(key):
        return V(key) < 0.05

    # main comparison, DASDE-Net against baseline a on metric m: higher (+1),
    # lower (-1) or not significantly different (0), Holm-adjusted
    def split(m, a):
        return (0 if not sig(f"main/{m}/{a}/holm")
                else 1 if V(f"main/{m}/{a}/gain") > 0 else -1)

    def dset(m, a):
        return (0 if not sig(f"main/{m}/{a}/ds_holm")
                else 1 if V(f"main/{m}/{a}/gain") > 0 else -1)

    def tcm(m, a):
        return (0 if not sig(f"tcm/main/{m}/{a}/holm")
                else 1 if V(f"tcm/main/{m}/{a}/gain") > 0 else -1)

    n_base = len(BASELINES)
    gb4 = ["catboost", "gradient_boosting", "xgboost", "lightgbm"]
    ranks = {a: V(f"rank/{a}/avg") for a in BASELINES}
    order = sorted(ranks, key=ranks.get)
    # DASDE-Net has the second-lowest average rank, after Kumo-Tabular
    second = (order[0] == "kumo"
              and ranks["kumo"] < V("rank/ours/avg") < ranks[order[1]])
    tie_found = all(dset("macro_f1", a) == 0 for a in FOUND)
    gmean_split = all(split("gmean", a) == 1 for a in BASELINES)
    gmean_ds = [a for a in BASELINES if dset("gmean", a) != 1] == ["kumo"]
    tcm_counts = (V("tcm/main/macro_f1/all/lose")
                  + V("tcm/main/macro_f1/all/tie") + 2 == n_base
                  and sorted(a for a in BASELINES
                             if tcm("macro_f1", a) == -1)
                  == ["kumo", "tabicl"])
    # class-weighted baselines and prior-corrected foundation models
    n_cw = V("cw/ours/gmean/n_arms")
    pc_all = (V("pc/ours-pc/gmean/n_lose") == V("pc/ours-pc/bal_acc/n_lose")
              == len(FOUND) and V("pc/ours-pc/macro_f1/n_lose") == 0)
    cw_most = (V("cw/ours/gmean/n_lose") == V("cw/ours/bal_acc/n_lose")
               > n_cw / 2 and V("cw/ours/macro_f1/n_lose") == 0)
    expert_main = (sig("expert/mean/target_vs_flipped/p")
                   and V("expert/mean/target/mean")
                   > V("expert/mean/flipped/mean")
                   and V("expert/mean/target_vs_flipped/delta") > 0)
    kept = (V("expert/direction/target_kept") == V("expert/mean/target/n")
            and V("expert/direction/flipped_kept")
            == V("expert/mean/flipped/n"))

    # ---------------------------------------------- abstract, introduction
    claim("DASDE-Net has the second-lowest average macro-F1 rank at default "
          "operating points, after pretrained Kumo-Tabular",
          second and tie_found and split("macro_f1", "kumo") == -1
          and dset("macro_f1", "kumo") == 0)
    claim("All five foundation models have significantly higher accuracy, "
          "weighted F1, AUROC, and AUPRC under the same split-level tests, "
          "whereas DASDE-Net has significantly higher G-mean than all five",
          gmean_split and gmean_ds
          and V("main/gmean/all/ds_lose") == n_base - 1
          and all(split(m, a) == -1 for a in FOUND
                  for m in ("accuracy", "auroc"))
          and V("cw/ours/gmean/n_lose") + V("pc/ours-pc/gmean/n_lose")
          > (n_cw + len(FOUND)) / 2)
    claim("its macro-F1 significantly exceeds that of "
          "\\val{tcm/main/macro_f1/all/lose} of \\val{bench/n_rivals} baselines "
          "in split-level tests", tcm_counts)
    claim("In the ablations, removing cumulative encoding, the distribution "
          "branch, or two-stage training lowered macro-F1",
          all(V(f"abl/{a}/macro_f1/delta") < 0 and sig(f"abl/{a}/macro_f1/p")
              for a in ("A_off", "B_off", "C_off", "A4_oh")))
    claim("blinded TCM clinicians rated \\val{expert/mean/target/n@int} of its "
          "weight directions significantly above direction-reversed controls.",
          expert_main and kept)
    # stated in RQ1
    claim("All five foundation models have significantly higher accuracy, "
          "weighted F1, AUROC, and AUPRC under the same split-level tests",
          all(V(f"main/{m}/{a}/gain") < 0 and split(m, a) == -1
              for a in FOUND for m in ("accuracy", "auroc")))
    # stated in RQ5
    claim("A simple prior correction therefore moves the foundation models to "
          "an operating point with higher G-mean",
          V("pc/ours-pc/gmean/n_lose") == len(FOUND))
    claim("follows only that of the pretrained foundation model Kumo-Tabular "
          "\\citep{qu2026kumotabular}, and no "
          "foundation model differs significantly from DASDE-Net in macro-F1 at "
          "the dataset level.",
          second and tie_found and split("macro_f1", "kumo") == -1)
    claim("such tables agree with the model's class for "
          "\\val{wtab/all/matched/agree@pct1} of test observations. Three "
          "blinded clinicians rated the directions of "
          "\\val{expert/mean/target/n@int} of these symptom weights "
          "significantly above "
          "direction-reversed controls.", expert_main and kept)
    claim("and remain significant except against Kumo-Tabular (Holm-adjusted "
          "\\val{main/gmean/kumo/ds_holm@p})",
          gmean_split and gmean_ds
          and all(split(m, a) == -1 for a in FOUND
                  for m in ("accuracy", "auroc", "auprc")))
    claim("the same configuration has a significantly higher macro-F1 than "
          "\\val{tcm/main/macro_f1/all/lose} of the \\val{bench/n_rivals} "
          "baselines in split-level tests", tcm_counts)
    claim("Dividing the probabilities of the foundation models by the "
          "training class frequencies raises the G-mean and balanced accuracy "
          "of all five above those of DASDE-Net", cw_most and pc_all)

    # ---------------------------------------------------------------- RQ1
    claim("which is significantly higher than that of "
          "\\val{main/macro_f1/all/lose} of the \\val{bench/n_rivals} "
          "baselines in the split-level tests after Holm correction",
          [a for a in BASELINES if split("macro_f1", a) != 1] == ["kumo"]
          and V("main/macro_f1/all/lose") == n_base - 1)
    cgain = {a: V(f"main/macro_f1/{a}/gain") for a in CLASSIC}
    claim("Its gains over the four strongest task-trained baselines, "
          "CatBoost, GradientBoosting, XGBoost, and LightGBM, range from",
          set(sorted(cgain, key=cgain.get)[:4]) == set(gb4)
          and min(gb4, key=cgain.get) == "catboost"
          and max(gb4, key=cgain.get) == "lightgbm"
          and all(split("macro_f1", a) == 1 for a in gb4))
    claim("of the \\val{bench/n_classic} task-trained baselines, including "
          "these four. The exception is EBM, with a mean difference of",
          [a for a in CLASSIC if dset("macro_f1", a) != 1] == ["ebm"]
          and dset("macro_f1", "ebm") == 0
          and V("main/macro_f1/classic/ds_lose") == len(CLASSIC) - 1)
    f4 = ["tabpfn3", "tabpfn35", "tabicl", "tabdpt"]
    fgain = {a: V(f"main/macro_f1/{a}/gain") for a in f4}
    claim("range from \\val{main/macro_f1/tabicl/gain@s4} for TabICLv2 to "
          "\\val{main/macro_f1/tabdpt/gain@s4} and are significant at the "
          "split level",
          sorted(FOUND) == sorted(f4 + ["kumo"])
          and min(fgain, key=fgain.get) == "tabicl"
          and max(fgain, key=fgain.get) == "tabdpt"
          and all(split("macro_f1", a) == 1 for a in f4))
    claim("Kumo-Tabular has a slightly higher mean macro-F1, a difference of "
          "\\val{main/macro_f1/kumo/gain@s4}, and is significantly higher at "
          "the split level",
          -0.001 < V("main/macro_f1/kumo/gain") < 0
          and split("macro_f1", "kumo") == -1)
    claim("None of these five differences is significant at the dataset "
          "level.", tie_found and len(FOUND) == 5)
    claim("All five foundation models have significantly higher accuracy, "
          "weighted F1, AUROC, and AUPRC under the same split-level tests, "
          "whereas DASDE-Net has significantly higher G-mean than all five and "
          "higher balanced accuracy than all except Kumo-Tabular.",
          all(split(m, a) == -1 for a in FOUND
              for m in ("accuracy", "weighted_f1", "auroc", "auprc"))
          and all(split("gmean", a) == 1 for a in FOUND)
          and [a for a in FOUND if split("bal_acc", a) != 1] == ["kumo"]
          and split("bal_acc", "kumo") == 0)
    fg = {a: V(f"main/gmean/{a}/gain") for a in FOUND}
    claim("and remain significant except against Kumo-Tabular (Holm-adjusted "
          "\\val{main/gmean/kumo/ds_holm@p})",
          [a for a in FOUND if dset("gmean", a) != 1] == ["kumo"]
          and dset("gmean", "kumo") == 0 and min(fg, key=fg.get) == "kumo")
    claim("whereas those in balanced accuracy and weighted F1 are not "
          "significant (released statistics).",
          all(dset(m, a) == 0 for a in FOUND
              for m in ("bal_acc", "weighted_f1")))
    claim("Every task-trained baseline has significantly lower G-mean than "
          "DASDE-Net at both levels and significantly lower balanced accuracy "
          "at the split level.",
          all(split("gmean", a) == dset("gmean", a) == 1 for a in CLASSIC)
          and all(split("bal_acc", a) == 1 for a in CLASSIC))
    claim("At the dataset level, no task-trained baseline has a "
          "significantly higher score on any metric.",
          all(dset(m, a) >= 0 for a in CLASSIC for m in METRICS))
    claim("Kumo-Tabular has the lowest average macro-F1 rank, "
          "\\val{rank/kumo/avg@d2}, followed by DASDE-Net at "
          "\\val{rank/ours/avg@d2} and TabICLv2 at",
          second and order[1] == "tabicl")
    # one data set (analcatdata_authorship) has a tied highest mean and no
    # winner, so the wins add up to one less than the number of data sets
    claim("DASDE-Net has the highest mean macro-F1 on \\val{rank/ours/champ} "
          "datasets, more than any other model, compared with",
          V("rank/ours/champ") > max(V(f"rank/{a}/champ") for a in BASELINES)
          and V("rank/kumo/champ")
          == max(V(f"rank/{a}/champ") for a in BASELINES)
          and V("rank/ours/champ") + sum(V(f"rank/{a}/champ")
                                         for a in BASELINES)
          == V("bench/n_ds") - 1)
    claim("one dataset with a tied highest mean counts for no model",
          V("rank/ours/champ") + sum(V(f"rank/{a}/champ") for a in BASELINES)
          == V("bench/n_ds") - 1)
    cd = V("fried/macro_f1/CD")
    claim("lower-ranked models but not from the others, including "
          "Kumo-Tabular",
          V("rank/ours/avg") - ranks["kumo"] < cd
          and sum(r - V("rank/ours/avg") > cd for r in ranks.values())
          == V("fried/n_beyond_cd"))
    claim("the fixed configuration has a higher mean macro-F1 than "
          "every task-trained baseline, significantly so for "
          "\\val{main/macro_f1/classic/ds_lose} of the \\val{bench/n_classic} "
          "at the dataset level, and the highest mean G-mean of the "
          "\\val{bench/n_models} models",
          all(dset("macro_f1", a) >= 0 and split("macro_f1", a) == 1
              for a in CLASSIC)
          and gmean_split and tie_found
          and all(V(f"main/macro_f1/{a}/gain") > 0 for a in CLASSIC)
          and V("main/macro_f1/classic/ds_lose")
          == sum(dset("macro_f1", a) == 1 for a in CLASSIC)
          and all(V(f"main/gmean/{a}/gain") > 0 for a in BASELINES))
    n_t = V("effc/dasde_net/n")
    claim("The times of all models were recorded on the same "
          "\\val{effc/dasde_net/n} splits",
          all(V(f"effc/{a}/n") == n_t for a in BASELINES))
    claim("DASDE-Net's mean is below those of the XGBoost, LightGBM, and "
          "RandomForest workflows",
          all(V("effc/dasde_net/sec_mean") < V(f"effc/{a}/sec_mean")
              for a in ("xgboost", "lightgbm", "random_forest")))
    claim("takes less time than each of them on every one of these splits",
          all(V(f"effc/{a}/n_ours_faster") == n_t
              for a in ("xgboost", "lightgbm", "random_forest")))
    claim("whereas SVM has a lower median time and DecisionTree",
          V("effc/svm/sec_med") < V("effc/dasde_net/sec_med"))
    claim("EBM, fitted once at its defaults, is slower than DASDE-Net on "
          "\\val{effc/ebm/n_ours_faster@int} of the",
          V("effc/ebm/n_ours_faster") > n_t / 2)
    claim("DecisionTree, kNN, and NaiveBayes are faster on every split",
          all(V(f"effc/{a}/n_ours_faster") == 0
              for a in ("decision_tree", "knn", "naive_bayes")))
    claim("The foundation models and TabPack have shorter recorded GPU times "
          "on most splits",
          all(V(f"effc/{a}/n_ours_faster") < n_t / 2
              for a in FOUND + ["tabpack"]))

    # ---------------------------------------------------------------- RQ2
    claim("higher rarest-class F1 than all \\val{pcr/n_win} baselines under "
          "split-level Holm-corrected tests", V("pcr/n_win") == n_base)
    neg = {"win_loss": ["kumo", "tabpfn35"], "rrb": ["kumo"]}
    for col in ("win_loss", "rrb"):
        ev = {a: V(f"eff/macro_f1/{a}/{col}") for a in BASELINES}

    def stratum(m, s, a):
        b = f"strata/{m}/{s}/{a}/"
        return (0 if not sig(b + "p") or V(b + "conflict")
                else 1 if V(b + "delta") > 0 else -1)
    claim("are positive in all \\val{strata/macro_f1/xgboost/n_strata} "
          "reported strata and significant in "
          "\\val{strata/macro_f1/xgboost/n_sig_pos} of them for each of the "
          "three baselines.",
          all(V(f"strata/macro_f1/{a}/n_pos")
              == V(f"strata/macro_f1/{a}/n_strata") == 8
              and V(f"strata/macro_f1/{a}/n_sig_pos") == 7
              for a in ("xgboost", "gradient_boosting", "catboost")))
    want = dict(ir2_3=-1, ir3_10=1, ir10p=-1, n500m=0, n500_1000=-1,
                n1000p=0, binary=0, multiclass=-1)
    claim("Against Kumo-Tabular, the best-ranked foundation model, the "
          "\\val{strata/ir3_10/nsets} datasets with imbalance ratios from 3 "
          "to below 10 are the only group with significantly higher macro-F1",
          order[0] == "kumo"
          and all(stratum("macro_f1", s, "kumo") == v
                  for s, v in want.items()))
    claim("In the other seven strata, the macro-F1 difference from "
          "Kumo-Tabular is not significant in three (fewer than 500 "
          "observations, at least 1000 observations, and the binary tasks)",
          sorted(s for s in want if stratum("macro_f1", s, "kumo") == 0)
          == ["binary", "n1000p", "n500m"] and len(want) == 8)
    claim("and significantly negative in four (imbalance ratios from 2 to "
          "below 3, imbalance ratios of at least 10, 500 to below 1000 "
          "observations, and the multiclass tasks)",
          all(stratum("macro_f1", s, "kumo") == -1
              for s in ("ir2_3", "n500_1000", "multiclass", "ir10p")))
    for s in ("ir10p", "multiclass"):
        b = f"strata/gmean/{s}/kumo/"
    st = read_csv(STATS / "strata.csv")
    ct = read_csv(STATS / "controls.csv")
    pcs = read_csv(STATS / "prior_correction.csv")

    # ---------------------------------------------------------------- RQ3
    def arm(a, m, pre="abl"):
        b = f"{pre}/{a}/{m}/"
        return (0 if not sig(b + "p") else 1 if V(b + "delta") > 0 else -1)

    def others(a, skip, pre="abl"):
        return {arm(a, m, pre) for m in METRICS if m not in skip}

    def cls(a, b):
        return (0 if not sig(f"pcb/{a}/{b}/p")
                else 1 if V(f"pcb/{a}/{b}/delta") > 0 else -1)

    claim("remove A, B, and C alone or together or make one of "
          "\\val{abl/n_targeted} targeted changes",
          V("abl/n_arms") == len(ABL_ARMS) and V("abl/n_targeted")
          == len(TARGETED_ARMS) and len(ABL_ARMS) - len(TARGETED_ARMS) == 7)
    e_var = {a: V(f"ablE/{a}") for a in ABL_ARMS if a != "B3_only"}
    claim("and only accuracy does not change significantly. The more "
          "targeted A4 control",
          arm("A_off", "accuracy") == 0
          and others("A_off", ["accuracy"]) == {-1}
          and sig("abl/A_off/macro_f1/ds_p"))
    enc = ["A_off", "A1_gini", "A2_uq", "A3_step"]
    claim("with steps in A3 reduces macro-F1 and G-mean by",
          arm("A3_step", "macro_f1") == arm("A3_step", "gmean") == -1
          and arm("A3_step", "accuracy") == 1)
    claim("Gini-based cuts in A1 change each of the seven mean metrics by at "
          "most \\val{abl/A1_gini/max_abs@d4}, none of them significantly", others("A1_gini", []) == {0})
    claim("equal-frequency cuts in A2 significantly reduce only AUROC and "
          "AUPRC",
          others("A2_uq", ["auroc", "auprc"]) == {0}
          and arm("A2_uq", "auroc") == arm("A2_uq", "auprc") == -1)
    claim("Accuracy increases by \\val{abl/B_off/accuracy/delta@a4}, and "
          "AUROC does not change significantly.",
          arm("B_off", "macro_f1") == arm("B_off", "gmean") == -1
          and arm("B_off", "accuracy") == 1 and arm("B_off", "auroc") == 0
          and sig("abl/B_off/macro_f1/ds_p"))
    claim("The class-specific results show lower rarest-class recall, by "
          "\\val{pcb/B_off/rare/gain@a4}, and higher largest-class recall",
          cls("B_off", "rare") == -1 and cls("B_off", "major") == 1)
    claim("All \\val{abl/B1_rand/n_down_sig} metrics decrease",
          V("abl/B1_rand/n_down_sig") == len(METRICS))
    claim("Only accuracy changes significantly, by "
          "\\val{abl/B2_train/accuracy/delta@s4}",
          others("B2_train", ["accuracy"]) == {0}
          and arm("B2_train", "accuracy") == 1)
    claim("so the branch alone favors the rare classes too strongly",
          arm("B3_only", "macro_f1") == -1 and cls("B3_only", "rare") == 1
          and cls("B3_only", "major") == -1)
    claim("are close to those of B off. Together with A1, this indicates",
          all(abs(V(f"abl/AB1_nodist/{m}/delta")
                  - V(f"abl/B_off/{m}/delta")) < 0.001
              and arm("AB1_nodist", m) == -1 for m in ("macro_f1", "gmean")))
    claim("removes the hidden layers, leaving a linear layer on the segment "
          "coordinates and the branch, and lowers macro-F1",
          arm("N1_linear", "macro_f1") == arm("N1_linear", "gmean") == -1)
    claim("At 0.0625 and 0.125, macro-F1, balanced accuracy, and G-mean are "
          "all significantly lower than those of DASDE-Net",
          all(arm(a, m, "ctl") == -1 for a in ("la0625", "la125")
              for m in ("macro_f1", "bal_acc", "gmean")))
    claim("but none of these differences is significant at the dataset level. "
          "At 0.25,",
          not any(sig(f"ctl/{a}/{m}/ds_p") for a in ("la0625", "la125")
                  for m in ("macro_f1", "bal_acc", "gmean")))
    claim("At 0.25, macro-F1 does not differ significantly",
          arm("la25", "macro_f1", "ctl") == 0
          and arm("la25", "bal_acc", "ctl") == 1
          and arm("la25", "gmean", "ctl") == 1
          and arm("la25", "accuracy", "ctl") == -1)
    claim("A single network lowers all seven metrics",
          others("n1", [], "par") == {-1})
    four = ["macro_f1", "weighted_f1", "accuracy", "auroc"]
    claim("With 5 or 20 networks, no metric differs significantly",
          others("n5", [], "par") == others("n20", [], "par") == {0})
    claim("All metrics except accuracy decrease significantly",
          others("C_off", ["accuracy"]) == {-1}
          and arm("C_off", "accuracy") == 0)
    down4 = {m: abs(V(f"abl/C1_kd/{m}/delta"))
             for m in ("accuracy", "weighted_f1", "auroc", "auprc")}
    claim("Accuracy, weighted F1, AUROC, and AUPRC decline by "
          "\\val{abl/C1_kd/auroc/delta@a4} to "
          "\\val{abl/C1_kd/accuracy/delta@a4}, whereas macro-F1, balanced "
          "accuracy, and G-mean do not change significantly.",
          all(arm("C1_kd", m) == -1 for m in down4)
          and others("C1_kd", list(down4)) == {0}
          and round(min(down4.values()), 4) == round(down4["auroc"], 4)
          and max(down4, key=down4.get) == "accuracy")
    claim("with lower rarest-class recall and higher largest-class recall. "
          "It also lowers AUROC and AUPRC.",
          arm("C2_ema", "macro_f1") == arm("C2_ema", "gmean") == -1
          and cls("C2_ema", "rare") == -1 and cls("C2_ema", "major") == 1
          and arm("C2_ema", "auroc") == arm("C2_ema", "auprc") == -1)
    claim("whereas parameter averaging and the longer student training are "
          "associated mainly with the class-balance metrics",
          all(min(METRICS, key=lambda m: V(f"{k}/{m}/delta")) == "gmean"
              and sig(f"{k}/gmean/p") and sig(f"{k}/macro_f1/p")
              for k in ("abl/C2_ema", "par/m100")))

    def ix(pair, m, key="p"):
        b = f"ix/I/{pair}/{m}/"
        return (0 if not sig(b + key) else 1 if V(b + "value") > 0 else -1)
    balance = ("macro_f1", "bal_acc", "gmean")
    claim("All three pairwise contrasts are significantly positive for "
          "macro-F1, balanced accuracy, and G-mean.",
          all(ix(p, m) == 1 for p in ("AB", "AC", "BC") for m in balance))
    ds_ix = (all(ix(p, m, "ds_p") == 1 for p in ("AC", "BC")
                 for m in ("macro_f1", "gmean"))
             and all(ix("AB", m, "ds_p") == 0 for m in ("macro_f1", "gmean")))
    claim("but not for A and B (\\val{ix/I/AB/macro_f1/ds_p@p}", ds_ix)
    claim("the contrasts for B and C are significantly negative for accuracy",
          ix("BC", "accuracy") == ix("BC", "auroc") == -1)

    # ---------------------------------------------------------------- RQ4
    pa = read_csv(STATS / "parameters.csv")
    pl = read_csv(STATS / "parameters_plateau.csv").set_index("parameter")

    def substantial(a):
        return set(pa.metric[(pa.arm == a) & pa.substantial])
    claim("namely the number of internal folds, the soft-target weight, and "
          "the sharpening exponent, and the other",
          sorted(pl.index[pl.full_plateau.astype(str) == "True"])
          == ["C_inner_folds", "C_sharpen", "C_soft_mix"])
    mf = pa[(pa.metric == "macro_f1") & pa.substantial]
    claim("Macro-F1 changes substantially for \\val{par/n_macro} "
          "alternatives and is lower in each case",
          sorted(mf.arm) == ["d1", "dr0", "h128", "m100", "n1", "r05"]
          and bool((mf.delta < 0).all()))
    claim("the weight of the branch, the width and depth of the networks, "
          "dropout, the learning rate, and the epoch multiplier",
          sorted(pl.index[pl.gmean_trend == "up"])
          == ["B_ratio", "C_epoch_mult", "net_depth", "net_dropout",
              "net_lr", "net_width"])
    claim("The fixed values are therefore not the best observed values for "
          "G-mean; we retain them",
          all({"gmean", "accuracy"} <= substantial(a)
              and V(f"par/{a}/gmean/delta") > 0 > V(f"par/{a}/accuracy/delta")
              for a in ("r2",))
          and V("par/m100/gmean/delta") < 0 < V("par/m250/gmean/delta"))

    # ---------------------------------------------------------------- RQ5
    cw_arms = sorted(k.split("/")[2] for k in R
                     if k.startswith("cw/ours/") and
                     k.endswith("/macro_f1/holm"))

    def cw(a, m):
        b = f"cw/ours/{a}/{m}/"
        return (0 if not sig(b + "holm") else 1 if V(b + "delta") > 0 else -1)
    claim("improves baseline macro-F1 by",
          len(cw_arms) == 7 and V("cw/base/macro_f1/min") > 0)
    claim("DASDE-Net has significantly higher accuracy, weighted F1, and "
          "AUROC in all seven comparisons",
          all(cw(a, m) == 1 for a in cw_arms
              for m in ("accuracy", "weighted_f1", "auroc")))
    claim("against XGBoost, RandomForest, and ExtraTrees (a mean "
          "difference of",
          [a for a in cw_arms if cw(a, "macro_f1") == 0]
          == ["extra_trees_cw", "random_forest_cw", "xgboost_cw"]
          and V("cw/ours/macro_f1/n_lose") == 0)


    # prior-corrected foundation models
    def pc(line, a, m, col="holm"):
        b = f"pc/{line}/{a}/{m}/"
        return (0 if not sig(b + col) else 1 if V(b + "delta") > 0 else -1)
    claim("we divide the probabilities of each foundation model by the class "
          "frequencies of the outer training fold and renormalize",
          sorted(pcs[pcs.line == "ours-pc"].arm.unique()) == sorted(FOUND))
    claim("Unlike class weighting, which raised the macro-F1 of all seven "
          "baselines, it lowers the macro-F1 of TabPFN-3.5, TabDPT v1.2, and "
          "Kumo-Tabular significantly",
          all(V(f"cw/base/{a}/macro_f1/delta") > 0
              and sig(f"cw/base/{a}/macro_f1/p") for a in cw_arms)
          and sorted(a for a in FOUND if pc("pc-raw", a, "macro_f1", "p") == -1)
          == ["kumo", "tabdpt", "tabpfn35"]
          and all(pc("pc-raw", a, "macro_f1", "p") == 0
                  for a in ("tabpfn3", "tabicl"))
          and min(abs(V(f"pc/pc-raw/{a}/macro_f1/delta"))
                  for a in ("kumo", "tabdpt", "tabpfn35"))
          == abs(V("pc/pc-raw/tabpfn35/macro_f1/delta"))
          and max(abs(V(f"pc/pc-raw/{a}/macro_f1/delta"))
                  for a in ("kumo", "tabdpt", "tabpfn35"))
          == abs(V("pc/pc-raw/kumo/macro_f1/delta")))
    claim("the correction raises G-mean by",
          all(pc("pc-raw", a, m, "p") == 1 for a in FOUND
              for m in ("gmean", "bal_acc"))
          and all(pc("pc-raw", a, "accuracy", "p") == -1 for a in FOUND))
    claim("Against the corrected models, DASDE-Net has significantly higher "
          "accuracy in all five comparisons and macro-F1 in "
          "\\val{pc/ours-pc/macro_f1/n_win}, all except TabICLv2, but "
          "significantly lower G-mean, balanced accuracy, and AUROC in all "
          "five.",
          all(pc("ours-pc", a, "accuracy") == 1 for a in FOUND)
          and [a for a in FOUND if pc("ours-pc", a, "macro_f1") != 1]
          == ["tabicl"] and pc("ours-pc", "tabicl", "macro_f1") == 0
          and all(pc("ours-pc", a, m) == -1 for a in FOUND
                  for m in ("gmean", "bal_acc", "auroc")))
    claim("At the dataset level, its macro-F1 is significantly higher only "
          "than that of corrected TabDPT v1.2.",
          [a for a in FOUND if pc("ours-pc-ds", a, "macro_f1") != 0]
          == ["tabdpt"] and pc("ours-pc-ds", "tabdpt", "macro_f1") == 1)
    claim("A simple prior correction therefore moves the foundation models to "
          "an operating point with higher G-mean and lower accuracy than "
          "DASDE-Net", pc_all and gmean_split
          and all(pc("ours-pc", a, "accuracy") == 1 for a in FOUND))

    # ---------------------------------------------------------------- RQ6
    claim("which are at floating-point precision",
          V("wcase/public/err_max") < 1e-12 and V("wcase/tcm/err_max") < 1e-12
          and V("wcase/public/n_splits") == V("bench/n_splits")
          and V("wcase/tcm/n_splits") == V("tcm/n_splits"))
    claim("On average, the class with the highest mean score is the "
          "predicted class for \\val{wcase/public/score_agree@pct1} of the "
          "benchmark and",
          min(V("wcase/public/score_agree"), V("wcase/tcm/score_agree"))
          > 0.99)
    cand = read_csv(STATS / "weight_candidates.csv")
    raw = read_csv(RESULTS / "weights" / "candidates_s0_4.csv")
    claim("candidate tables on the test folds of seeds 0 through 4 by a rule "
          "fixed beforehand",
          len(cand) == V("wtab/cand/n") == 44
          and list(cand.table[cand.chosen]) == [MATCHED]
          and set(raw.k // 3) == {0, 1, 2, 3, 4}
          and set(raw.ds) == set(read_csv(ROOT / "data"
                                          / "datasets.csv").dataset))
    claim("on \\val{wtab/ds/min_name} to more than 99.9\\%.",
          V("wtab/ds/max") > 0.999)
    claim("so its weights cannot stand for the whole model",
          max(V("wtab/all/branch/agree"), V("wtab/tcm/branch/agree")) < 0.8)
    claim("We use the table to summarize the model and not as a classifier.",
          V("wvs/model/macro_f1/delta") < 0 and sig("wvs/model/macro_f1/ds_p"))
    claim("On the TCM splits, however, the table scores significantly higher "
          "than DASDE-Net on every metric except AUROC",
          all(V(f"wvst/{m}/delta") > 0 and sig(f"wvst/{m}/p")
              for m in METRICS if m != "auroc")
          and not sig("wvst/auroc/p"))
    for ds in ("ilpd", "thyroid-new"):
        b = f"wcs/datasets/{ds}/"
        claim("Test macro-F1 values are "
              "\\val{wcs/datasets/ilpd/test_fold/macro_f1@d4} and "
              "\\val{wcs/datasets/thyroid-new/test_fold/macro_f1@d4}",
              V(b + "test_fold/macro_f1_diff") == 0
              and V(b + "test_fold/accuracy_diff") == 0
              and V(b + "e_star") == V(b + "e_star_release"),
              f"{ds}: retrained model equals the main-run record")

    def row(ds, i, cls_, feat):
        b = f"wtop/{ds}_top_weights/{i}/"
        return V(b + "class_name") == cls_ and V(b + "feature") == feat
    t = "wtop/thyroid-new_top_weights/"
    claim("In thyroid-new, total thyroxine above",
          row("thyroid-new", 5, "Hyperthyroid", "Total T4")
          and row("thyroid-new", 0, "Normal", "Total T4")
          and row("thyroid-new", 11, "Hypothyroid", "Total T4")
          and V(t + "5/lower") == V(t + "0/lower")
          and V(t + "5/weight") > 0 > V(t + "0/weight")
          and V(t + "11/weight") > 0)
    claim("In ilpd, direct bilirubin above",
          row("ilpd", 0, "Liver patient", "DB")
          and row("ilpd", 1, "Liver patient", "ALT")
          and min(V("wtop/ilpd_top_weights/0/weight"),
                  V("wtop/ilpd_top_weights/1/weight")) > 0)
    claim("because the weights of the other class are their negatives",
          all(V(f"wtop/ilpd_top_weights/{i}/row")
              == V(f"wtop/ilpd_top_weights/{i + 5}/row")
              and V(f"wtop/ilpd_top_weights/{i}/weight")
              == -V(f"wtop/ilpd_top_weights/{i + 5}/weight")
              for i in range(5)))
    s = "wseg/thyroid-new_segment_table/"

    # ---------------------------------------------------------------- RQ7
    higher = [a for a in BASELINES if tcm("macro_f1", a) == 1]
    claim("with the smallest of these gains, "
          "\\val{tcm/main/macro_f1/xgboost/gain@d4}, against XGBoost",
          len(higher) == V("tcm/main/macro_f1/all/lose")
          and min(higher, key=lambda a: V(f"tcm/main/macro_f1/{a}/gain"))
          == "xgboost")
    ties = ["ebm", "gradient_boosting", "logistic_regression", "tabpfn35"]
    claim("are significantly higher than that of DASDE-Net (Holm-adjusted "
          "\\val{tcm/main/macro_f1/kumo/holm@p} and "
          "\\val{tcm/main/macro_f1/tabicl/holm@p})", tcm_counts)
    trk = {a: V(f"tcm/rank/{a}/avg") for a in BASELINES}
    tord = sorted(trk, key=trk.get)
    fifth = (tord[:4] == ["kumo", "tabicl", "tabpfn35", "ebm"]
             and trk["ebm"] < V("tcm/rank/ours/avg") < trk[tord[4]])
    claim("and \\val{tcm/rank/ours/avg@d2} for DASDE-Net, behind TabPFN-3.5 "
          "and EBM as well.", fifth)
    claim("Kumo-Tabular is significantly higher on all seven metrics.",
          len(METRICS) == 7 and all(tcm(m, "kumo") == -1 for m in METRICS))
    claim("are significantly higher than those of "
          "\\val{tcm/main/auroc/all/lose} baselines, all except Kumo-Tabular "
          "and TabICLv2",
          all(tcm(m, a) == (0 if a == "tabicl" else -1 if a == "kumo" else 1)
              for m in ("auroc", "auprc") for a in BASELINES)
          and V("tcm/main/auroc/all/lose") == V("tcm/main/auprc/all/lose")
          == n_base - 2)
    claim("and significantly lower than that of Kumo-Tabular and TabICLv2, "
          "\\val{tcm/pcr/kumo/mean@d4} and \\val{tcm/pcr/tabicl/mean@d4}",
          all(sig(f"tcm/pcr/{a}/holm") and V(f"tcm/pcr/{a}/gain") < 0
              for a in ("kumo", "tabicl"))
          and V("tcm/pcr/n_lose") == 2
          and V("tcm/pcr/n_win") + V("tcm/pcr/n_tie") + 2 == n_base)
    # sensitivity analyses (analysis/robustness.py)
    METS = ("macro_f1", "gmean", "accuracy", "auroc", "auprc", "weighted_f1",
            "bal_acc", "rare_f1")

    def rob(prefix, a):
        return (0 if V(f"{prefix}/{a}/holm") >= 0.05
                else 1 if V(f"{prefix}/{a}/delta") > 0 else -1)

    claim("On the remaining \\val{robust/nasa/n_ds} datasets, the average "
          "macro-F1 rank of DASDE-Net, \\val{robust/nasa/rank/ours/avg@d2}, "
          "follows those of Kumo-Tabular and TabICLv2",
          V("robust/nasa/n_ds") == V("bench/n_ds") - 5
          and V("robust/nasa/rank/kumo/pos") == 1
          and V("robust/nasa/rank/tabicl/pos") == 2
          and V("robust/nasa/rank/ours/pos") == 3)
    # the difference from TabICLv2 changes sign, that from Kumo-Tabular,
    # already negative on all data sets, becomes more negative
    claim("its dataset-level macro-F1 is significantly higher than that "
          "of \\val{robust/nasa/macro_f1/classic/higher} of the "
          "\\val{bench/n_classic} task-trained baselines",
          V("robust/nasa/macro_f1/classic/higher")
          < V("main/macro_f1/classic/ds_lose")
          and V("robust/nasa/gmean/classic/higher")
          < V("main/gmean/classic/ds_lose")
          and V("robust/nasa/macro_f1/lower") == 0
          and V("robust/nasa/gmean/lower") == 0)
    claim("Leaving out any single dataset keeps DASDE-Net second after "
          "Kumo-Tabular in average rank",
          V("robust/lodo/ours/pos_min") == V("robust/lodo/ours/pos_max") == 2
          and V("robust/lodo/n_first_kumo") == V("bench/n_ds"))
    claim("the difference remains significant against "
          "\\val{robust/rare_ds/classic/higher} of the \\val{bench/n_classic} "
          "task-trained baselines but against none of the foundation models",
          V("robust/rare_ds/found/higher") == 0
          and V("robust/rare_ds/lower") == 0
          and V("robust/rare_ds/higher") == V("robust/rare_ds/classic/higher")
          and all(rob("robust/rare_ds", a) == 0 for a in FOUND))
    claim("a difference that one dataset largely determines",
          V("strata/macro_f1/ir3_10/kumo/top_ds_delta")
          > V("strata/macro_f1/ir3_10/kumo/delta")
          > V("robust/strata/macro_f1/ir3_10/kumo/without_top") > 0
          and V("strata/macro_f1/ir3_10/kumo/n_lower")
          > V("strata/macro_f1/ir3_10/kumo/n_higher")
          and V("strata/macro_f1/ir3_10/kumo/p") < 0.05)
    lowest = sorted(BASELINES, key=lambda a: V(f"tcm/main/macro_f1/{a}/mean"))
    claim("\\val{robust/tcm/macro_f1/higher} of the "
          "\\val{tcm/main/macro_f1/all/lose} macro-F1 gains remain significant, "
          "those over the baselines with the lowest mean macro-F1",
          sorted(a for a in BASELINES if rob("robust/tcm/macro_f1", a) == 1)
          == sorted(lowest[:V("robust/tcm/macro_f1/higher")])
          and V("robust/tcm/ratio") == 0.5)
    claim("as do the rarest-class F1 gains over kNN and NaiveBayes",
          sorted(a for a in BASELINES if rob("robust/tcm/rare_f1", a) == 1)
          == ["knn", "naive_bayes"]
          and V("robust/tcm/rare_f1/higher") == 2)
    claim("and no baseline is significantly higher than DASDE-Net on any "
          "metric",
          all(V(f"robust/tcm/{m}/lower") == 0 for m in METS)
          and all(V(f"robust/tcm/macro_f1/{a}/p") >= 0.05
                  for a in ("kumo", "tabicl")))
    # the finding counts of the TCM weight table run over all cases: some
    # exceed the size of the syndrome in whose row they stand
    claim("Parentheses give the number of cases, among all \\val{tcm/n}, of "
          "each syndrome and of each finding.",
          V("tcmtop/0/1/n") == V("robust/tcmcount/venule_pale/n")
          and all(V(f"tcmtop/{i}/{r}/n") <= V("tcm/n") for i in range(5)
                  for r in range(1, 6))
          and any(V(f"tcmtop/{i}/{r}/n") > V(f"tcm/class/{i}/n")
                  for i in range(5) for r in range(1, 6)))
    claim("Of the resulting \\val{tcm/n} cases, \\val{tcm/class/0/n}, "
          "\\val{tcm/class/1/n}, \\val{tcm/class/2/n}, \\val{tcm/class/3/n}, and "
          "\\val{tcm/class/4/n} belong to the five syndromes",
          sum(V(f"tcm/class/{i}/n") for i in range(5)) == V("tcm/n"))
    claim("It is recorded in \\val{robust/tcmcount/venule_pale/n} cases, all "
          "of spleen-stomach weakness",
          V("tcmtop/0/1/row") == "症状：指纹颜色浅（有）"
          and V("tcmtop/0/1/n") == V("robust/tcmcount/venule_pale/n")
          == V("robust/tcmcount/venule_pale/by_class/0")
          == V("robust/tcmcount/venule_pale/age_recorded")
          + V("robust/tcmcount/venule_pale/age_not_recorded")
          and V("robust/tcmcount/venule_pale/age_max") < 14)
    # class-weighted ExtraTrees is the only class-weighted control with a
    # higher (not significantly) mean macro-F1 than DASDE-Net
    cw_arms7 = ["decision_tree", "extra_trees", "lightgbm",
                "logistic_regression", "random_forest", "svm", "xgboost"]
    et_only = ([a for a in cw_arms7
                if V(f"cw/ours/{a}_cw/macro_f1/delta") < 0] == ["extra_trees"]
               and -0.005 < V("cw/ours/extra_trees_cw/macro_f1/delta") < 0
               and V("cw/ours/extra_trees_cw/macro_f1/holm") >= 0.05)
    best_both = (V("main/macro_f1/ours/mean") > max(V(f"main/macro_f1/{a}/mean") for a in CLASSIC)
           and V("op/rank/bench/tuned/dasde_net/mean")
           > max(V(f"op/rank/bench/tuned/{a}/mean") for a in CLASSIC if a != "svm"))
    claim("(a mean difference of "
          "\\val{cw/ours/extra_trees_cw/macro_f1/delta@s4} from weighted "
          "ExtraTrees)", et_only)
    claim("At matched operating points on the benchmark, DASDE-Net thus still "
          "has a higher mean macro-F1 than every task-trained baseline",
          best_both)
    claim("DASDE-Net had a higher mean macro-F1 than each task-trained "
          "baseline of the main comparison, both at default operating points",
          best_both)
    claim("DASDE-Net had a higher mean macro-F1 than each of the task-trained "
          "baselines, which learn only from the target data, both at default "
          "operating points", best_both)
    # ------------------------------------------- matched operating points
    OPC = [a for a in CLASSIC if a != "svm"]

    def opx(level, m, a):
        return (0 if V(f"op/{level}/{m}/{a}/holm") >= 0.05
                else 1 if V(f"op/{level}/{m}/{a}/delta") > 0 else -1)

    def not_higher(level, m, arms):
        return [a for a in arms if opx(level, m, a) != 1]

    best_task_default = (V("main/macro_f1/ours/mean")
                         > max(V(f"main/macro_f1/{a}/mean") for a in CLASSIC))
    best_task_tuned = (V("op/rank/bench/tuned/dasde_net/mean")
                       > max(V(f"op/rank/bench/tuned/{a}/mean") for a in OPC))
    three_higher = ([a for a in FOUND if opx("ds", "macro_f1", a) == -1]
                    == [a for a in FOUND if a in ("tabpfn35", "tabicl",
                                                  "kumo")])
    gm_ba_ebm = all(not_higher("ds", m, OPC) == ["ebm"]
                    for m in ("gmean", "bal_acc"))
    tcm_w_higher = [a for a in BASELINES
                    if V(f"tcm/main/macro_f1/{a}/holm") < 0.05
                    and V(f"tcm/main/macro_f1/{a}/gain") > 0]
    tcm_w_lower = [a for a in BASELINES
                   if V(f"tcm/main/macro_f1/{a}/holm") < 0.05
                   and V(f"tcm/main/macro_f1/{a}/gain") < 0]
    tcm_t_higher = [a for a in BASELINES
                    if rob("robust/tcm/macro_f1", a) == 1]
    ranked = sorted(["ours"] + BASELINES, key=lambda a: V(f"rank/{a}/avg"))
    n_tuned_ok = V("bench/n_classic_tuned") == len(CLASSIC) - len(UNTUNED)
    claim("one fixed configuration, without per-dataset hyperparameter tuning, "
          "has higher mean macro-F1 than all \\val{bench/n_classic} "
          "task-trained baselines, \\val{bench/n_classic_tuned} of them tuned "
          "on every training fold",
          best_task_default and best_task_tuned and n_tuned_ok
          and set(UNTUNED) <= set(CLASSIC))
    claim("At default operating points, the differences are significant for "
          "\\val{main/macro_f1/classic/ds_lose} in dataset-level tests, and "
          "its G-mean significantly exceeds that of all "
          "\\val{bench/n_classic}",
          V("main/macro_f1/classic/ds_lose")
          == sum(dset("macro_f1", a) == 1 for a in CLASSIC)
          and V("main/gmean/classic/ds_lose") == V("bench/n_classic"))
    # DASDE-Net is fitted with one configuration; the searched baselines are
    # counted against the list of untuned ones
    for anchor in ("\\val{bench/n_classic_tuned} of these baselines are tuned "
                   "with \\val{proto/tpe_trials} search trials on every outer "
                   "training fold",
                   "\\val{bench/n_classic_tuned} of these baselines were tuned "
                   "on every outer training fold",
                   "the hyperparameter searches that "
                   "\\val{bench/n_classic_tuned} of the \\val{bench/n_classic} "
                   "task-trained baselines ran on every outer training fold"):
        claim(anchor, n_tuned_ok)
    # the training time is the mean over all three outer folds of seed 0 on
    # every dataset, and it is above the median
    timed_all = (V("effc/dasde_net/n") == 3 * V("bench/n_ds")
                 and 0 < V("effc/dasde_net/sec_med")
                 <= V("effc/dasde_net/sec_mean"))
    for anchor in ("Complete training averages "
                   "\\val{effc/dasde_net/sec_mean@d1} s on one CPU "
                   "thread",
                   "its complete training takes a mean of "
                   "\\val{effc/dasde_net/sec_mean@d1} s on one CPU thread",
                   "its complete training took a mean of "
                   "\\val{effc/dasde_net/sec_mean@d1} s on one CPU thread"):
        claim(anchor, timed_all)
    claim("DASDE-Net has a higher mean macro-F1 than each of the "
          "\\val{bench/n_classic} task-trained baselines, which learn only from "
          "the target data. At default operating points, its G-mean is "
          "significantly higher than that of every task-trained baseline",
          best_task_default and best_task_tuned
          and V("main/gmean/classic/ds_lose") == V("bench/n_classic")
          and all(split("gmean", a) == 1 for a in CLASSIC))
    for anchor in ("with operating points chosen on inner folds, three "
                   "foundation models reach significantly higher "
                   "dataset-level macro-F1",
                   "At the dataset level, Kumo-Tabular, TabPFN-3.5, and "
                   "TabICLv2 have significantly higher macro-F1",
                   "three foundation models (Kumo-Tabular, TabPFN-3.5, and "
                   "TabICLv2) reached significantly higher dataset-level "
                   "macro-F1"):
        claim(anchor, three_higher)
    claim("Its G-mean and balanced accuracy are significantly higher than "
          "those of all task-trained baselines except EBM",
          V("op/n_classic") == len(OPC)
          and all(V(f"op/ds/{m}/classic/higher")
                  == len(OPC) - len(not_higher("ds", m, OPC))
                  and V(f"op/ds/{m}/classic/lower") == 0
                  for m in ("macro_f1", "gmean")))
    claim("\\val{robust/tcm/macro_f1/higher} of the "
          "\\val{tcm/main/macro_f1/all/lose} macro-F1 gains remain significant, "
          "those over the baselines with the lowest mean macro-F1",
          set(tcm_t_higher) <= set(tcm_w_higher)
          and len(tcm_t_higher) == V("robust/tcm/macro_f1/higher")
          and sorted(tcm_w_lower) == ["kumo", "tabicl"]
          and V("robust/tcm/macro_f1/lower") == 0)
    claim("case-level weights decompose mean network scores exactly",
          V("wcase/public/err_max") < 1e-12 and V("wcase/tcm/err_max") < 1e-12)
    claim("follows only that of the pretrained foundation model "
          "Kumo-Tabular", ranked[:2] == ["kumo", "ours"])
    claim("At the dataset level, its macro-F1 remains significantly higher "
          "than that of \\val{op/ds/macro_f1/classic/higher} of the "
          "\\val{op/n_classic} task-trained baselines",
          V("op/ds/macro_f1/classic/higher")
          == len(OPC) - len(not_higher("ds", "macro_f1", OPC)) and gm_ba_ebm)
    # accuracy higher on average for all five at default operating points
    # (and significantly at the split level); AUROC significantly higher at
    # the dataset level at default and at chosen operating points
    claim("whereas the foundation models have higher accuracy and ranking "
          "scores",
          all(V(f"main/accuracy/{a}/gain") < 0
              and split("accuracy", a) == -1 for a in FOUND)
          and all(dset("auroc", a) == -1 for a in FOUND)
          and all(opx("ds", "auroc", a) == -1 for a in FOUND)
          and len(FOUND) == 5)
    claim("and no baseline is significantly higher than DASDE-Net on any "
          "metric.",
          V("robust/tcm/macro_f1/higher") + V("robust/tcm/macro_f1/lower")
          < len(tcm_w_higher) + len(tcm_w_lower)
          and set(tcm_t_higher) <= set(tcm_w_higher)
          and len(tcm_t_higher) == V("robust/tcm/macro_f1/higher")
          and sorted(tcm_w_lower) == ["kumo", "tabicl"]
          and V("robust/tcm/macro_f1/lower") == 0)
    claim("SVM, run with decision scores instead of class probabilities, is "
          "omitted, leaving "
          "\\val{op/n_rivals} probabilistic baselines, \\val{op/n_classic} of them "
          "task-trained",
          V("op/n_rivals") == V("bench/n_rivals") - 1
          and "op/ds/macro_f1/svm/delta" not in R
          and V("op/n_classic") == len(OPC)
          and V("op/n_rivals") == len(OPC) + len(FOUND))
    claim("TabDPT v1.2 is scored here from its single-pass class "
          "probabilities, which differ from its default prediction on most "
          "splits",
          2 * V("op/repro/bench/tabdpt/n_same") < V("op/repro/bench/tabdpt/n")
          == V("bench/n_splits"))
    # median tau of zero, the default operating point, for most task-trained
    # baselines
    claim("and \\val{op/tau/bench/classic/median_min@g}, the default "
          "operating point, for \\val{op/tau/bench/classic/n_median_zero} of "
          "the \\val{op/n_classic} task-trained baselines.",
          V("op/tau/bench/classic/median_min") == 0
          and V("op/tau/bench/classic/n_median_zero")
          == sum(V(f"op/tau/bench/{a}/median") == 0 for a in OPC))
    claim("At the chosen operating points, the mean macro-F1 of DASDE-Net, "
          "\\val{op/rank/bench/tuned/dasde_net/mean@d4}, is higher than that "
          "of every task-trained baseline, the closest being EBM at",
          best_task_tuned
          and max(OPC, key=lambda a: V(f"op/rank/bench/tuned/{a}/mean"))
          == "ebm")
    claim("Choosing $\\tau$ raises the mean macro-F1 of DASDE-Net by",
          0 < V("op/self/bench/dasde_net/macro_f1/delta")
          < V("op/self/bench/found/macro_f1/min"))
    claim("the exceptions being EBM, with a difference of",
          sorted(not_higher("ds", "macro_f1", OPC)) == ["ebm", "extra_trees"]
          and V("op/ds/macro_f1/ebm/delta") > 0
          and V("op/ds/macro_f1/extra_trees/delta") > 0)
    claim("Its G-mean and balanced accuracy are significantly higher than "
          "those of all task-trained baselines except EBM, and its "
          "rarest-class F1 than those of all except EBM and ExtraTrees",
          gm_ba_ebm and V("op/ds/rare_f1/classic/higher")
          == len(OPC) - len(not_higher("ds", "rare_f1", OPC))
          and sorted(not_higher("ds", "rare_f1", OPC))
          == ["ebm", "extra_trees"]
          and V("op/ds/rare_f1/classic/lower") == 0)
    claim("whereas TabPFN-3 and TabDPT v1.2 do not differ significantly from "
          "DASDE-Net",
          three_higher and opx("ds", "macro_f1", "tabpfn3") == 0
          and opx("ds", "macro_f1", "tabdpt") == 0
          and V("op/ds/macro_f1/tabicl/gain")
          == min(V(f"op/ds/macro_f1/{a}/gain")
                 for a in ("tabpfn35", "tabicl", "kumo"))
          and V("op/ds/macro_f1/kumo/gain")
          == max(V(f"op/ds/macro_f1/{a}/gain")
                 for a in ("tabpfn35", "tabicl", "kumo")))
    claim("No foundation model differs significantly in G-mean, balanced "
          "accuracy, or rarest-class F1 at this level, but all five have "
          "significantly higher AUROC",
          all(opx("ds", m, a) == 0 for m in ("gmean", "bal_acc", "rare_f1")
              for a in FOUND)
          and all(opx("ds", "auroc", a) == -1 for a in FOUND)
          and V("op/split/gmean/found/lower")
          == sum(opx("split", "gmean", a) == -1 for a in FOUND))
    claim("in split-level tests, all except TabDPT v1.2 also have "
          "significantly higher G-mean (released statistics)",
          [a for a in FOUND if opx("split", "gmean", a) != -1] == ["tabdpt"])
    op_rank = sorted(["dasde_net"] + OPC + FOUND,
                     key=lambda a: V(f"op/rank/bench/tuned/{a}/avg"))
    claim("DASDE-Net has the sixth-lowest average macro-F1 rank",
          V("op/rank/bench/tuned/dasde_net/pos") == 6
          and sorted(op_rank[:5]) == sorted(FOUND)
          and op_rank[5:7] == ["dasde_net", "ebm"])
    claim("DASDE-Net has the sixth-lowest average macro-F1 rank, "
          "\\val{op/rank/bench/tuned/dasde_net/avg@d2}, after the five "
          "foundation models",
          V("op/rank/bench/tuned/dasde_net/pos") == 6
          and sorted(op_rank[:5]) == sorted(FOUND))
    tcm_rank = sorted(["dasde_net"] + OPC + FOUND,
                      key=lambda a: V(f"op/rank/tcm/tuned/{a}/avg"))
    claim("is fourth, after Kumo-Tabular, TabICLv2, and TabPFN-3.5 and "
          "before EBM",
          tcm_rank[:5] == ["kumo", "tabicl", "tabpfn35", "dasde_net", "ebm"])
    claim("its macro-F1 is significantly higher than that of "
          "\\val{op/tcm_t/macro_f1/higher} baselines and lower than that of "
          "none", V("op/tcm_t/macro_f1/lower") == 0
          and V("op/tcm_t/macro_f1/higher") > 0)
    claim("No foundation model differs significantly in G-mean, balanced "
          "accuracy, or rarest-class F1 at this level",
          V("main/gmean/found/ds_lose") >= 4
          and all(opx("ds", "gmean", a) == 0 for a in FOUND))
    claim("its class-balance advantage persists over the task-trained "
          "baselines other than EBM",
          V("main/gmean/classic/ds_lose") == V("bench/n_classic") and gm_ba_ebm)
    claim("No foundation model differs significantly in G-mean, balanced "
          "accuracy, or rarest-class F1 at this level, but all five have "
          "significantly higher AUROC",
          all(opx("ds", "gmean", a) == 0 for a in FOUND)
          and all(opx("ds", "auroc", a) == -1 for a in FOUND))
    claim("and three of them reached significantly higher macro-F1",
          three_higher and V("op/self/bench/found/macro_f1/min")
          > V("op/self/bench/dasde_net/macro_f1/delta"))
    claim("baseline of the main comparison, both at default operating points "
          "and at matched ones.", best_task_default and best_task_tuned)
    claim("Its mean training time, \\val{effc/dasde_net/sec_mean@d1} s on one "
          "CPU thread, was below those of the "
          "tuned XGBoost, "
          "LightGBM, and RandomForest workflows",
          all(V("effc/dasde_net/sec_mean") < V(f"effc/{a}/sec_mean")
              for a in ("xgboost", "lightgbm", "random_forest")))
    claim("and at matched operating points its macro-F1, G-mean, and balanced "
          "accuracy did not differ "
          "significantly from those of DASDE-Net at the dataset level",
          all(opx("ds", m, "ebm") == 0 for m in
              ("macro_f1", "gmean", "bal_acc", "rare_f1", "weighted_f1",
               "accuracy", "auroc", "auprc")))
    claim("At default operating points, its dataset-level macro-F1 was "
          "significantly higher than that of "
          "\\val{main/macro_f1/classic/ds_lose} of the \\val{bench/n_classic} "
          "task-trained baselines, and its G-mean than that of all "
          "\\val{bench/n_classic}",
          V("main/macro_f1/classic/ds_lose") == V("bench/n_classic") - 1
          and V("main/gmean/classic/ds_lose") == V("bench/n_classic")
          and V("bench/n_classic") == len(CLASSIC))
    claim("its macro-F1 remains significantly higher than that of "
          "\\val{op/ds/macro_f1/classic/higher} of the \\val{op/n_classic} "
          "task-trained baselines, the exceptions being EBM",
          gm_ba_ebm and V("op/n_classic") == len(OPC)
          and all(V(f"op/ds/{m}/classic/higher")
                  == len(OPC) - len(not_higher("ds", m, OPC))
                  for m in ("macro_f1", "gmean")))
    claim("after the five foundation models and before EBM at",
          V("op/rank/bench/tuned/dasde_net/pos") == 6
          and sorted(op_rank[:5]) == sorted(FOUND))
    claim("Under the corrected resampled $t$-test "
          "(Section~\\ref{sec:protocol}), \\val{robust/tcm/macro_f1/higher} of "
          "the \\val{tcm/main/macro_f1/all/lose} macro-F1 gains remain "
          "significant",
          V("robust/tcm/macro_f1/lower") == 0
          and set(tcm_t_higher) <= set(tcm_w_higher)
          and len(tcm_t_higher) == V("robust/tcm/macro_f1/higher")
          and sorted(tcm_w_lower) == ["kumo", "tabicl"])
    # with tau chosen on inner folds, no foundation model is below DASDE-Net
    # in G-mean or balanced accuracy at either level, while all task-trained
    # baselines except EBM are below it at the dataset level
    claim("its class-balance advantage persists over the task-trained "
          "baselines other than EBM but not over the foundation models",
          gm_ba_ebm
          and all(opx(lev, m, a) != 1 for lev in ("ds", "split")
                  for m in ("gmean", "bal_acc") for a in FOUND))
    names = ["脾胃虚弱证", "肝胃不和证", "脾胃湿热证", "脾胃虚寒证", "胃阴虚证"]
    top5 = {c: [V(f"tcmtop/{i}/{r}/row").removesuffix("（有）")
                for r in range(1, 6)] for i, c in enumerate(names)}
    tw = {(c, f): V(f"tcmtop/{i}/{r}/weight")
          for i, c in enumerate(names)
          for r, f in enumerate(top5[c], start=1)}
    claim("All \\val{expert/coverage/top5/n_positive} are positive. The "
          "largest for each syndrome are preference for warmth",
          V("expert/coverage/top5/n_positive") == len(tw) == 25
          and min(tw.values()) > 0
          and top5 == {
              "脾胃虚寒证": ["症状：全身喜热", "症状：尿量多", "舌：舌颜色白",
                        "脉：脉象沉", "脉：脉象迟"],
              "脾胃湿热证": ["症状：大便气味臭", "舌：舌苔颜色黄",
                        "症状：排便感觉不畅", "症状：全身温度升高",
                        "症状：腰感觉疼痛"],
              "胃阴虚证": ["舌：舌苔量少", "舌：舌质地干燥", "舌：舌苔形状剥脱",
                       "症状：咽感觉干", "症状：脚感觉发热＋补充位置中心"],
              "肝胃不和证": ["症状：胸感觉疼痛", "症状：叹息频率升高",
                        "脉：脉象弦", "症状：胸感觉胀", "症状：胸感觉闷"],
              "脾胃虚弱证": ["症状：指纹颜色浅", "症状：大便含未消化食物",
                        "舌：舌形状胖大", "脉：脉象弱", "症状：面颜色黄"]})
    big = sorted(tw, key=tw.get, reverse=True)
    wt = pd.read_csv(TCM_WEIGHTS / "piwei_top_weights.csv",
                     encoding="utf-8-sig", float_precision="round_trip")
    claim("preference for warmth (\\val{tcmtop/3/1/weight@s2}) for "
          "spleen-stomach deficiency-cold, chest pain for liver-stomach "
          "disharmony, a scanty tongue coating for stomach yin deficiency, a "
          "pale index-finger venule for spleen-stomach weakness, and "
          "foul-smelling stool for spleen-stomach dampness-heat.",
          big[:2] == [("脾胃虚寒证", "症状：全身喜热"),
                      ("肝胃不和证", "症状：胸感觉疼痛")]
          and wt.weight.abs().max() == tw[big[0]])

    # ------------------------------------------------------ expert rating
    items = pd.read_csv(STATS / "expert_items.csv", encoding="utf-8",
                        float_precision="round_trip").set_index("item")
    tgt = items[items.origin.isin(["positive", "negative"])]
    flp = items[items.origin == "flipped"]
    claim("independently rated \\val{expert/n_items} items",
          V("expert/n_items") == len(items) == 60
          and V("expert/n_raters") == 3
          and V("expert/mean/target/n") == 5 * (5 + 3)
          and V("expert/mean/positive/n") == 5 * 5
          and V("expert/mean/negative/n") == 5 * 3
          and V("expert/mean/flipped/n") == 5 * 2
          and V("expert/mean/low/n") == 5 * 2
          and V("expert/n_syndromes") == 5)
    for anchor in ("The pre-specified test separates the two groups",
                   "three clinicians rated the target weight directions "
                   "significantly higher than direction-reversed controls, "
                   "which supports the directions of most large positive "
                   "weights",
                   "three clinicians rated \\val{expert/mean/target/n@int} "
                   "of these weight directions significantly above "
                   "direction-reversed controls"):
        claim(anchor, expert_main and kept)
    claim("The same comparison is significant for each rater",
          all(sig(f"expert/{r}/target_vs_flipped/p")
              and V(f"expert/{r}/target_vs_flipped/delta") > 0
              for r in ("r1", "r2", "r3")))
    claim("and target items also score higher than all",
          sig("expert/mean/target_vs_control/p")
          and V("expert/mean/target/mean") > V("expert/mean/control/mean"))
    claim("The raters endorsed positive weights more often than negative "
          "ones",
          V("expert/mean/positive/mean") > V("expert/mean/negative/mean")
          and V("expert/mean/positive/agree")
          > V("expert/mean/negative/agree"))
    syn = [V(f"expert/syndrome/{k}/mean") for k in range(5)]
    low = tgt[tgt["mean"] < 3]
    four = ["Q009", "Q035", "Q049", "Q057"]
    hi = flp[flp["mean"] >= 3]
    claim("DASDE-Net gives all \\val{expert/direction/target_kept@int} target "
          "items the direction that was shown and all "
          "\\val{expert/direction/flipped_kept@int} flipped controls the "
          "opposite direction.", kept)
    claim("the direction shown agrees with the sign of the DASDE-Net weight",
          V("expert/direction/n_agree") + V("expert/direction/n_disagree")
          == 60 and V("expert/direction/mean_agree")
          > V("expert/direction/mean_disagree")
          and sig("expert/direction/p"))
    cov = pd.read_csv(STATS / "expert_coverage.csv", encoding="utf-8",
                      float_precision="round_trip")
    rule, t5 = cov[cov.part == "rule"], cov[cov.part == "top5"]
    claim("together with the mean expert rating where available",
          V("expert/coverage/top5/not") == 1
          and list(t5.row[t5.status == "not rated"].str.removesuffix(
              "（有）")) == ["症状：脚感觉发热＋补充位置中心"])
    opp = t5[t5.status == "opposite direction"]
    backed = int(((t5.status == "same direction") & (t5["mean"] >= 4)).sum()
                 + ((t5.status == "opposite direction")
                    & (t5["mean"] <= 2)).sum())
    claim("The ratings thus support the directions of most large positive "
          "weights of DASDE-Net",
          backed > len(t5) / 2 and V("expert/coverage/rule/not_negative")
          > int((rule.weight < 0).sum()) / 2,
          f"{backed} of the {len(t5)} largest weights are backed by a rating "
          "of at least 4 (same direction) or at most 2 (opposite direction)")
    claim("The raters endorsed positive weights more often than negative ones",
          V("expert/mean/negative/mean") < V("expert/mean/positive/mean")
          and syn.index(min(syn)) == 3)

    # ------------------------------------------- discussion and conclusion
    claim("All five foundation models have significantly higher accuracy, "
          "weighted F1, AUROC, and AUPRC under the same split-level tests",
          all(V(f"main/{m}/{a}/gain") > 0 for a in BASELINES
              for m in ("gmean", "bal_acc")) and V("pcr/n_win") == n_base
          and all(split(m, a) == -1 for a in FOUND
                  for m in ("accuracy", "auroc", "auprc")))
    by_loss = sorted(enc + ["A4_oh"],
                     key=lambda a: V(f"abl/{a}/macro_f1/delta"))
    claim("the two largest macro-F1 losses came from replacing the "
          "cumulative coordinates with one-hot intervals and with raw values", by_loss[:2]
          == ["A4_oh", "A_off"])
    claim("The small differences from Gini-based and equal-frequency cuts",
          others("A1_gini", []) == {0}
          and others("A2_uq", ["auroc", "auprc"]) == {0}
          and all(abs(V(f"abl/{a}/{m}/delta")) < 0.003
                  for a in ("A1_gini", "A2_uq") for m in METRICS))
    claim("removing it or replacing its weights with random ones reduces "
          "rarest-class recall (released statistics).",
          cls("B_off", "rare") == cls("B1_rand", "rare") == -1)
    claim("the strongest logit adjustment reached higher balanced accuracy "
          "and G-mean than DASDE-Net with lower accuracy and a similar "
          "macro-F1.",
          arm("la25", "macro_f1", "ctl") == 0
          and arm("la25", "bal_acc", "ctl") == 1
          and arm("la25", "gmean", "ctl") == 1
          and arm("la25", "accuracy", "ctl") == -1)
    claim("soft targets were still associated with small gains in accuracy "
          "and ranking when",
          all(arm("C1_kd", m) == -1 for m in ("accuracy", "auroc", "auprc")))
    claim("significantly improved on a single network",
          others("n1", [], "par") == {-1}
          and others("n5", [], "par") == others("n20", [], "par") == {0})
    claim("the positive interaction contrasts for macro-F1, balanced "
          "accuracy, and G-mean point to mutually reinforcing effects of the "
          "encoding, the branch, and two-stage training on these metrics.",
          all(ix(p, m) == 1 for p in ("AB", "AC", "BC") for m in balance))
    claim("the macro-F1 and G-mean contrasts are significant only when they "
          "involve two-stage training", ds_ix)
    claim("of the seven reach significantly higher G-mean and balanced "
          "accuracy than DASDE-Net in split-level tests, although none reaches "
          "a significantly higher macro-F1",
          V("cw/ours/gmean/n_lose") == V("cw/ours/bal_acc/n_lose")
          and V("cw/ours/macro_f1/n_lose") == 0)
    claim("Dividing the probabilities of the foundation models by the "
          "training class frequencies raises the G-mean and balanced accuracy "
          "of all five above those of DASDE-Net.",
          pc_all and len(FOUND) == 5)
    claim("it also had the second-lowest average macro-F1 rank of all "
          "models, after Kumo-Tabular, without a significant dataset-level "
          "macro-F1 difference from any foundation model.",
          second and tie_found and gmean_split and pc_all
          and all(split(m, a) == -1 for a in FOUND
                  for m in ("accuracy", "auroc", "auprc")))
    claim("In split-level tests, DASDE-Net had significantly higher macro-F1 "
          "than \\val{tcm/main/macro_f1/all/lose} of the \\val{bench/n_rivals} "
          "baselines",
          len(higher) > n_base / 2
          and len(higher) == V("tcm/main/macro_f1/all/lose"))
    tcm_deficit = (
        all(tcm(m, a) == -1 for m in balance for a in ("kumo", "tabicl"))
        and all(tcm(m, "tabpfn35") == -1 for m in ("bal_acc", "gmean"))
        and split("gmean", "tabpfn35") == split("bal_acc", "tabpfn35") == 1
        and all(split("gmean", a) == 1 for a in ("kumo", "tabicl")))
    claim("whereas Kumo-Tabular and TabICLv2 had significantly higher "
          "macro-F1, balanced accuracy, and G-mean, and TabPFN-3.5 higher "
          "balanced accuracy and G-mean", tcm_deficit)
    claim("those over the baselines with the lowest mean macro-F1, as do the "
          "rarest-class F1 gains over kNN and NaiveBayes, and no baseline is "
          "significantly higher than DASDE-Net on any metric.",
          set(tcm_t_higher) <= set(higher)
          and len(tcm_t_higher) == V("robust/tcm/macro_f1/higher")
          and all(V(f"robust/tcm/{m}/lower") == 0 for m in METS))
    claim("The class-balance advantage over these foundation models at "
          "default operating points on the benchmark did not extend to this "
          "dataset.", tcm_deficit)
    claim("so its weights cannot stand for the whole model",
          all(V(f"wtab/{p}/branch/agree") < V(f"wtab/{p}/matched/agree")
              for p in ("all", "tcm")))
    claim("features of this dataset are binary findings",
          V("tcm/n_sym") > V("tcm/f") / 2)
    claim("among \\val{bench/n_models} models, it had the second-lowest "
          "average macro-F1 rank, after Kumo-Tabular.",
          second and tie_found)
    claim("of the \\val{bench/n_rivals} baselines in split-level tests. Its "
          "model-matched table gave", tcm_counts)
    claim("removing cumulative encoding, the distribution branch, or two-stage "
          "training lowered macro-F1, whereas removing soft targets lowered "
          "mainly accuracy and ranking scores.",
          all(arm("C1_kd", m) == -1 for m in down4)
          and all(arm(a, "macro_f1") == -1
                  for a in ("A_off", "B_off", "C_off")))
    claim("The small differences from Gini-based and equal-frequency cuts "
          "indicate that the benefit comes mainly from the cumulative structure",
          V("abl/A1_gini/max_abs") < 0.002)
    claim("and significantly negative in four (imbalance ratios from 2 to "
          "below 3, imbalance ratios of at least 10",
          sorted(s for s in want if stratum("macro_f1", s, "kumo") == -1)
          == ["ir10p", "ir2_3", "multiclass", "n500_1000"] and len(want) == 8)
    claim("to an operating point with higher G-mean and lower accuracy than "
          "DASDE-Net",
          V("cw/ours/gmean/n_lose") > len(cw_arms) / 2 and pc_all)


# ------------------------------------------------------------------ protocol
def protocol(R, text):
    """Facts about the data and the result files stated in the manuscript."""
    def V(key):
        return R[key][0]
    ds = read_csv(ROOT / "data" / "datasets.csv")
    check("datasets have fewer than 2500 observations and an imbalance "
          "ratio of at least two",
          bool((ds.n_samples < 2500).all()
               and (ds.imbalance_ratio >= 2).all())
          and "fewer than 2500 observations" in text)
    all_cls, uniq, n_split = True, True, 0
    for name in ds.dataset:
        y = np.asarray(np.load(DATA / name / "raw.npz")["y"]).ravel()
        cls, cnt = np.unique(y, return_counts=True)
        uniq &= int((cnt == cnt.min()).sum()) == 1
        fz = np.load(DATA / name / "folds.npz", allow_pickle=True)
        meta = [tuple(int(v) for v in m) for m in fz["meta"]]
        all_cls &= meta == [(s, f) for s in range(10) for f in range(3)]
        for k in range(len(meta)):
            tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
            n_split += 1
            all_cls &= (len(np.unique(y[tr])) == len(cls)
                        and len(np.unique(y[te])) == len(cls)
                        and len(np.intersect1d(tr, te)) == 0
                        and len(tr) + len(te) == len(y))
    check(f"{n_split} splits: seeds 0-9 x 3 folds, disjoint and complete, "
          "every class present in each training and test fold",
          all_cls and n_split == V("bench/n_splits"))
    check("the rarest class is unique in every data set", uniq)
    ok_rows, ok_nan = True, True
    for g in BASELINES:
        df = read_csv(RESULTS / "main" / "baselines" / f"{g}.csv")
        ok_rows &= (len(df) == 690
                    and not df.duplicated(["dataset", "seed", "fold"]).any())
        ok_nan &= bool(df[METRICS].apply(
            lambda c: np.isfinite(c.astype(float))).all().all())
    ours = read_csv(RESULTS / "main" / "dasde_net.csv")
    cols = [OURS_COL[m] for m in METRICS]
    ok_nan &= bool(np.isfinite(ours[cols].to_numpy(float)).all())
    check("690 result rows per model, no duplicates", ok_rows
          and len(ours) == 690 and not ours.duplicated(["ds", "k"]).any())
    check("the main results have no missing metric entries", ok_nan
          and "have no missing metric entries" in text)
    untuned = {"naive_bayes": "{}", "ebm": "default",
               "tabpack": "default_val20"}
    check("NaiveBayes, EBM, and TabPack ran at their defaults, the other "
          f"{V('bench/n_classic_tuned')} task-trained baselines were searched",
          set(UNTUNED) == set(untuned) and all(
              set(read_csv(RESULTS / "main" / "baselines" / f"{g}.csv")
                  .params.astype(str)) == {untuned[g]} for g in untuned)
          and all(not read_csv(RESULTS / "main" / "baselines" / f"{g}.csv")
                  .params.astype(str).isin(["{}", "default"]).any()
                  for g in CLASSIC if g not in untuned))
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    js = json.loads((OUT / "weights" / "summary.json").read_text(
        encoding="utf-8"))
    env = js["environment"]
    check("reference environment: Python 3.12.13, CPU PyTorch 2.12.1, "
          "scikit-learn 1.8.0",
          "torch==2.12.1" in req and "scikit-learn==1.8.0" in req
          and env["python"] == "3.12.13" and env["torch"] == "2.12.1+cpu"
          and env["sklearn"] == "1.8.0"
          and "Python 3.12.13, CPU PyTorch 2.12.1, and scikit-learn 1.8.0"
          in text)
    check("the case-study summary was produced by the shipped model code",
          all(js["code_sha256"].get(f"dasde_net/{f}")
              == sha(ROOT / "dasde_net" / f)
              for f in ("dasde_net.py", "dasde_net_weights.py")))
    src = (ROOT / "dasde_net" / "dasde_net.py").read_text(encoding="utf-8")
    check("network k uses the seed s + SEED_STEP (k - 1)",
          "int(seed) + SEED_STEP * j)" in src
          and "for j in range(N_NET)" in src
          and "$\\zeta_k\\gets\\zeta+\\val{cfg/SEED_STEP}(k-1)$" in text)
    mt = read_csv(STATS / "efficiency.csv").set_index("arm")
    tm = read_csv(RESULTS / "efficiency" / "dasde_net_timing_69.csv")
    same = tm.merge(ours[["ds", "k", "E"]], on=["ds", "k"],
                    suffixes=("", "_main"))
    check("DASDE-Net is timed on the three folds of seed 0 of each data set, "
          "with the selected epochs of the main run",
          int(mt.loc["dasde_net", "n"]) == len(tm) == len(same) == 3 * len(ds)
          and set(tm.k) == {0, 1, 2} and (same.E == same.E_main).all())
    # ---------------------------------------------------------------- TCM
    import importlib.util
    d = TCM_DATA / TCM_DS
    spec = importlib.util.spec_from_file_location(
        "build_piwei", ROOT / "data" / "tcm" / "build_piwei.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    X, y, folds, _ = bp.build(d / "data.json")
    r = np.load(d / "raw.npz")
    fz = np.load(d / "folds.npz")
    check("TCM data: raw.npz and folds.npz equal their rebuild from data.json",
          np.array_equal(r["X"], X) and np.array_equal(r["y"], y)
          and sorted(fz.files) == sorted(folds)
          and all(np.array_equal(fz[n], folds[n]) for n in folds))
    cls, cnt = np.unique(y, return_counts=True)
    meta = [tuple(int(v) for v in m) for m in fz["meta"]]
    good = meta == [(s, f) for s in range(10) for f in range(3)]
    for k in range(len(meta)):
        tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
        good &= (len(np.unique(y[tr])) == len(cls)
                 and len(np.unique(y[te])) == len(cls)
                 and len(np.intersect1d(tr, te)) == 0
                 and len(tr) + len(te) == len(y))
    check("TCM data: 30 splits, seeds 0-9 x 3 folds, disjoint and complete, "
          "every class present; unique rarest class",
          good and len(meta) == V("tcm/n_splits") == 30
          and int((cnt == cnt.min()).sum()) == 1)
    ok_rows = True
    for g in BASELINES:
        df = read_csv(TCM_RESULTS / "baselines" / f"{g}.csv")
        ok_rows &= (len(df) == 30 and (df.dataset == TCM_DS).all()
                    and not df.duplicated(["seed", "fold"]).any()
                    and bool(df[METRICS].apply(
                        lambda c: np.isfinite(c.astype(float))).all().all()))
    ours_t = read_csv(TCM_RESULTS / "dasde_net.csv")
    pz = np.load(TCM_RESULTS / "preds" / "dasde_net.npz")
    check("TCM results: 30 complete rows per model, no duplicates, stored "
          "DASDE-Net predictions on the stored test folds",
          ok_rows and len(ours_t) == 30
          and sorted(ours_t.k) == list(range(30))
          and bool(np.isfinite(ours_t[cols].to_numpy(float)).all())
          and all(np.array_equal(pz[f"{TCM_DS}__k{k}__te"], fz[f"test_{k}"])
                  for k in range(30)))
    check("TCM: NaiveBayes, EBM, and TabPack at their defaults, the other "
          "task-trained baselines searched",
          all(set(read_csv(TCM_RESULTS / "baselines" / f"{g}.csv")
                  .params.astype(str)) == {untuned[g]} for g in untuned)
          and all(not read_csv(TCM_RESULTS / "baselines" / f"{g}.csv")
                  .params.astype(str).isin(["{}", "default"]).any()
                  for g in CLASSIC if g not in untuned))
    tj = json.loads((TCM_WEIGHTS / "summary.json").read_text(encoding="utf-8"))
    check("the TCM case-study summary was produced by the shipped model code "
          "in the reference environment",
          all(tj["code_sha256"].get(f"dasde_net/{f}")
              == sha(ROOT / "dasde_net" / f)
              for f in ("dasde_net.py", "dasde_net_weights.py"))
          and tj["environment"]["python"] == "3.12.13"
          and tj["environment"]["torch"] == "2.12.1+cpu"
          and tj["environment"]["sklearn"] == "1.8.0")


# ------------------------------------------------------------------ main
def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 1
    paper = Path(argv[0]).resolve()
    main_tex = (paper / MAIN).read_text(encoding="utf-8")
    tex = main_tex
    body = pn.strip_comments(tex)
    text = plain(tex)

    print("1. tables")
    used = sorted(set(re.findall(r"\\input\{tables/([^}]+)\}", body)))
    gen = sorted(p.stem for p in TABLES.glob("*.tex"))
    check(f"the {len(used)} tables the manuscript reads are generated tables",
          bool(used) and set(used) <= set(gen))
    for name in used:
        a, b = TABLES / f"{name}.tex", paper / "tables" / f"{name}.tex"
        if not b.exists():
            fail(f"table {name}: missing in the manuscript folder")
        elif a.read_bytes() != b.read_bytes():
            fail(f"table {name}: manuscript copy differs from outputs/tables")
    extra = sorted(p.name for p in (paper / "tables").glob("*.tex")
                   if p.stem not in used)
    check("no other table files in the manuscript folder"
          + (f": {extra}" if extra else ""), not extra)

    print("2. figures")
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    for name, src in FIGURES.items():
        dst = paper / "figs" / name
        check(f"figure {name} equals its source in outputs/",
              dst.exists() and sha(dst) == sha(src))
        check(f"figure {name} is used by the manuscript",
              any(Path(g).stem == Path(name).stem for g in graphics))
    for g in graphics:
        cand = [paper / g] + [paper / (g + e) for e in (".pdf", ".png")]
        check(f"graphic {g} exists", any(c.exists() for c in cand))

    print("3. numbers")
    reg = pn.build()
    content, ledger, missing = pn.render(tex, reg)
    check("no unknown \\val key" + (f": {missing}" if missing else ""),
          not missing)
    have = (paper / NUMBERS).read_text(encoding="utf-8")
    check(f"{NUMBERS} equals the values rendered now "
          f"({len(ledger)} numbers)", have == content)
    led = OUT / "paper_number_ledger.csv"
    check("the ledger lists the same numbers",
          led.exists() and len(read_csv(led)) == len(ledger))

    print("4. statements of the manuscript")
    claims(reg, text)

    print("5. protocol facts")
    protocol(reg, text)

    print("6. cross-references and bibliography")
    labels = re.findall(r"\\label\{([^}]+)\}", body)
    check("labels are unique", len(labels) == len(set(labels)))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
    check("every reference has a label"
          + (f": {sorted(refs - set(labels))}" if refs - set(labels) else ""),
          refs <= set(labels))
    floats = [l for l in labels if l.startswith(("tbl:", "fig:", "alg:"))]
    check("every table, figure, and algorithm is referenced in the text",
          all(l in refs for l in floats))
    # ESWA reviews double-anonymized: the title page holds every author
    # detail, and the manuscript holds none.
    tp_file = paper / "title_page_en.tex"
    check("the title page exists", tp_file.exists())
    if tp_file.exists():
        tp = tp_file.read_text(encoding="utf-8")
        title = re.search(r"\\title\[mode = title\]\{([^}]*)\}", main_tex)
        check("the title page carries the title of the article",
              title is not None and title.group(1) in tp)
        ids = (re.findall(r"\\author\[[^\]]*\]\{([^}]*)\}", tp)
               + re.findall(r"\\ead\{([^}]*)\}", tp)
               + re.findall(r"organization=\{([^}]*)\}", tp))
        check("the manuscript names no author, e-mail address, or "
              "affiliation of the title page",
              len(ids) >= 3 and not any(x in main_tex for x in ids))
        check("funding, CRediT roles, and competing interests are declared "
              "on the title page",
              all(f"\\section*{{{h}}}" in tp for h in (
                  "Funding", "CRediT authorship contribution statement",
                  "Declaration of competing interest")))
        check("the manuscript carries no funding statement",
              "\\section*{Funding}" not in main_tex
              and "Natural Science Foundation" not in main_tex)
    ai = ("\\section*{Declaration of generative AI and AI-assisted "
          "technologies in the manuscript preparation process}")
    check("the use of generative AI is declared before the reference list",
          ai in main_tex
          and main_tex.index(ai) < main_tex.index("\\bibliography{"))
    cited = set()
    for m in re.finditer(r"\\cite(?:t|p|year|author)?\*?(?:\[[^\]]*\])*"
                         r"\{([^}]*)\}", body):
        cited |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    bib = (paper / "refs.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    check(f"refs.bib holds exactly the {len(cited)} cited entries",
          cited == keys)

    print(f"\n{N_OK[0]} checks passed, {len(FAIL)} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
