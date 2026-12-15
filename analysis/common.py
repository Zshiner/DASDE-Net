# -*- coding: utf-8 -*-
"""Shared paths, constants and loaders for the analysis scripts.

All per-split result files are read with ``float_precision="round_trip"`` so
that every statistic is computed from exactly the stored double values.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "singlelabel"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
OUT = ROOT / "outputs"
STATS = OUT / "stats"
FIGS = OUT / "figures"
TABLES = OUT / "tables"

# metric names used in the baseline files and the matching DASDE-Net columns
METRICS = ["macro_f1", "gmean", "accuracy", "auroc", "auprc",
           "weighted_f1", "bal_acc"]
OURS_COL = {"macro_f1": "f1_fin", "gmean": "gm_fin", "accuracy": "acc_fin",
            "auroc": "auc_fin", "auprc": "ap_fin",
            "weighted_f1": "wf1_fin", "bal_acc": "bac_fin"}
COL2MET = {v: k for k, v in OURS_COL.items()}

# The 20 baselines of the paper: 15 conventional or task-trained methods and
# 5 pretrained tabular foundation models. TabPack, TabPFN-3.5 and
# Kumo-Tabular are run by baselines/new_baselines.py.
CLASSIC = ["xgboost", "lightgbm", "catboost", "gradient_boosting",
           "adaboost", "random_forest", "extra_trees", "decision_tree",
           "logistic_regression", "svm", "knn", "naive_bayes", "ebm",
           "realmlp", "tabpack"]
FOUND = ["tabpfn3", "tabpfn35", "tabicl", "tabdpt", "kumo"]
BASELINES = CLASSIC + FOUND
# Baselines fitted at their library defaults, without hyperparameter search.
# check_paper.py verifies this against the params column of
# results/main/baselines/<arm>.csv ("{}" for naive_bayes, "default" for ebm,
# "default_val20" for tabpack).
UNTUNED = ["naive_bayes", "ebm", "tabpack"]
# Component variants (experiments/ablation). A: segment encoding, B:
# distribution branch, C: two-stage self-distillation.
GROUP_ARMS = ["A_off", "B_off", "C_off"]
JOINT_ARMS = ["AB_off", "AC_off", "BC_off", "ABC_off"]
TARGETED_ARMS = ["A1_gini", "A2_uq", "A3_step", "A4_oh", "B1_rand",
                 "B2_train", "B3_only", "AB1_nodist", "N1_linear", "C1_kd",
                 "C2_ema"]
ABL_ARMS = GROUP_ARMS + JOINT_ARMS + TARGETED_ARMS

DISPLAY = {"xgboost": "XGBoost", "lightgbm": "LightGBM",
           "catboost": "CatBoost", "gradient_boosting": "GradientBoosting",
           "adaboost": "AdaBoost", "random_forest": "RandomForest",
           "extra_trees": "ExtraTrees", "decision_tree": "DecisionTree",
           "logistic_regression": "LogisticRegression", "svm": "SVM",
           "knn": "kNN", "naive_bayes": "NaiveBayes", "ebm": "EBM",
           "realmlp": "RealMLP", "tabpack": "TabPack",
           # versions follow the checkpoints loaded in
           # baselines/foundation_models.py
           "tabpfn3": "TabPFN-3", "tabpfn35": "TabPFN-3.5",
           "tabicl": "TabICLv2", "tabdpt": "TabDPT v1.2",
           "kumo": "Kumo-Tabular",
           "OURS": "DASDE-Net"}


# TCM syndrome-differentiation data set, not one of the 23 benchmark sets,
# with the same 30-split protocol (RQ7)
TCM_DS = "piwei_syndrome"
TCM_DATA = ROOT / "data" / "tcm"
TCM_RESULTS = RESULTS / "tcm"
TCM_WEIGHTS = OUT / "tcm_weights"


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def e_star_mean(df):
    """Mean over the networks of the selected epoch E*, per row (the E
    column holds the values of the networks, joined by semicolons)."""
    return df["E"].map(lambda s: float(np.mean([float(v) for v in
                                                str(s).split(";")])))


def class_scores(row):
    """Class-wise (recall, F1) of one result row, in sorted label order, from
    the integer counts pc_n, pc_tp and pc_pred; 0 for a zero denominator."""
    n, tp, pred = (np.array([int(v) for v in str(getattr(row, c)).split(";")])
                   for c in ("pc_n", "pc_tp", "pc_pred"))
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(n > 0, tp / n, 0.0)
        f1 = np.where(n + pred > 0, 2 * tp / (n + pred), 0.0)
    return rec, f1


def load_tcm_ours():
    """DASDE-Net on the 30 TCM splits, indexed by (seed, fold)."""
    ours = read_csv(TCM_RESULTS / "dasde_net.csv")
    assert len(ours) == 30 and (ours.ds == TCM_DS).all(), len(ours)
    ours["seed"] = ours["k"] // 3
    ours["fold"] = ours["k"] % 3
    return ours.set_index(["seed", "fold"]).sort_index()


def load_tcm_baseline(arm):
    """One baseline on the 30 TCM splits, indexed by (seed, fold)."""
    df = read_csv(TCM_RESULTS / "baselines" / f"{arm}.csv")
    assert len(df) == 30 and (df.dataset == TCM_DS).all(), (arm, len(df))
    return df.set_index(["seed", "fold"]).sort_index()


def load_ours(index=("ds", "seed", "fold")):
    """DASDE-Net per-split results (690 rows), see experiments/run_splits.py."""
    ours = read_csv(RESULTS / "main" / "dasde_net.csv")
    ours["seed"] = ours["k"] // 3
    ours["fold"] = ours["k"] % 3
    assert len(ours) == 690, len(ours)
    return ours.set_index(list(index)).sort_index()


def load_ours_k():
    """DASDE-Net per-split results indexed by (ds, k)."""
    ours = read_csv(RESULTS / "main" / "dasde_net.csv")
    assert len(ours) == 690, len(ours)
    return ours.set_index(["ds", "k"]).sort_index()


def load_baseline(arm, index=("dataset", "seed", "fold")):
    df = read_csv(RESULTS / "main" / "baselines" / f"{arm}.csv")
    assert len(df) == 690, (arm, len(df))
    return df.set_index(list(index)).sort_index()


_VARIANTS = {}


def load_variant(group, arm):
    """One model variant (group: ablation, controls or parameters), indexed
    by (ds, k)."""
    if group not in _VARIANTS:
        _VARIANTS[group] = read_csv(RESULTS / group / f"{group}_690.csv")
    df = _VARIANTS[group]
    df = df[df.arm == arm].drop(columns="arm")
    assert len(df) == 690 and not df.duplicated(["ds", "k"]).any(), (
        group, arm, len(df))
    return df.set_index(["ds", "k"]).sort_index()


def variant_arms(group):
    load_variant(group, read_csv(RESULTS / group
                                 / f"{group}_690.csv").arm.iloc[0])
    return list(dict.fromkeys(_VARIANTS[group].arm))


def load_preds(name):
    """Per-split predictions bundled in results/preds/<name>.npz.

    Returns {(dataset, k): {"pred", "proba", "te", "classes"}}.
    """
    z = np.load(PREDS / f"{name}.npz", allow_pickle=False)
    out = {}
    for key in z.files:
        ds, k, field = key.split("__")
        out.setdefault((ds, int(k[1:])), {})[field] = z[key]
    return out


def dataset_meta():
    """n, number of classes L and imbalance ratio IR computed from raw.npz."""
    rows = []
    for d in sorted(p.name for p in DATA.iterdir() if p.is_dir()):
        y = np.asarray(np.load(DATA / d / "raw.npz")["y"]).ravel()
        _, cnt = np.unique(y, return_counts=True)
        rows.append(dict(name=d, n=len(y), L=len(cnt),
                         imbalance=cnt.max() / cnt.min()))
    return pd.DataFrame(rows).set_index("name")


def paired_wilcoxon(x, y=None):
    """Two-sided Wilcoxon signed-rank p-value (scipy defaults: zero
    differences are discarded). p = 1 when every difference is zero."""
    from scipy.stats import wilcoxon
    try:
        return float(wilcoxon(x).pvalue if y is None
                     else wilcoxon(x, y).pvalue)
    except ValueError:
        return 1.0


def conflict(d):
    """True when the signed-rank test on the differences d is significant
    (p < 0.05) but its direction, the sign of the rank sum, is opposite to the
    sign of the mean difference. This happens when a few large differences
    set the mean. Such cells are marked with a double dagger instead of stars
    and are not interpreted."""
    from scipy.stats import rankdata
    d = np.asarray(d, dtype=float)
    nz = d[d != 0]
    if len(nz) == 0 or paired_wilcoxon(d) >= 0.05:
        return False
    r = rankdata(np.abs(nz))
    return bool((r[nz > 0].sum() - r[nz < 0].sum()) * d.mean() < 0)


def holm(pvals):
    """Holm step-down adjusted p-values."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def ensure_dirs():
    for d in (STATS, FIGS, TABLES):
        d.mkdir(parents=True, exist_ok=True)
