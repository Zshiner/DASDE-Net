"""Write baselines/CARDS.md, the settings of every baseline, from the code.

Search spaces of the classical baselines are read off ``classical_tpe.sample_params``
(RealMLP: ``realmlp_tpe.sample_params``) with a recording trial object, so the
card cannot drift from the code. The script then checks every tuned
hyperparameter value stored in ``results/main/baselines/<arm>.csv`` and
``results/tcm/baselines/<arm>.csv`` (column ``params``) against that space
and writes the outcome into the card. The
foundation models take their checkpoints from the names in
``foundation_models.py``.

Usage (from the package root)::

    python baselines/make_cards.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import classical_tpe  # noqa: E402

RES = ROOT / "results" / "main" / "baselines"
RES_TCM = ROOT / "results" / "tcm" / "baselines"
OUT = HERE / "CARDS.md"

# arms whose search space lives in classical_tpe.sample_params
SPACE_ARMS = ["xgboost", "lightgbm", "catboost", "gradient_boosting",
              "adaboost", "random_forest", "extra_trees", "decision_tree",
              "logistic_regression", "svm", "knn"]
NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
         "gradient_boosting": "GradientBoosting", "adaboost": "AdaBoost",
         "random_forest": "RandomForest", "extra_trees": "ExtraTrees",
         "decision_tree": "DecisionTree",
         "logistic_regression": "LogisticRegression", "svm": "SVM",
         "knn": "kNN", "naive_bayes": "NaiveBayes", "ebm": "EBM",
         "realmlp": "RealMLP", "tabpack": "TabPack",
         "tabpfn35": "TabPFN-3.5", "kumo": "Kumo-Tabular",
         "tabpfn3": "TabPFN-3",
         "tabicl": "TabICLv2", "tabdpt": "TabDPT v1.2"}
# settings fixed in classical_tpe.make_est (and in shard_task for lightgbm)
FIXED = {
    "xgboost": "XGBClassifier(tree_method='hist', n_jobs=1); labels re-encoded "
               "per fold with LabelEncoder",
    "lightgbm": "LGBMClassifier(n_jobs=1, subsample_freq=1, verbose=-1)",
    "catboost": "CatBoostClassifier(thread_count=1, verbose=0); the 24 "
                "soybean splits in `catboost_parallel_splits.csv` were run with "
                "`catboost_parallel.py`, which fits the three inner folds in parallel "
                "with thread_count=8",
    "gradient_boosting": "sklearn GradientBoostingClassifier",
    "adaboost": "sklearn AdaBoostClassifier",
    "random_forest": "sklearn RandomForestClassifier(n_jobs=1)",
    "extra_trees": "sklearn ExtraTreesClassifier(n_jobs=1)",
    "decision_tree": "sklearn DecisionTreeClassifier",
    "logistic_regression": "StandardScaler + LogisticRegression(penalty="
                           "'elasticnet', solver='saga', max_iter=10000)",
    "svm": "StandardScaler + SVC(probability=False, max_iter=200000, "
           "cache_size=1000); AUROC and AUPRC use decision_function scores",
    "knn": "StandardScaler + KNeighborsClassifier",
}



class Recorder:
    """Optuna-like trial that records every suggest_* call."""

    def __init__(self, pick: int):
        self.pick, self.space = pick, {}

    def suggest_int(self, name, low, high, step=1, log=False):
        self.space[name] = ("int", low, high, log)
        return low

    def suggest_float(self, name, low, high, step=None, log=False):
        self.space[name] = ("float", low, high, log)
        return low

    def suggest_categorical(self, name, choices):
        self.space[name] = ("cat", list(choices))
        return choices[self.pick % len(choices)]


def space_of(arm: str, n_train: int) -> dict:
    space = {}
    for pick in range(32):            # cycles categoricals, reaches branches
        rec = Recorder(pick)
        if arm == "realmlp":
            import realmlp_tpe
            realmlp_tpe.sample_params(rec)
        else:
            classical_tpe.sample_params(arm, rec, n_train)
        space.update(rec.space)
    return space




def describe(spec, n_dependent=False) -> str:
    if spec[0] == "cat":
        return "{" + ", ".join(repr(c) for c in spec[1]) + "}"
    kind, low, high, log = spec
    s = f"{kind} [{low:g}, {high:g}]" + (", log scale" if log else "")
    return s + (" (upper bound min(51, n-1), at least 2; n = training-fold "
                "size)" if n_dependent else "")


PAIR = re.compile(r"'(\w+)':\s*('[^']*'|[^,}]+)")


def parse_params(s: str) -> dict:
    """Parse the params column; it is cut at 400 characters, so a cut final
    pair is dropped."""
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        out = {}
        for k, v in PAIR.findall(s):
            try:
                out[k] = ast.literal_eval(v.strip())
            except (ValueError, SyntaxError):
                pass               # the cut pair
        return out


def inside(v, spec) -> bool:
    if spec[0] == "cat":
        return any(v == c and type(v) is type(c) or (v is None and c is None)
                   or (isinstance(v, float) and isinstance(c, (int, float))
                       and not isinstance(c, bool) and v == c)
                   for c in spec[1])
    _, low, high, _ = spec
    return isinstance(v, (int, float)) and low - 1e-12 <= v <= high + 1e-12


def check(arm: str, space: dict, n_dep: set, res: Path = None) -> str:
    f = (RES if res is None else res) / f"{arm}.csv"
    d = pd.read_csv(f)
    n_split = n_val = n_bad = n_cut = 0
    bad = []
    for s in d["params"].astype(str):
        p = parse_params(s)
        n_split += 1
        n_cut += len(s) >= 400
        for k, v in p.items():
            if k not in space:
                if not (arm == "lightgbm" and k in ("subsample_freq", "verbose")):
                    bad.append(f"{k} not in space")
                    n_bad += 1
                continue
            if k in n_dep:          # bound depends on the training-fold size
                ok = isinstance(v, int) and 1 <= v <= 51
            else:
                ok = inside(v, space[k])
            n_val += 1
            if not ok:
                n_bad += 1
                bad.append(f"{k}={v!r}")
    msg = (f"{n_split} splits, {n_val} recorded values checked, "
           f"{n_bad} outside the space")
    if n_cut:
        msg += f" ({n_cut} params strings cut at 400 characters, last pair skipped)"
    if bad:
        msg += "; first problems: " + ", ".join(bad[:5])
    return msg, n_bad


def main() -> int:
    lines = [
        "# Baseline settings",
        "",
        "Generated by `baselines/make_cards.py` from the code; do not edit by "
        "hand. Every tuned baseline is searched per training fold with Optuna "
        "TPE, 200 trials, sampler seed `seed*1000+k`, maximising the macro-F1 "
        "of an inner stratified 3-fold cross-validation "
        "(`StratifiedKFold(3, shuffle=True, random_state=seed)`), then refitted "
        "on the whole training fold with the best values (RealMLP sets aside "
        "its internal validation split again in this fit, see its card). "
        "Tree counts are part "
        "of the space and no early stopping is used. Runner: "
        "`baselines/classical_tpe.py` unless stated otherwise. The TPE trajectory "
        "depends on the optuna version: the released splits were run with "
        "optuna 4.8.0 and scikit-learn 1.8.0 (`requirements-baselines.txt`), "
        "CatBoost with numpy 2.4.6, scikit-learn 1.9.0, optuna 4.9.0 and "
        "catboost 1.2.10 (`requirements-catboost.txt`).",
        "",
    ]
    total_bad = 0
    for arm in SPACE_ARMS:
        space = space_of(arm, 10**6)
        small = space_of(arm, 10)
        n_dep = {k for k in space if space[k] != small.get(k)}
        lines += [f"## {NAMES[arm]} (`{arm}`)", "",
                  f"Fixed: {FIXED[arm]}.", ""]
        lines += ["| Hyperparameter | Space |", "|---|---|"]
        for k, spec in space.items():
            lines.append(f"| `{k}` | {describe(spec, k in n_dep)} |")
        if arm == "svm":
            lines.append("| | `degree` is searched only when `kernel` is "
                         "`'poly'` |")
        msg, n_bad = check(arm, space, n_dep)
        total_bad += n_bad
        lines += ["", f"Check against `results/main/baselines/{arm}.csv`: "
                  f"{msg}.", ""]
        msg, n_bad = check(arm, space, n_dep, RES_TCM)
        total_bad += n_bad
        lines += [f"Check against `results/tcm/baselines/{arm}.csv`: "
                  f"{msg}.", ""]

    lines += ["## NaiveBayes (`naive_bayes`)", "",
              "sklearn `GaussianNB()` at its defaults, no search (the params "
              "column is `{}`). Runner: `baselines/classical_tpe.py`.", "",
              "## EBM (`ebm`)", "",
              "interpret `ExplainableBoostingClassifier(random_state=seed, "
              "n_jobs=1)`, every other setting at its library default, no "
              "search (the params column is `default`). Runner: "
              "`baselines/ebm_default.py` (interpret-core 0.7.8).", ""]

    space = space_of("realmlp", 10**6)
    lines += ["## RealMLP (`realmlp`)", "",
              "Fixed: pytabkit `RealMLP_TD_Classifier(random_state=seed, "
              "n_cv=1, n_refit=0, device='cpu', n_threads=1)`. The model "
              "keeps its own "
              "preprocessing and picks its best epoch on an internal "
              "validation split of the data it is fitted on. HPO space of "
              "Holzmueller et al. (2024) with uniform weights on the "
              "categorical options; `hidden_sizes` codes `256x3` = [256, 256, "
              "256], `64x5` = five layers of 64, `512x1` = [512]. Runner: "
              "`baselines/realmlp_tpe.py`.", "",
              "| Hyperparameter | Space |", "|---|---|"]
    for k, spec in space.items():
        lines.append(f"| `{k}` | {describe(spec)} |")
    msg, n_bad = check("realmlp", space, set())
    total_bad += n_bad
    lines += ["", "Check against `results/main/baselines/realmlp.csv`: "
              f"{msg}.", ""]
    msg, n_bad = check("realmlp", space, set(), RES_TCM)
    total_bad += n_bad
    lines += ["Check against `results/tcm/baselines/realmlp.csv`: "
              f"{msg}.", ""]

    src = (HERE / "foundation_models.py").read_text(encoding="utf-8")
    ckpt = dict(re.findall(r'"(\w+)":\s*f"\{W\}/([^"]+)"', src))
    lines += ["## Tabular foundation models", "",
              "No tuning; each training fold is the in-context set, inference "
              "on a GPU. Runner: `baselines/foundation_models.py`. For TabDPT "
              "(tabdpt 1.2.0) the predicted labels come from the default "
              "`predict` of the package, which averages eight ensemble passes, "
              "and the class probabilities from `predict_proba`, a single "
              "pass; the class order is that of the sorted training labels.",
              "",
              "| Model | Checkpoint |", "|---|---|"]
    for arm in ("tabpfn3", "tabicl", "tabdpt"):
        lines.append(f"| {NAMES[arm]} (`{arm}`) | `{ckpt[arm]}` |")
    lines.append("")

    src = (HERE / "new_baselines.py").read_text(encoding="utf-8")
    ckpt = dict(re.findall(r'"(\w+)":\s*f"\{W\}/([^"]+)"', src))
    lines += ["## TabPFN-3.5, Kumo-Tabular and TabPack", "",
              "No tuning; one fit and predict per split on a GPU at the "
              "package defaults. Runner: `baselines/new_baselines.py`, which "
              "also re-ran TabPFN-3, TabICLv2 and TabDPT v1.2 to store the "
              "class probabilities used by the prior correction "
              "(`experiments/prior_correction/prior_correct.py`).", "",
              "| Model | Package | Setting |", "|---|---|---|",
              f"| TabPFN-3.5 (`tabpfn35`) | tabpfn 10.3.0 | checkpoint "
              f"`{ckpt['tabpfn35']}`, package defaults |",
              "| Kumo-Tabular (`kumo`) | structured-data-models 0.3.0 | size "
              "`large` (Hugging Face `nvidia/Kumo-Tabular`), column types "
              "inferred on the training fold, 8 estimators, default recipe |",
              "| TabPack (`tabpack`) | tabpackage 0.0.2.dev0 | package "
              "defaults, `random_state` = seed of the split; fitted on a "
              "stratified 80% of the training fold with the other 20% as "
              "`extra_set` |", ""]

    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}; values outside the space: {total_bad}")
    return 1 if total_bad else 0


if __name__ == "__main__":
    sys.exit(main())
