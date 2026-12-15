"""Tuned classical baselines on CPU, one (arm, data set, split) task per process.

Arms (select with --arms): catboost, random_forest, xgboost, svm, lightgbm,
gradient_boosting, adaboost, extra_trees, logistic_regression, knn,
decision_tree, naive_bayes. The released results of all twelve arms were
produced with this file (the 24 CatBoost soybean splits with catboost_parallel.py, which
follows the same CatBoost path), CatBoost with the versions of
requirements-catboost.txt and the other arms with those of
requirements-baselines.txt (see README).
EBM, RealMLP and the foundation models have runners of their own.
Protocol: TPE with 200 trials (Optuna, sampler seed 1000 * seed + k) on the
inner StratifiedKFold(3, shuffle=True, random_state=seed) of the outer
training fold (folds.npz, 30 splits per data set); macro-F1 objective; the
best parameters are refit on the whole training fold and scored on the test
fold; failures are recorded as NaN. naive_bayes runs at the library defaults
without search. The search spaces are listed in CARDS.md. The SVM runs with
probability=False; its AUROC and AUPRC use the decision_function scores
(ext_metrics).

Usage: python classical_tpe.py --arms svm,knn --part K --nparts 50
Output: classical_tpe_p{K}.csv in the working directory; with WB_PRED_DIR set, the
test predictions of every split are saved as well.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ARMS = ("catboost", "random_forest", "xgboost", "svm", "lightgbm",
        "gradient_boosting", "adaboost", "extra_trees", "logistic_regression",
        "knn", "decision_tree", "naive_bayes")
COST_W = {"catboost": 1000, "random_forest": 60, "xgboost": 25, "svm": 40,
          "gradient_boosting": 15, "adaboost": 10, "lightgbm": 8,
          "extra_trees": 6, "logistic_regression": 5, "knn": 1,
          "decision_tree": 1, "naive_bayes": 0.2}  # relative cost, task order only


def sample_params(arm, trial, n_train):
    t = trial
    if arm == "lightgbm":
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 4000),
            learning_rate=t.suggest_float("learning_rate", 1e-3, 0.5,
                                          log=True),
            num_leaves=t.suggest_int("num_leaves", 4, 255),
            max_depth=t.suggest_categorical(
                "max_depth", [-1, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]),
            min_child_samples=t.suggest_int("min_child_samples", 5, 100),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
            reg_alpha=t.suggest_categorical(
                "reg_alpha", [0.0, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0,
                              10.0, 50.0, 100.0]),
            reg_lambda=t.suggest_categorical(
                "reg_lambda", [0.0, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0,
                               10.0, 50.0, 100.0]),
            subsample_freq=1, verbose=-1)
    if arm == "gradient_boosting":
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 2000),
            learning_rate=t.suggest_float("learning_rate", 1e-3, 0.5,
                                          log=True),
            max_depth=t.suggest_int("max_depth", 1, 15),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            min_samples_split=t.suggest_int("min_samples_split", 2, 30),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 30),
            max_features=t.suggest_categorical(
                "max_features", [None, "sqrt", "log2", 0.3, 0.5, 0.7,
                                 0.8, 0.9, 1.0]))
    if arm == "extra_trees":
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 2000),
            max_features=t.suggest_categorical(
                "max_features", ["sqrt", "log2", 0.1, 0.15, 0.2, 0.25, 0.3,
                                 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                                 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]),
            max_depth=t.suggest_categorical(
                "max_depth", [None, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15,
                              20, 25, 30, 40, 50]),
            min_samples_split=t.suggest_int("min_samples_split", 2, 50),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 50),
            criterion=t.suggest_categorical("criterion",
                                            ["gini", "entropy"]),
            bootstrap=t.suggest_categorical("bootstrap", [False, True]))
    if arm == "adaboost":
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 1000),
            learning_rate=t.suggest_float("learning_rate", 1e-3, 3.0,
                                          log=True))
    if arm == "decision_tree":
        return dict(
            max_depth=t.suggest_categorical(
                "max_depth", [None, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14,
                              16, 18, 20, 25, 30, 40, 50]),
            min_samples_split=t.suggest_int("min_samples_split", 2, 50),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 50),
            criterion=t.suggest_categorical("criterion",
                                            ["gini", "entropy"]),
            max_features=t.suggest_categorical(
                "max_features", [None, "sqrt", "log2", 0.2, 0.3, 0.4, 0.5,
                                 0.6, 0.7, 0.8, 0.9, 1.0]))
    if arm == "logistic_regression":
        return dict(
            C=t.suggest_float("C", 1e-4, 1e4, log=True),
            l1_ratio=t.suggest_float("l1_ratio", 0.0, 1.0))
    if arm == "svm":
        p = dict(
            C=t.suggest_float("C", 1e-4, 1e4, log=True),
            kernel=t.suggest_categorical(
                "kernel", ["rbf", "linear", "poly", "sigmoid"]),
            gamma=t.suggest_categorical(
                "gamma", ["scale", "auto", 1e-5, 2e-5, 5e-5, 1e-4, 2e-4,
                          5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1,
                          0.2, 0.5, 1.0, 2.0, 5.0, 10.0]),
            coef0=t.suggest_float("coef0", -1.0, 1.0))
        if p["kernel"] == "poly":
            p["degree"] = t.suggest_int("degree", 2, 5)
        return p
    if arm == "knn":
        return dict(
            n_neighbors=t.suggest_int("n_neighbors", 1,
                                      max(2, min(51, n_train - 1))),
            weights=t.suggest_categorical("weights",
                                          ["uniform", "distance"]),
            p=t.suggest_categorical("p", [1, 2]))
    if arm == "catboost":
        # Unified tree-count protocol: the tree count (iterations) is part of
        # the space and chosen by TPE, as for lightgbm and gradient_boosting;
        # no early-stopping wrapper.
        return dict(
            iterations=t.suggest_int("iterations", 50, 4000),
            learning_rate=t.suggest_float("learning_rate", 0.005, 0.5,
                                          log=True),
            depth=t.suggest_int("depth", 2, 10),
            l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.5, 100.0,
                                        log=True),
            bagging_temperature=t.suggest_float("bagging_temperature",
                                                0.0, 1.0),
            random_strength=t.suggest_float("random_strength", 0.001,
                                            10.0, log=True),
            border_count=t.suggest_categorical("border_count",
                                               [32, 64, 128, 254]))
    if arm == "xgboost":
        # The tree count (n_estimators) is part of the space (unified
        # tree-count protocol, as for catboost).
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 4000),
            learning_rate=t.suggest_float("learning_rate", 0.005, 0.5,
                                          log=True),
            max_depth=t.suggest_int("max_depth", 2, 12),
            min_child_weight=t.suggest_float("min_child_weight", 0.1,
                                             100.0, log=True),
            subsample=t.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
            colsample_bylevel=t.suggest_float("colsample_bylevel", 0.3,
                                              1.0),
            gamma=t.suggest_float("gamma", 1e-8, 10.0, log=True),
            reg_alpha=t.suggest_float("reg_alpha", 1e-8, 100.0, log=True),
            reg_lambda=t.suggest_float("reg_lambda", 1e-8, 100.0,
                                       log=True))
    if arm == "random_forest":
        # Search space listed in CARDS.md.
        return dict(
            n_estimators=t.suggest_int("n_estimators", 50, 2000),
            max_features=t.suggest_categorical(
                "max_features", ["sqrt", "log2", None, 0.3, 0.5, 0.7]),
            max_depth=t.suggest_categorical("max_depth",
                                            [None, 4, 8, 16, 32]),
            min_samples_split=t.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 20),
            criterion=t.suggest_categorical("criterion",
                                            ["gini", "entropy"]),
            bootstrap=t.suggest_categorical("bootstrap", [True, False]))
    return {}


class _XGB:
    """XGBoost wrapper: labels are re-encoded per fold (guards against a
    known crash).
    Unified tree-count protocol: n_estimators is chosen by TPE from the space,
    no early-stopping hold-out, the model is fit on the whole training input.
    """

    def __init__(self, seed, params):
        self.seed, self.params = int(seed), dict(params)

    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
        self._le = LabelEncoder().fit(y)
        ye = self._le.transform(y)
        self.classes_ = self._le.classes_
        self._m = XGBClassifier(
            tree_method="hist", random_state=self.seed, n_jobs=1,
            verbosity=0, **self.params)
        self._m.fit(X, ye, verbose=False)
        return self

    def predict(self, X):
        return self._le.inverse_transform(self._m.predict(X))

    def predict_proba(self, X):
        return self._m.predict_proba(X)


class _CAT:
    """CatBoost wrapper. Unified tree-count protocol (as in _XGB):
    iterations is chosen by TPE from the space, no early-stopping hold-out, the
    model is fit on the whole training input.
    """

    def __init__(self, seed, params):
        self.seed, self.params = int(seed), dict(params)

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self._m = CatBoostClassifier(
            random_seed=self.seed, verbose=0,
            thread_count=1, allow_writing_files=False, **self.params)
        self._m.fit(X, y)
        self.classes_ = self._m.classes_
        return self

    def predict(self, X):
        return np.asarray(self._m.predict(X)).ravel()

    def predict_proba(self, X):
        return self._m.predict_proba(X)


def make_est(arm, params, seed):
    if arm == "xgboost":
        return _XGB(seed, params)
    if arm == "catboost":
        return _CAT(seed, params)
    if arm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, n_jobs=1,
                                      **params)
    if arm == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=1, **params)
    if arm == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=seed, **params)
    if arm == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(random_state=seed, n_jobs=1, **params)
    if arm == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier
        return AdaBoostClassifier(random_state=seed, **params)
    if arm == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, **params)
    if arm == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="elasticnet", solver="saga", max_iter=10000,
            random_state=seed, n_jobs=1, **params))
    if arm == "svm":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        # max_iter guard (applied to the whole svm arm): with the default -1
        # (no limit), a C/gamma trial can spin for hours without converging.
        # The cap applies to every trial and to the refit; a configuration
        # that reaches it, including a selected one, is evaluated at the
        # solution of the solver at that point. CARDS.md lists this cap.
        return make_pipeline(StandardScaler(), SVC(
            probability=False, cache_size=1000, random_state=seed,
            max_iter=200_000, **params))
    if arm == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_jobs=1, **params))
    from sklearn.naive_bayes import GaussianNB
    return GaussianNB()
# Preprocessing rule: scale-sensitive arms get a StandardScaler (fit within the
# fold through the Pipeline, so nothing leaks); tree models and naive Bayes are
# scale invariant and get none.


def ext_metrics(y_true, pred, P, cls, S=None):
    """Extended metric columns (multi-metric evaluation for RQ1). Each
    metric falls back to NaN on error, and the macro_f1 computation is left
    untouched. Models without predict_proba (SVM) pass their decision_function
    scores as S, from which AUROC and AUPRC are computed.
    """
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score,
                                 roc_auc_score)
    o = {}

    def _try(k, fn):
        try:
            o[k] = float(fn())
        except Exception:
            o[k] = float("nan")

    _try("accuracy", lambda: accuracy_score(y_true, pred))
    _try("bal_acc", lambda: balanced_accuracy_score(y_true, pred))
    _try("weighted_f1", lambda: f1_score(y_true, pred, average="weighted",
                                         zero_division=0))

    def _gm():
        rs = []
        for c in cls:
            mk = (y_true == c)
            if mk.sum():
                rs.append(float((pred[mk] == c).mean()))
        if not rs:
            raise ValueError
        return float(np.exp(np.mean(np.log(np.maximum(rs, 1e-12)))))

    _try("gmean", _gm)

    def _prep():
        Pn = np.asarray(P, dtype=float)
        Pn = Pn / np.maximum(Pn.sum(1, keepdims=True), 1e-12)
        Yb = np.stack([(y_true == c).astype(int) for c in cls], 1)
        return Yb, Pn, Yb.sum(0) > 0

    def _auroc():
        Yb, Pn, keep = _prep()
        if keep.sum() < 2:
            raise ValueError
        if len(cls) == 2:
            return roc_auc_score(Yb[:, 1], Pn[:, 1])
        return roc_auc_score(Yb[:, keep], Pn[:, keep], average="macro")

    def _auprc():
        Yb, Pn, keep = _prep()
        if keep.sum() < 2:
            raise ValueError
        if len(cls) == 2:
            return average_precision_score(Yb[:, 1], Pn[:, 1])
        return average_precision_score(Yb[:, keep], Pn[:, keep],
                                       average="macro")

    def _scores():
        # models without predict_proba (SVM): decision_function scores, the
        # score of cls[1] on binary sets and one column per class otherwise,
        # without row normalisation (the scores are signed)
        Sn = np.asarray(S, dtype=float)
        Yb = np.stack([(y_true == c).astype(int) for c in cls], 1)
        keep = Yb.sum(0) > 0
        if keep.sum() < 2:
            raise ValueError
        if len(cls) == 2:
            return Yb[:, 1], (Sn if Sn.ndim == 1 else Sn[:, 1]), {}
        return Yb[:, keep], Sn[:, keep], {"average": "macro"}

    def _auroc_s():
        yb, sc, kw = _scores()
        return roc_auc_score(yb, sc, **kw)

    def _auprc_s():
        yb, sc, kw = _scores()
        return average_precision_score(yb, sc, **kw)

    if P is not None:
        _try("auroc", _auroc)
        _try("auprc", _auprc)
    elif S is not None:
        _try("auroc", _auroc_s)
        _try("auprc", _auprc_s)
    else:
        o["auroc"], o["auprc"] = float("nan"), float("nan")
    try:
        pc = f1_score(y_true, pred, average=None, labels=list(cls),
                      zero_division=0)
        o["pc_f1"] = ";".join(f"{v:.4f}" for v in pc)
    except Exception:
        o["pc_f1"] = ""
    return o


EXT_FIELDS = ["accuracy", "bal_acc", "weighted_f1", "gmean",
              "auroc", "auprc", "pc_f1"]


def load(root, ds, k):
    p = Path(root) / ds
    raw = np.load(p / "raw.npz", allow_pickle=True)
    z = np.load(p / "folds.npz", allow_pickle=True)
    r, f = z["meta"][k]
    return (raw["X"], raw["y"], z[f"train_{k}"], z[f"test_{k}"],
            int(r), int(f))


def shard_task(t):
    root, ds, k, arm = t
    t0 = time.time()
    try:
        import optuna
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        X, y, tr, te, seed, fold = load(root, ds, k)
        Xt, yt = X[tr], y[tr]
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        splits = list(cv.split(Xt, yt))

        base = arm
        if base == "naive_bayes":
            best_params = {}
        else:
            def objective(trial):
                params = sample_params(base, trial, len(Xt))
                sc = []
                for itr, iva in splits:
                    m = make_est(arm, params, seed)
                    m.fit(Xt[itr], yt[itr])
                    sc.append(f1_score(yt[iva], m.predict(Xt[iva]),
                                       average="macro", zero_division=0))
                return float(np.mean(sc))

            sampler = optuna.samplers.TPESampler(seed=seed * 1000 + k)
            study = optuna.create_study(direction="maximize",
                                        sampler=sampler)
            study.optimize(objective, n_trials=200,
                           catch=(Exception,))
            fixed = ({"subsample_freq": 1, "verbose": -1}
                     if base == "lightgbm" else {})
            best_params = {**study.best_params, **fixed}

        m = make_est(arm, best_params, seed)
        m.fit(Xt, yt)
        pred = m.predict(X[te])
        mf1 = float(f1_score(y[te], pred, average="macro",
                             zero_division=0))
        try:
            P_, cls_ = m.predict_proba(X[te]), m.classes_
        except Exception:
            P_, cls_ = None, getattr(m, "classes_", np.unique(yt))
        S_ = None
        if P_ is None:             # SVM: AUROC and AUPRC from decision scores
            try:
                S_ = np.asarray(m.decision_function(X[te]))
            except Exception:      # noqa: BLE001
                S_ = None
        pd_ = os.environ.get("WB_PRED_DIR")
        if pd_:
            # Save the predictions of every model and seed, so that further
            # metrics and case analyses need no rerun.
            try:
                d = os.path.join(pd_, arm)
                os.makedirs(d, exist_ok=True)
                kw = dict(pred=np.asarray(pred), te=np.asarray(te),
                          classes=np.asarray(cls_))
                if P_ is not None:
                    kw["proba"] = np.asarray(P_)
                if S_ is not None:
                    kw["score"] = S_
                np.savez_compressed(
                    os.path.join(d, f"{ds}_k{k}.npz"), **kw)
            except Exception:
                pass
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=mf1, params=str(best_params)[:400],
                    sec=round(time.time() - t0, 1),
                    **ext_metrics(y[te], pred, P_, cls_, S_))
    except Exception as e:  # noqa: BLE001
        try:
            X, y, tr, te, seed, fold = load(root, ds, k)
        except Exception:
            seed, fold = -1, -1
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=float("nan"), params="",
                    sec=f"FAILED:{type(e).__name__}:{e}"[:150])


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/singlelabel")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=50)
    ap.add_argument("--workers", type=int, default=106)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of ARMS")
    a = ap.parse_args()
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    for arm in arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}")
    import csv
    import pandas as pd

    done = set()
    for f in glob.glob("classical_tpe_p*.csv"):
        try:
            old = pd.read_csv(f)
            old = old[old.dataset != "dataset"]
            done |= set(zip(old.group, old.dataset,
                            old.seed.astype(int), old.fold.astype(int)))
        except Exception:
            pass

    root = Path(a.data_root)
    sizes = {d.name: (d / "raw.npz").stat().st_size
             for d in root.iterdir() if (d / "raw.npz").exists()}

    # Full task list: slow arms x large data sets first (fixed order) -> modulo
    # partition -> drop finished tasks (filtering after the modulo leaves no
    # gaps). Every task carries its own seeds, so the order does not matter.
    entries = []
    for ds, sz in sizes.items():
        z = np.load(root / ds / "folds.npz", allow_pickle=True)
        meta = [(int(r), int(f)) for r, f in z["meta"]]
        for arm in arms:
            for k, (r, f) in enumerate(meta):
                entries.append((COST_W[arm] * sz, ds, k, arm, r, f))
    entries.sort(key=lambda x: -x[0])
    all_tasks = [(str(root), ds, k, arm, r, f)
                 for _, ds, k, arm, r, f in entries]
    mine = [t for i, t in enumerate(all_tasks) if i % a.nparts == a.part]
    tasks = [t[:4] for t in mine if (t[3], t[1], t[4], t[5]) not in done]
    print(f"classical_tpe part{a.part}: {len(tasks)} tasks to run", flush=True)

    from multiprocessing import Pool
    out = Path(f"classical_tpe_p{a.part}.csv")
    header = not out.exists()
    n = 0
    with Pool(min(a.workers, max(len(tasks), 1)),
              initializer=_init_worker) as pool, \
            open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "group", "dataset", "seed", "fold", "macro_f1", "params",
            "sec"] + EXT_FIELDS)
        if header:
            w.writeheader()
        for r in pool.imap_unordered(shard_task, tasks):
            w.writerow(r)
            fh.flush()
            n += 1
            if n % 10 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}]", flush=True)


if __name__ == "__main__":
    main()
