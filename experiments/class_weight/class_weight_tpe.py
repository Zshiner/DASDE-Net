# -*- coding: utf-8 -*-
"""Runner of the class-weighted baseline comparison (RQ5; the main
experiment is untouched).

Seven baseline arms get the class-weight parameter that the model itself
provides added to their search space; the rest of the protocol is word for
word that of classical_tpe (TPE 200 trials, TPESampler(seed*1000+k), inner
StratifiedKFold(3, random_state=seed), macro-F1 objective, refit of the
best parameters on the whole training fold, preprocessing rule, SVM
max_iter guard, unified tree-count protocol):

  random_forest_cw / extra_trees_cw  class_weight in {none, balanced,
                                     balanced_subsample}
  decision_tree_cw / logistic_regression_cw / svm_cw / lightgbm_cw
                                     class_weight in {none, balanced}
  xgboost_cw                         scale_pos_weight in {none, balanced}
                                     on binary sets only (balanced =
                                     negative/positive ratio of the
                                     training fold, the model's native
                                     definition); on multiclass sets the
                                     space equals that of the original arm
                                     (xgboost has no constructor-level
                                     multiclass weight; the paper states
                                     this)

catboost is left out (adding auto_class_weights means retuning the whole
arm, 690 splits x 200 trials; the recorded CatBoost times of the main
experiment are in outputs/stats/efficiency.csv, and the paper leaves it out
for this cost).
gradient_boosting/adaboost/knn/ebm have no constructor-level class-weight
parameter and do not apply; naive_bayes runs at the library defaults without
search in the main experiment, and the RealMLP runner has no class-weight
parameter, so neither is part of this check.
svm_cw scores AUROC and AUPRC with decision_function, as classical_tpe.ext_metrics.

The output columns match the baseline CSVs of the main experiment exactly
(group..pc_f1,params,sec), written to out_cw690/cw690_p<i>.csv; predictions
are saved to WB_PRED_DIR.
Environment variables: SL_SHARD="i/N", SL_OUT_DIR, WB_PRED_DIR, NP,
SL_SMOKE, SL_ARMS. Resumable; slow arms and large data sets first (measured
mean sec as the cost weight).
Run from the package root (the data are read from data/singlelabel/).
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
          "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np  # noqa: E402

SETS = ["SPECT", "SPECTF", "analcatdata_authorship", "anneal",
        "blood-transfusion-service-center", "breast-cancer", "car",
        "cleveland", "climate-model-simulation-crashes", "credit-g",
        "dermatology", "haberman", "hepatitis", "ilpd", "kc1", "kc2",
        "pc1", "pc3", "pc4", "solar-flare", "soybean", "thyroid-new",
        "yeast"]
ARMS = ["xgboost_cw", "lightgbm_cw", "random_forest_cw",
        "extra_trees_cw", "decision_tree_cw", "logistic_regression_cw",
        "svm_cw"]
COST_W = {"random_forest_cw": 597, "xgboost_cw": 260,
          "extra_trees_cw": 194, "lightgbm_cw": 154,
          "logistic_regression_cw": 147, "svm_cw": 28,
          "decision_tree_cw": 14}  # mean sec of original arms; ordering only
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "accuracy",
          "bal_acc", "weighted_f1", "gmean", "auroc", "auprc",
          "pc_f1", "params", "sec"]


def sample_params(arm, trial, n_train, n_classes):
    """Original spaces copied verbatim from classical_tpe.sample_params, with the
    native class-weight dimension appended.
    """
    t = trial
    if arm == "lightgbm_cw":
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
            class_weight=t.suggest_categorical("class_weight",
                                               ["none", "balanced"]),
            subsample_freq=1, verbose=-1)
    if arm == "extra_trees_cw":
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
            bootstrap=t.suggest_categorical("bootstrap", [False, True]),
            class_weight=t.suggest_categorical(
                "class_weight", ["none", "balanced",
                                 "balanced_subsample"]))
    if arm == "decision_tree_cw":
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
                                 0.6, 0.7, 0.8, 0.9, 1.0]),
            class_weight=t.suggest_categorical("class_weight",
                                               ["none", "balanced"]))
    if arm == "logistic_regression_cw":
        return dict(
            C=t.suggest_float("C", 1e-4, 1e4, log=True),
            l1_ratio=t.suggest_float("l1_ratio", 0.0, 1.0),
            class_weight=t.suggest_categorical("class_weight",
                                               ["none", "balanced"]))
    if arm == "svm_cw":
        p = dict(
            C=t.suggest_float("C", 1e-4, 1e4, log=True),
            kernel=t.suggest_categorical(
                "kernel", ["rbf", "linear", "poly", "sigmoid"]),
            gamma=t.suggest_categorical(
                "gamma", ["scale", "auto", 1e-5, 2e-5, 5e-5, 1e-4, 2e-4,
                          5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1,
                          0.2, 0.5, 1.0, 2.0, 5.0, 10.0]),
            coef0=t.suggest_float("coef0", -1.0, 1.0),
            class_weight=t.suggest_categorical("class_weight",
                                               ["none", "balanced"]))
        if p["kernel"] == "poly":
            p["degree"] = t.suggest_int("degree", 2, 5)
        return p
    if arm == "random_forest_cw":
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
            bootstrap=t.suggest_categorical("bootstrap", [True, False]),
            class_weight=t.suggest_categorical(
                "class_weight", ["none", "balanced",
                                 "balanced_subsample"]))
    if arm == "xgboost_cw":
        p = dict(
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
        if n_classes == 2:
            p["spw"] = t.suggest_categorical("spw", ["none", "balanced"])
        return p
    raise SystemExit(f"unknown arm {arm}")


class _XGBCW:
    """XGBoost wrapper (as classical_tpe._XGB) plus native binary scale_pos_weight.
    With spw=balanced it is the negative/positive ratio of the training fold
    (class 1 after LabelEncoder is the positive class).
    """

    def __init__(self, seed, params):
        self.seed, self.params = int(seed), dict(params)

    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
        prm = dict(self.params)
        spw = prm.pop("spw", "none")
        self._le = LabelEncoder().fit(y)
        ye = self._le.transform(y)
        self.classes_ = self._le.classes_
        if spw == "balanced" and len(self.classes_) == 2:
            n_pos = int((ye == 1).sum())
            prm["scale_pos_weight"] = float((ye == 0).sum()
                                            / max(n_pos, 1))
        self._m = XGBClassifier(
            tree_method="hist", random_state=self.seed, n_jobs=1,
            verbosity=0, **prm)
        self._m.fit(X, ye, verbose=False)
        return self

    def predict(self, X):
        return self._le.inverse_transform(self._m.predict(X))

    def predict_proba(self, X):
        return self._m.predict_proba(X)


def _cw(params):
    """Turn the 'none' sentinel back into None (the params column keeps
    the sentinel, which makes the adoption rate easy to count).
    """
    p = dict(params)
    if p.get("class_weight") == "none":
        p["class_weight"] = None
    return p


def make_est(arm, params, seed):
    if arm == "xgboost_cw":
        return _XGBCW(seed, params)
    if arm == "random_forest_cw":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, n_jobs=1,
                                      **_cw(params))
    if arm == "lightgbm_cw":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=1, **_cw(params))
    if arm == "extra_trees_cw":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(random_state=seed, n_jobs=1,
                                    **_cw(params))
    if arm == "decision_tree_cw":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, **_cw(params))
    if arm == "logistic_regression_cw":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="elasticnet", solver="saga", max_iter=10000,
            random_state=seed, n_jobs=1, **_cw(params)))
    if arm == "svm_cw":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        # iteration cap as in the original arm (stated in the paper's
        # implementation details)
        return make_pipeline(StandardScaler(), SVC(
            probability=False, cache_size=1000, random_state=seed,
            max_iter=200_000, **_cw(params)))
    raise SystemExit(f"unknown arm {arm}")


def ext_metrics(y_true, pred, P, cls, S=None):
    """Identical to classical_tpe.ext_metrics."""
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


def load(ds, k):
    p = Path("data/singlelabel") / ds
    raw = np.load(p / "raw.npz", allow_pickle=True)
    z = np.load(p / "folds.npz", allow_pickle=True)
    r, f = z["meta"][k]
    return (np.asarray(raw["X"], dtype=np.float64),
            np.asarray(raw["y"]).ravel(),
            z[f"train_{k}"], z[f"test_{k}"], int(r), int(f))


def shard_task(t):
    ds, k, arm = t
    t0 = time.time()
    try:
        import optuna
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        X, y, tr, te, seed, fold = load(ds, k)
        Xt, yt = X[tr], y[tr]
        n_cls = len(np.unique(yt))
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        splits = list(cv.split(Xt, yt))

        def objective(trial):
            params = sample_params(arm, trial, len(Xt), n_cls)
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
        study.optimize(objective, n_trials=200, catch=(Exception,))
        fixed = ({"subsample_freq": 1, "verbose": -1}
                 if arm == "lightgbm_cw" else {})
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
            except Exception:      # noqa: BLE001,S110
                pass
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=mf1, params=str(best_params)[:400],
                    sec=round(time.time() - t0, 1),
                    **ext_metrics(y[te], pred, P_, cls_, S_))
    except Exception as e:  # noqa: BLE001
        try:
            _, _, _, _, seed, fold = load(ds, k)
        except Exception:
            seed, fold = -1, -1
        return dict(group=arm, dataset=ds, seed=seed, fold=fold,
                    macro_f1=float("nan"), params="",
                    sec=f"FAILED:{type(e).__name__}:{e}"[:150])


def main():
    shard = os.environ.get("SL_SHARD", "0/1")
    si, sn = (int(x) for x in shard.split("/"))
    odir = Path(os.environ.get("SL_OUT_DIR", "out_cw690"))
    odir.mkdir(parents=True, exist_ok=True)
    arms = [a for a in (os.environ.get("SL_ARMS", "").split(","))
            if a.strip()] or ARMS
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a}")
    out = odir / f"cw690_p{si}.csv"
    done = set()
    if out.exists():
        for r in csv.DictReader(open(out, encoding="utf-8")):
            done.add((r["group"], r["dataset"], int(r["seed"]),
                      int(r["fold"])))
    sizes = {}
    shards = []
    for ds in SETS:
        raw = np.load(Path("data/singlelabel") / ds / "raw.npz",
                      allow_pickle=True)
        y_ = np.asarray(raw["y"]).ravel()
        sizes[ds] = len(y_) * len(np.unique(y_))
        fz = np.load(Path("data/singlelabel") / ds / "folds.npz",
                     allow_pickle=True)
        for k, (r_, f_) in enumerate(fz["meta"]):
            shards.append((ds, int(k), int(r_), int(f_)))
    tasks = [(COST_W[a] * sizes[ds], ds, k, a, r_, f_)
             for a in arms for ds, k, r_, f_ in shards]
    tasks.sort(key=lambda x: (-x[0], x[3], x[1], x[2]))
    mine = [t for i, t in enumerate(tasks) if i % sn == si]
    todo = [(ds, k, a) for _, ds, k, a, r_, f_ in mine
            if (a, ds, r_, f_) not in done]
    smoke = int(os.environ.get("SL_SMOKE", "0"))
    if smoke:
        todo = todo[:smoke]
    print(f"shard {shard}, {len(arms)} arms: {len(todo)} to run"
          f" ({len(done)} done)", flush=True)
    from multiprocessing import Pool
    header = not out.exists()
    n = 0
    t0 = time.time()
    with Pool(min(int(os.environ.get("NP", "48")),
                  max(len(todo), 1))) as pool, \
            open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if header:
            w.writeheader()
        for r in pool.imap_unordered(shard_task, todo):
            w.writerow(r)
            fh.flush()
            n += 1
            print(f"[{n}/{len(todo)}] {r['group']} {r['dataset']} "
                  f"s{r['seed']}f{r['fold']} {time.time() - t0:.0f}s",
                  flush=True)
    print("shard finished", flush=True)


if __name__ == "__main__":
    main()
