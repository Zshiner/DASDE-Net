# -*- coding: utf-8 -*-
"""Weights of DASDE-Net on two public data sets (ilpd, thyroid-new; RQ6).

    python analysis/weights_case.py [--out DIR] [--plot-only]

Per data set
  1. Train DASDE-Net on the training rows of outer split k = 0 (seed 0) and
     compare test-fold macro-F1, accuracy and the E* values with the k = 0 row
     of results/main/dasde_net.csv.
  2. dasde_net_weights.matched_table gives the weight table; its agreement with
     the model is reported for the test fold and for all samples.
  3. case_weights gives the exact weights of all samples (largest error, and
     the share of samples on which the class with the highest mean score is
     the predicted class).
  4. Reference case: continuous features take the median and categorical
     features the mode of the training rows. Neither data set has a
     missing-value marker. The explained samples are all samples of the data
     set, so that every feature value is covered.
  5. value_table, segment_weights and top_weights give the tables below. All
     weights are class-centred scores (the numbers that enter the softmax of
     the table); positive values support the class. For two classes the two
     columns are exact negatives of each other.

The shipped outputs come from the environment of the main experiment (Linux,
Python 3.12.13, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0, torch
2.12.1+cpu); versions are in summary.json. Other library versions or
processors change floating-point rounding and can change a training run.

Feature names, types and class names (fixed in SPECS and checked against the
data by check_spec, which raises on any mismatch)
  ilpd (OpenML 1480 = UCI Indian Liver Patient Dataset)
    - Columns follow the UCI attribute order; the ten observed ranges equal
      those of the UCI data (Age 4-90, TB 0.4-75, DB 0.1-19.7, ALP 63-2110,
      ALT 10-2000, AST 10-4929, TP 2.7-9.6, ALB 0.9-5.5, A/G ratio 0.3-2.8).
    - Gender takes 0/1 and is 1 for 441 rows, the 441 men of the UCI data, so
      1 = Male and 0 = Female. Both values are states rather than
      presence/absence, so Gender is categorical and its reference is the
      training mode (Male).
    - The other nine columns have at least 40 distinct values each:
      continuous, reference = training median.
    - A/G ratio equals 0.947064 (the column mean) for 4 rows, the 4 values
      missing in the UCI data, imputed upstream with the mean. No missing
      marker remains; they are ordinary values.
    - Classes: y = 0 has 416 rows and y = 1 has 167, the 416 liver patients
      and 167 non-patients of UCI, and y = 0 has the higher bilirubin
      medians: 0 = Liver patient, 1 = Non-liver patient.
  thyroid-new (OpenML 40682 = UCI new-thyroid)
    - The five columns are T3-resin uptake, total serum thyroxine (Total T4),
      total serum triiodothyronine (Total T3), basal TSH and the maximal
      change of TSH after injection of 200 micrograms of TRH (dTSH after
      TRH); the ranges equal those of the UCI data (65-144, 0.5-25.3,
      0.2-10, 0.1-56.4, -0.7-56.3). All five have at least 47 distinct
      values: continuous, reference = training median.
    - Classes: y = 0, 1, 2 have 150, 35, 30 rows, the normal, hyper and hypo
      groups of UCI; y = 1 has the highest Total T4 median, y = 2 the lowest
      Total T4 and the highest basal TSH: 0 = Normal, 1 = Hyperthyroid,
      2 = Hypothyroid.

Outputs in outputs/weights/
  <ds>_weight_table.csv   rows = feature values (features with at most four
                          values listed by value, the others cut at the first
                          three cuts accepted by component A); class columns =
                          weight relative to the reference case
  <ds>_segment_table.csv  one row per segment of component A; class columns =
                          change of the score for crossing the whole segment
                          upwards; n = samples whose value lies in the segment
  <ds>_top_weights.csv    top 5 rows per class by absolute weight
  summary.json            test-fold metrics and their difference to the
                          release file, E*, agreement, errors, versions
  weights_case.pdf / .png paper figure: the top 5 weights per class
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                     # before numpy and torch

import argparse                              # noqa: E402
import hashlib                               # noqa: E402
import json                                  # noqa: E402
import platform                              # noqa: E402
import sys                                   # noqa: E402
import time                                  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from pathlib import Path                     # noqa: E402

import numpy as np                           # noqa: E402
import pandas as pd                          # noqa: E402

PKG = Path(__file__).resolve().parent.parent
if str(PKG / "dasde_net") not in sys.path:
    sys.path.insert(0, str(PKG / "dasde_net"))

DATA = PKG / "data" / "singlelabel"
RELEASE = PKG / "results" / "main" / "dasde_net.csv"
OUT_DEFAULT = PKG / "outputs" / "weights"
FOLD_K = 0           # outer split k = 0
TOP_K = 5            # rows per class in the figure
BJT = timezone(timedelta(hours=8))
CODE = ("dasde_net.py", "dasde_net_weights.py")

SPECS = {
    "ilpd": dict(
        openml_did=1480,
        features=["Age", "Gender", "TB", "DB", "ALP", "ALT", "AST", "TP",
                  "ALB", "A/G ratio"],
        types=["continuous", "categorical"] + ["continuous"] * 8,
        levels={1: {0.0: "Female", 1.0: "Male"}},
        level_counts={1: {0.0: 142, 1.0: 441}},
        ranges=[(4, 90), (0, 1), (0.4, 75), (0.1, 19.7), (63, 2110),
                (10, 2000), (10, 4929), (2.7, 9.6), (0.9, 5.5), (0.3, 2.8)],
        classes=["Liver patient", "Non-liver patient"],
        class_counts=[416, 167],
        # (feature, class a, class b): the median is higher in a than in b
        class_checks=[(2, 0, 1), (3, 0, 1)],
    ),
    "thyroid-new": dict(
        openml_did=40682,
        features=["T3-resin uptake", "Total T4", "Total T3", "Basal TSH",
                  "ΔTSH after TRH"],
        types=["continuous"] * 5,
        levels={},
        level_counts={},
        ranges=[(65, 144), (0.5, 25.3), (0.2, 10.0), (0.1, 56.4),
                (-0.7, 56.3)],
        classes=["Normal", "Hyperthyroid", "Hypothyroid"],
        class_counts=[150, 35, 30],
        class_checks=[(1, 1, 0), (1, 0, 2), (3, 2, 0)],
    ),
}


# ------------------------------------------------------------------ helpers
def now_bj():
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    import scipy
    import sklearn
    import torch
    return dict(python=sys.version.split()[0], numpy=np.__version__,
                scipy=scipy.__version__, torch=torch.__version__,
                sklearn=sklearn.__version__, pandas=pd.__version__,
                platform=platform.platform(), machine=platform.machine())


def code_hashes():
    return {f"dasde_net/{f}": sha256_of(PKG / "dasde_net" / f) for f in CODE}


def check_spec(ds, X, y):
    """Feature names, types and class names of SPECS against the data."""
    import dasde_net_weights as W
    sp = SPECS[ds]
    F = len(sp["features"])
    if X.shape[1] != F or np.isnan(X).any():
        raise ValueError(f"{ds}: unexpected columns or missing values")
    if list(np.bincount(y)) != sp["class_counts"]:
        raise ValueError(f"{ds}: class counts {np.bincount(y).tolist()}")
    for f in range(F):
        lo, hi = sp["ranges"][f]
        name = sp["features"][f]
        if not (np.isclose(X[:, f].min(), lo)
                and np.isclose(X[:, f].max(), hi)):
            raise ValueError(f"{ds}: range of {name}")
        few = len(np.unique(X[:, f])) <= W.MAX_LEVELS
        if few != (sp["types"][f] != "continuous"):
            raise ValueError(f"{ds}: type of {name}")
    for f, cnt in sp["level_counts"].items():
        v, c = np.unique(X[:, f], return_counts=True)
        if dict(zip(v.tolist(), c.tolist())) != cnt:
            raise ValueError(f"{ds}: value counts of {sp['features'][f]}")
    for f, a, b in sp["class_checks"]:
        if not np.median(X[y == a, f]) > np.median(X[y == b, f]):
            raise ValueError(f"{ds}: class medians of {sp['features'][f]}")


def reference_row(Xtr, types, missing=None):
    """Presence absent, continuous training median, categorical training
    mode (ties: smallest value); missing-value markers are left out."""
    ref = np.empty(Xtr.shape[1])
    for f, t in enumerate(types):
        col = Xtr[:, f]
        if missing is not None:
            col = col[col != missing]
        if t == "presence":
            ref[f] = 0.0
        elif t == "categorical":
            v, c = np.unique(col, return_counts=True)
            ref[f] = v[np.argmax(c)]
        else:
            ref[f] = float(np.median(col))
    return ref


def check_replay(reader, f, cuts, xf):
    """The replayed cut points equal those stored in the model."""
    e = reader.enc.edges_[f]
    lo, hi = float(xf.min()), float(xf.max())
    replay = np.unique([t for t in cuts if lo < t < hi])
    stored = np.asarray([] if e is None else e[1:-1], dtype=np.float64)
    if len(replay) != len(stored) or (
            len(stored) and np.abs(replay - stored).max() > 1e-12):
        raise RuntimeError(f"replayed cuts of feature {f} differ")


def fit_and_read(X, y, tr, te, seed, release, ds):
    """Train on the split, compare with the release row, read the weights."""
    import dasde_net
    import dasde_net_weights as W
    from sklearn.metrics import f1_score
    t0 = time.perf_counter()
    model = dasde_net.fit_dasde_net(X, y, tr, seed)
    sec_fit = time.perf_counter() - t0
    cls = np.asarray(model.classes_)
    P = model.predict_proba(X)
    pred = cls[P[te].argmax(1)]
    f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
    acc = float((pred == y[te]).mean())
    rel = release[(release.ds == ds) & (release.k == FOLD_K)].iloc[0]
    t0 = time.perf_counter()
    table = W.matched_table(model, X[tr], seed)
    case = W.case_weights(model, X)
    sec_read = time.perf_counter() - t0
    if not np.array_equal(P, model.predict_proba(X)):
        raise RuntimeError("reading the weights changed the model")
    Q = table.proba(X)
    same = case["S"].argmax(1) == P.argmax(1)
    e_star = ";".join(str(e) for e in model.e_star_)
    info = dict(
        e_star=e_star, e_star_release=str(rel["E"]),
        test_fold=dict(n=len(te), macro_f1=f1, accuracy=acc,
                       macro_f1_diff=f1 - float(rel["f1_fin"]),
                       accuracy_diff=acc - float(rel["acc_fin"])),
        table=dict(agree_test=W.agreement(P[te], Q[te])["agree"],
                   agree_all=W.agreement(P, Q)["agree"],
                   tv_test=W.agreement(P[te], Q[te])["tv"],
                   tv_all=W.agreement(P, Q)["tv"],
                   macro_f1_test=float(f1_score(
                       y[te], cls[Q[te].argmax(1)], average="macro",
                       zero_division=0)),
                   n_coordinates=int(table.M.shape[0]),
                   intercept=[float(v) for v in table.b]),
        case_weights=dict(err_max=case["err_max"],
                          score_agree_all=float(same.mean()),
                          score_agree_test=float(same[te].mean())),
        runtime_seconds=dict(fit=round(sec_fit, 1), read=round(sec_read, 1)))
    return model, table, P, info


# ------------------------------------------------------------------ one case
def row_label(name, r):
    """English label of a table row, e.g. '1.2 < DB ≤ 3'."""
    if r["level"]:
        return f"{name} = {r['level']}" + (
            " (reference)" if r["is_reference"] else "")
    lo, hi = r["lower"], r["upper"]
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{lo:g} < {name} ≤ {hi:g}"
    if np.isfinite(hi):
        return f"{name} ≤ {hi:g}"
    return f"{name} > {lo:g}" if np.isfinite(lo) else f"{name} (all values)"


def run_case(ds, out, release):
    import dasde_net_weights as W
    sp = SPECS[ds]
    raw = np.load(DATA / ds / "raw.npz", allow_pickle=True)
    fz = np.load(DATA / ds / "folds.npz", allow_pickle=True)
    X = np.asarray(raw["X"], dtype=np.float64)
    y = np.asarray(raw["y"]).ravel()
    tr, te = fz[f"train_{FOLD_K}"], fz[f"test_{FOLD_K}"]
    seed = int(fz["meta"][FOLD_K][0])
    check_spec(ds, X, y)
    ref = reference_row(X[tr], sp["types"])
    model, table, P, info = fit_and_read(X, y, tr, te, seed, release, ds)
    cls = sp["classes"]
    assert list(model.classes_) == list(range(len(cls)))

    yi = np.unique(y[tr], return_inverse=True)[1]
    rows = []
    for f, name in enumerate(sp["features"]):
        cuts = None
        if sp["types"][f] == "continuous":
            cuts = W.cut_order(X[tr, f], yi)
            check_replay(table.reader, f, cuts, X[tr, f])
        for r in W.value_rows(X[:, f], ref[f], cuts=cuts,
                              level_names=sp["levels"].get(f)):
            r.update(feature=f, name=name, label=row_label(name, r),
                     contains_reference=bool(
                         r["is_reference"] or (not r["level"] and
                                               r["lower"] < ref[f]
                                               <= r["upper"])))
            rows.append(r)
    labels = [r["label"] for r in rows]
    assert len(set(labels)) == len(labels)
    value, n = W.value_table(table, X, [(r["feature"], r["mask"])
                                        for r in rows], ref)
    recs = []
    for i, r in enumerate(rows):
        recs.append(dict(dataset=ds, feature=r["name"], row=r["label"],
                         lower=r["lower"], upper=r["upper"],
                         level=r["level"], reference_value=ref[r["feature"]],
                         contains_reference=r["contains_reference"],
                         n=int(n[i]),
                         **{c: value[i, j] for j, c in enumerate(cls)}))
    save(pd.DataFrame(recs), out / f"{ds}_weight_table.csv")

    sw = table.segment_weights()
    recs = []
    for j in range(len(table.feature)):
        f = int(table.feature[j])
        lo, hi = float(table.lo[j]), float(table.hi[j])
        first = int(table.segment[j]) == 1
        x = X[:, f]
        inside = ((x >= lo) if first else (x > lo)) & (x <= hi)
        recs.append(dict(dataset=ds, feature=sp["features"][f],
                         segment=int(table.segment[j]), lower=lo, upper=hi,
                         reference_value=ref[f],
                         contains_reference=bool(lo <= ref[f] <= hi),
                         n=int(inside.sum()),
                         **{c: sw[j, i] for i, c in enumerate(cls)}))
    save(pd.DataFrame(recs), out / f"{ds}_segment_table.csv")

    top = W.top_weights(value, labels, cls, k=TOP_K)
    recs = []
    for j, c in enumerate(cls):
        for rank, (i, lab, v) in enumerate(top[c], start=1):
            r = rows[i]
            recs.append(dict(dataset=ds, class_name=c, rank=rank, row=lab,
                             feature=r["name"], lower=r["lower"],
                             upper=r["upper"], level=r["level"],
                             n=int(n[i]), weight=v))
    save(pd.DataFrame(recs), out / f"{ds}_top_weights.csv")
    info.update(openml_did=sp["openml_did"], n=int(len(X)),
                n_features=int(X.shape[1]), classes=cls, seed=seed,
                n_train=int(len(tr)), n_rows=len(rows),
                n_segments=int(len(table.feature)),
                reference={name: float(v) for name, v in
                           zip(sp["features"], ref)})
    tf, tb = info["test_fold"], info["table"]
    print(f"[{now_bj()}] {ds}: E* {info['e_star']}, test macro-F1 "
          f"{tf['macro_f1']:.6f} (difference to the release "
          f"{tf['macro_f1_diff']:+.1e}); table agreement test "
          f"{tb['agree_test']:.4f}, all {tb['agree_all']:.4f}; case weights "
          f"error {info['case_weights']['err_max']:.1e}", flush=True)
    for c in cls:
        print("   ", c, "; ".join(f"{lab} {v:+.2f}" for _, lab, v in top[c]),
              flush=True)
    return info


def save(df, path):
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col] + 0.0                  # no -0.0 in the files
    df.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


# ------------------------------------------------------------------ figure
FIG_SHORT = {"T3-resin uptake": "T3-resin", "ΔTSH after TRH": "ΔTSH"}


def plot_figure(out):
    """Top 5 weights per class. The two classes of ilpd have exactly
    opposite weights, so one panel is enough for ilpd."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    pos, neg = "#2a78d6", "#e34948"          # supports / against the class
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    # Drawn at its printed size (16 cm wide) and placed in the article
    # without scaling, so these font sizes are the printed sizes.
    rc = {"font.family": "serif",
          "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                         "Liberation Serif", "DejaVu Serif"],
          "mathtext.fontset": "stix",
          "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
          "xtick.labelsize": 8, "ytick.labelsize": 8,
          "axes.linewidth": 0.6, "axes.edgecolor": ink2,
          "xtick.color": ink2, "ytick.color": ink, "xtick.major.width": 0.6,
          "xtick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42}
    tabs = {ds: pd.read_csv(out / f"{ds}_top_weights.csv", encoding="utf-8")
            for ds in SPECS}
    panels = [("ilpd", "Liver patient")] + [
        ("thyroid-new", c) for c in SPECS["thyroid-new"]["classes"]]

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(16 / 2.54, 3.5),
                                 layout="constrained")
        for i, (ax, (ds, c)) in enumerate(zip(axes.ravel(), panels)):
            t = tabs[ds]
            d = t[t["class_name"] == c].sort_values("rank")
            w = d["weight"].to_numpy()
            v = t["weight"].to_numpy()
            lo, hi = min(0.0, v.min()), max(0.0, v.max())
            pad = 0.22 * (hi - lo)           # room for the value labels
            yv = np.arange(len(d))[::-1]
            ax.barh(yv, w, height=0.62, zorder=2, edgecolor="none",
                    color=np.where(w >= 0, pos, neg))
            for yy, ww in zip(yv, w):
                ax.annotate(f"{ww:+.2f}".replace("-", "−"), xy=(ww, yy),
                            xytext=(2.5 if ww >= 0 else -2.5, 0),
                            textcoords="offset points", va="center",
                            ha="left" if ww >= 0 else "right",
                            fontsize=7.5, color=ink2)
            names = list(d["row"])
            for a, b in FIG_SHORT.items():
                names = [s.replace(a, b) for s in names]
            ax.set_yticks(yv, names)
            ax.set_ylim(-0.6, len(d) - 0.4)
            ax.set_xlim(lo - pad, hi + pad)
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.axvline(0.0, color=ink2, lw=0.6, zorder=3)
            ax.grid(axis="x", color=grid, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=2)
            ax.set_title(f"({chr(97 + i)}) {ds}: {c}", color=ink, pad=3,
                         loc="left", fontweight="bold")
            if i >= 2:
                ax.set_xlabel("Weight (class-centered score)", color=ink)
        fig.savefig(out / "weights_case.pdf",
                    metadata={"CreationDate": None, "ModDate": None,
                              "Creator": None, "Producer": None})
        fig.savefig(out / "weights_case.png", dpi=600,
                    metadata={"Software": None})
        plt.close(fig)


def main(argv=None):
    """argv = None (e.g. when called from run_all.py) means the defaults."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args([] if argv is None else list(argv))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.plot_only:
        started = now_bj()
        release = pd.read_csv(RELEASE, float_precision="round_trip")
        data = {ds: run_case(ds, out, release) for ds in SPECS}
        summary = dict(
            task="weights of DASDE-Net on two public data sets (RQ6)",
            command="python analysis/weights_case.py",
            started_beijing=started, finished_beijing=now_bj(),
            settings=dict(outer_fold_k=FOLD_K, top_k=TOP_K,
                          weight_unit="class-centred score"),
            environment=versions(), code_sha256=code_hashes(), datasets=data)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
    plot_figure(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
