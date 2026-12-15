"""RealMLP tuned under the protocol of the other baselines.

RealMLP_TD_Classifier of pytabkit, searched over the HPO space of
Holzmueller et al. (2024, arXiv:2407.04491) with the protocol of
``baselines/classical_tpe.py``: TPE with 200 trials (Optuna, sampler seed
``seed*1000+k`` for split ``k`` of repeat ``seed``), inner
``StratifiedKFold(3, shuffle=True, random_state=seed)`` on the training fold,
the mean inner macro-F1 as the objective (a trial that raises is recorded as
failed, as with ``catch=``), and a refit of the best parameters on the whole
training fold. The categorical options of the original space get uniform
prior weights. pytabkit options fixed by the protocol: ``n_cv=1`` and
``n_refit=0`` (no internal cross-fitting, which would nest inside the inner
folds), ``random_state`` = split seed, CPU with one thread. RealMLP keeps its
own preprocessing (robust scaling and smooth clipping) and the internal
validation split it uses to pick the best epoch.

Every finished trial is appended to a journal, so an interrupted split resumes
where it stopped: the journal is replayed through the same sampler and each
replayed trial must draw the logged parameters. Several copies of the script
(for example one per cluster node) can share one output directory: a split is
claimed through an exclusive claim file before it starts.

Usage (from the package root)::

    python baselines/realmlp_tpe.py --data-root data/singlelabel \
        --outdir realmlp_runs [--workers N] [--datasets a,b]
    python baselines/realmlp_tpe.py --outdir realmlp_runs --collect realmlp.csv

``sec`` is the elapsed time of the split on one core (search and refit). With
``WB_PRED_DIR`` set, the test predictions of every split are saved there.
After an interrupted run, ``--release-claims`` (with no copy running) frees
the claims of the unfinished splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import classical_tpe  # noqa: E402

HIDDEN = {"256x3": [256, 256, 256], "64x5": [64, 64, 64, 64, 64],
          "512x1": [512]}
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "accuracy",
          "bal_acc", "weighted_f1", "gmean", "auroc", "auprc", "pc_f1",
          "params", "sec"]


def sample_params(trial):
    """HPO space of Holzmueller et al. (2024), in a fixed order."""
    t = trial
    return dict(
        num_emb_type=t.suggest_categorical(
            "num_emb_type", ["none", "pbld", "pl", "plr"]),
        add_front_scale=t.suggest_categorical("add_front_scale",
                                              [True, False]),
        lr=t.suggest_float("lr", 0.02, 0.3, log=True),
        p_drop=t.suggest_categorical("p_drop", [0.0, 0.15, 0.3]),
        wd=t.suggest_categorical("wd", [0.0, 0.02]),
        plr_sigma=t.suggest_float("plr_sigma", 0.05, 0.5, log=True),
        act=t.suggest_categorical("act", ["relu", "selu", "mish"]),
        ls_eps=t.suggest_categorical("ls_eps", [0.0, 0.1]),
        hidden_sizes=t.suggest_categorical("hidden_sizes", list(HIDDEN)))


def make_model(params, seed):
    from pytabkit import RealMLP_TD_Classifier
    p = dict(params)
    p["hidden_sizes"] = HIDDEN[p["hidden_sizes"]]
    return RealMLP_TD_Classifier(random_state=seed, n_cv=1, n_refit=0,
                                 device="cpu", n_threads=1, verbosity=0, **p)


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    # pytabkit trains through PyTorch Lightning, which treats a process that
    # sees SLURM variables as a SLURM-managed task (and installs requeue
    # signal handlers). The workers are plain local processes.
    for v in [v for v in os.environ if v.startswith("SLURM_")]:
        del os.environ[v]
    warnings.filterwarnings("ignore")
    import pytorch_lightning  # noqa: F401  (sets its logger levels on import)
    import torch
    for name in ("lightning", "lightning.pytorch", "lightning.fabric",
                 "pytorch_lightning", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)
    torch.set_num_threads(1)


def _read_journal(path):
    """Finished trials of an earlier run; a partly written last line (the
    run was killed while writing it) is dropped."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    recs = []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            path.write_text("".join(ln + "\n" for ln in lines[:-1]),
                            encoding="utf-8")
    return recs


def run_split(root, ds, k, n_trials, journal, pred_dir):
    import optuna
    from optuna.trial import TrialState
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    w_load = time.perf_counter()
    X, y, tr, te, seed, fold = classical_tpe.load(root, ds, k)
    Xt, yt = X[tr], y[tr]
    splits = list(StratifiedKFold(3, shuffle=True,
                                  random_state=seed).split(Xt, yt))
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed * 1000 + k))
    spent = time.perf_counter() - w_load
    for rec in _read_journal(journal):       # replay the finished trials
        trial = study.ask()
        params = sample_params(trial)
        if params != rec["params"] or trial.number != rec["n"]:
            raise SystemExit(f"{ds} k={k}: journal replay mismatch at "
                             f"trial {trial.number}")
        if rec["state"] == "COMPLETE":
            study.tell(trial, rec["value"])
        else:
            study.tell(trial, state=TrialState.FAIL)
        spent += rec["sec"]
    while len(study.trials) < n_trials:
        w0 = time.perf_counter()
        trial = study.ask()
        params = sample_params(trial)
        try:
            sc = []
            for itr, iva in splits:
                m = make_model(params, seed)
                m.fit(Xt[itr], yt[itr])
                sc.append(f1_score(yt[iva], m.predict(Xt[iva]),
                                   average="macro", zero_division=0))
            value = float(np.mean(sc))
        except Exception:  # noqa: BLE001  (a failed trial, as catch=)
            study.tell(trial, state=TrialState.FAIL)
            rec = dict(n=trial.number, params=params, state="FAIL",
                       value=None)
        else:
            study.tell(trial, value)
            rec = dict(n=trial.number, params=params, state="COMPLETE",
                       value=value)
        rec["sec"] = time.perf_counter() - w0
        with open(journal, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        spent += rec["sec"]
    w0 = time.perf_counter()
    best = dict(study.best_params)
    m = make_model(best, seed)
    m.fit(Xt, yt)
    pred = m.predict(X[te])
    P = m.predict_proba(X[te])
    cls = m.classes_
    mf1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
    spent += time.perf_counter() - w0
    if pred_dir:
        d = os.path.join(pred_dir, "realmlp")
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f"{ds}_k{k}.npz"),
                            pred=np.asarray(pred), te=np.asarray(te),
                            classes=np.asarray(cls), proba=np.asarray(P))
    row = dict(group="realmlp", dataset=ds, seed=seed, fold=fold,
               macro_f1=mf1, params=str(best)[:400], sec=round(spent, 1),
               **classical_tpe.ext_metrics(y[te], pred, P, cls))
    return row, [t.value for t in study.trials]


def run_task(task):
    """One split; returns a status line. Skips a split that is finished or
    claimed by another copy."""
    root, outdir, ds, k, n_trials = task
    out = Path(outdir)
    res = out / "res" / f"{ds}_k{k}.json"
    if res.exists():
        return None
    claim = out / "claim" / f"{ds}_k{k}"
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, f"{os.uname().nodename if hasattr(os, 'uname') else ''} "
                 f"{os.getpid()} {time.time():.0f}\n".encode())
    os.close(fd)
    try:
        row, values = run_split(root, ds, k, n_trials,
                                out / "journal" / f"{ds}_k{k}.jsonl",
                                os.environ.get("WB_PRED_DIR"))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  (as classical_tpe: the split fails)
        X, y, tr, te, seed, fold = classical_tpe.load(root, ds, k)
        row, values = dict(group="realmlp", dataset=ds, seed=seed, fold=fold,
                           macro_f1=float("nan"), params="",
                           sec=f"FAILED:{type(e).__name__}:{e}"[:150]), []
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(row=row, trial_values=values)),
                   encoding="utf-8")
    os.replace(tmp, res)
    return (f"{ds} seed {row['seed']} fold {row['fold']} "
            f"macro_f1 {row['macro_f1']:.4f} {row['sec']} s")


def task_list(root, datasets=None):
    """All splits, the most expensive first (rows x columns as the cost)."""
    sets = sorted(p.name for p in root.iterdir()
                  if (p / "folds.npz").exists())
    if datasets:
        sets = [s for s in sets if s in set(datasets)]
    tasks = []
    for ds in sets:
        n, d = np.load(root / ds / "raw.npz", allow_pickle=True)["X"].shape
        nk = len(np.load(root / ds / "folds.npz", allow_pickle=True)["meta"])
        tasks += [(n * (d + 10), ds, k) for k in range(nk)]
    tasks.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(ds, k) for _, ds, k in tasks]


def collect(outdir, dst):
    rows = [json.loads(p.read_text(encoding="utf-8"))["row"]
            for p in sorted((Path(outdir) / "res").glob("*.json"))]
    rows.sort(key=lambda r: (r["dataset"], int(r["seed"]), int(r["fold"])))
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} splits -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/singlelabel")
    ap.add_argument("--outdir", default="realmlp_runs")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--datasets", default=None,
                    help="comma-separated subset of the data sets")
    ap.add_argument("--n-trials", type=int, default=200)
    ap.add_argument("--collect", default=None, metavar="CSV",
                    help="merge the finished splits into one CSV and exit")
    ap.add_argument("--release-claims", action="store_true",
                    help="free the claims of unfinished splits and exit")
    a = ap.parse_args()
    out = Path(a.outdir)
    if a.collect:
        collect(out, a.collect)
        return
    for sub in ("res", "claim", "journal"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if a.release_claims:
        freed = [c for c in (out / "claim").iterdir()
                 if not (out / "res" / f"{c.name}.json").exists()]
        for c in freed:
            c.unlink()
        print(f"released {len(freed)} claims")
        return
    root = Path(a.data_root)
    tasks = [(str(root), str(out), ds, k, a.n_trials)
             for ds, k in task_list(root, a.datasets and a.datasets.split(","))
             if not (out / "res" / f"{ds}_k{k}.json").exists()]
    print(f"{len(tasks)} splits not finished", flush=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(a.workers, max(len(tasks), 1)),
                             mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as ex:
        for msg in ex.map(run_task, tasks):
            if msg:
                print(msg, flush=True)


if __name__ == "__main__":
    main()
