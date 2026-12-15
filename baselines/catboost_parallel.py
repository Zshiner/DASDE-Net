"""CatBoost runner of the 24 soybean splits in catboost_parallel_splits.csv:
classical_tpe.shard_task with parallel inner folds.

Identical to ``classical_tpe.shard_task`` for the catboost arm (same sample_params,
same estimator settings, TPE sampler seed ``seed*1000+k``, inner
``StratifiedKFold(3, shuffle=True, random_state=seed)``, fold scores averaged
in fold order, refit on the whole training fold), except that

* the three inner folds of every trial are fitted in separate processes,
* each CatBoost fit may use several threads (``--threads``);
* every finished trial is appended to a journal, so an interrupted split
  resumes where it stopped: the journal is replayed through the same TPE
  sampler, each replayed trial must draw exactly the logged parameters, and
  only the missing trials are fitted.

The TPE trajectory, the chosen parameters and the test metrics are therefore
the same as with the sequential runner. ``sec`` is the CPU time of all fits
in core-seconds (the inner fits plus the final refit): with one thread per
fit it equals the sequential time of the other splits, with several threads
it also contains their overhead. ``wall_sec`` is the elapsed time, summed
over the trials and the refit.

The data are read from ``DATA_ROOT``, by default ``data/singlelabel`` of this
package.

Usage: python catboost_parallel.py --manifest catboost_parallel_splits.csv --idx 3 --outdir out
           [--threads 8] [--journal-dir journal] [--n-trials 200]
           [--dataset ds --k k] [--stop-after N]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import classical_tpe  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "singlelabel")
_G = {}


class WorkerDied(BaseException):
    """A fold process died (for example out of memory). Abort the split
    instead of recording a failed trial, which would change the search
    relative to the sequential runner."""


class CatThreads(classical_tpe._CAT):
    """``classical_tpe._CAT`` with a configurable thread count; every other setting
    is the one of ``classical_tpe._CAT.fit``."""

    def __init__(self, seed, params, threads=1):
        super().__init__(seed, params)
        self.threads = int(threads)

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self._m = CatBoostClassifier(
            random_seed=self.seed, verbose=0, thread_count=self.threads,
            allow_writing_files=False, **self.params)
        self._m.fit(X, y)
        self.classes_ = self._m.classes_
        return self


def _init(Xt, yt, splits, seed, threads):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    _G.update(Xt=Xt, yt=yt, splits=splits, seed=seed, threads=threads)


def _fold(args):
    from sklearn.metrics import f1_score
    i, params = args
    itr, iva = _G["splits"][i]
    c0, w0 = time.process_time(), time.perf_counter()
    m = CatThreads(_G["seed"], params, _G["threads"])
    m.fit(_G["Xt"][itr], _G["yt"][itr])
    s = f1_score(_G["yt"][iva], m.predict(_G["Xt"][iva]),
                 average="macro", zero_division=0)
    return s, time.process_time() - c0, time.perf_counter() - w0


def _read_journal(path):
    """Finished trials of an earlier run; a partly written last line (the
    run was killed while writing it) is dropped."""
    if path is None or not path.exists():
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


def run_split(ds, k, n_trials=200, procs=3, threads=1, journal=None,
              stop_after=None, pred_dir=None):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    import optuna
    from optuna.trial import TrialState
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    X, y, tr, te, seed, fold = classical_tpe.load(DATA_ROOT, ds, k)
    Xt, yt = X[tr], y[tr]
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    splits = list(cv.split(Xt, yt))
    sampler = optuna.samplers.TPESampler(seed=seed * 1000 + k)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    cpu = wall = 0.0
    for rec in _read_journal(journal):       # replay the finished trials
        trial = study.ask()
        params = classical_tpe.sample_params("catboost", trial, len(Xt))
        if params != rec["params"] or trial.number != rec["n"]:
            raise SystemExit(f"journal replay mismatch at trial {trial.number}")
        if rec["state"] == "COMPLETE":
            study.tell(trial, rec["value"])
        else:
            study.tell(trial, state=TrialState.FAIL)
        cpu += rec["cpu"]
        wall += rec["wall"]
    if len(study.trials):
        print(f"resumed after {len(study.trials)} trials", flush=True)
    new = 0
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn"),
                             initializer=_init,
                             initargs=(Xt, yt, splits, seed, threads),
                             max_tasks_per_child=30) as pool:
        while len(study.trials) < n_trials:
            if stop_after is not None and new >= stop_after:
                return None
            w0 = time.perf_counter()
            trial = study.ask()
            params = classical_tpe.sample_params("catboost", trial, len(Xt))
            try:
                res = list(pool.map(
                    _fold, [(i, params) for i in range(len(splits))]))
            except BrokenProcessPool as e:
                raise WorkerDied(str(e)) from e
            except Exception:  # noqa: BLE001  (a failed trial, as catch=)
                study.tell(trial, state=TrialState.FAIL)
                rec = dict(n=trial.number, params=params, state="FAIL",
                           value=None, cpu=0.0)
            else:
                value = float(np.mean([r[0] for r in res]))
                study.tell(trial, value)
                rec = dict(n=trial.number, params=params, state="COMPLETE",
                           value=value, cpu=sum(r[1] for r in res))
            rec["wall"] = time.perf_counter() - w0
            if journal is not None:
                with open(journal, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            cpu += rec["cpu"]
            wall += rec["wall"]
            new += 1
    best_params = dict(study.best_params)
    c0, w0 = time.process_time(), time.perf_counter()
    m = CatThreads(seed, best_params, threads)
    m.fit(Xt, yt)
    pred = m.predict(X[te])
    mf1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
    P_, cls_ = m.predict_proba(X[te]), m.classes_
    if pred_dir:
        d = os.path.join(pred_dir, "catboost")
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f"{ds}_k{k}.npz"),
                            pred=np.asarray(pred), te=np.asarray(te),
                            classes=np.asarray(cls_), proba=np.asarray(P_))
    cpu += time.process_time() - c0
    wall += time.perf_counter() - w0
    return dict(group="catboost", dataset=ds, seed=seed, fold=fold,
                macro_f1=mf1, params=str(best_params)[:400],
                sec=round(cpu, 1), wall_sec=round(wall, 1),
                trial_values=";".join(repr(t.value) for t in study.trials),
                **classical_tpe.ext_metrics(y[te], pred, P_, cls_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="catboost_parallel_splits.csv")
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--n-trials", type=int, default=200)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--outdir", default="out_par")
    ap.add_argument("--journal-dir", default=None)
    ap.add_argument("--stop-after", type=int, default=None,
                    help="stop after this many new trials (tests the resume)")
    a = ap.parse_args()
    if a.idx is not None:
        with open(HERE / a.manifest, encoding="utf-8") as f:
            r = list(csv.DictReader(f))[a.idx]
        arm, ds, k = r["arm"], r["dataset"], int(r["k"])
    else:
        arm, ds, k = "catboost", a.dataset, a.k
    if arm != "catboost":
        raise SystemExit(f"this runner handles catboost only, got {arm}")
    out = HERE / a.outdir
    out.mkdir(exist_ok=True)
    dst = out / f"cb_{ds}_k{k}_t{a.n_trials}_p{a.procs}.csv"
    if dst.exists():
        print(f"exists {dst.name}", flush=True)
        return
    journal = None
    if a.journal_dir:
        (HERE / a.journal_dir).mkdir(exist_ok=True)
        journal = HERE / a.journal_dir / f"cb_{ds}_k{k}_t{a.n_trials}.jsonl"
    print(f"start catboost {ds} k={k} trials={a.n_trials} procs={a.procs} "
          f"threads={a.threads}", flush=True)
    row = run_split(ds, k, a.n_trials, a.procs, a.threads, journal,
                    a.stop_after, os.environ.get("WB_PRED_DIR"))
    if row is None:
        print(f"stopped after {a.stop_after} new trials", flush=True)
        sys.exit(3)
    fields = (["group", "dataset", "seed", "fold", "macro_f1", "params",
               "sec", "wall_sec"] + list(classical_tpe.EXT_FIELDS)
              + ["trial_values"])
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    os.replace(tmp, dst)
    print(f"done {ds} k={k} macro_f1={row['macro_f1']:.6f} "
          f"sec={row['sec']} wall={row['wall_sec']}", flush=True)


if __name__ == "__main__":
    main()
