"""Post-hoc class-prior correction of the tabular foundation models.

The class probabilities of each foundation model are divided by the class
frequencies of the training fold and renormalized, the post-hoc logit
adjustment of Menon et al. (2021) with strength 1:
    p'_c(x) = (p_c(x) / pi_c) / sum_c' (p_c'(x) / pi_c'),
and the predicted class is the argmax of p'. Nothing is tuned.

The probabilities come from a separate run of the foundation models that
stored them (baselines/new_baselines.py, results/preds/fm_rerun/<arm>.npz).
For TabPFN-3, TabICLv2 and TabDPT v1.2 this run is not the main run, so the
correction is compared with the uncorrected predictions of the same run
(results/prior_correction/<arm>_rerun.csv). The label metrics in
tabdpt_rerun.csv come from the eight-pass routine of the TabDPT package, so
for TabDPT v1.2 the script also scores the uncorrected single-pass
probabilities (tabdpt_single.csv), the reference of the correction.

Usage: python experiments/prior_correction/prior_correct.py
Output: results/prior_correction/<arm>.csv and tabdpt_single.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baselines"))
from foundation_models import ext_metrics  # noqa: E402

ARMS = ["tabpfn3", "tabicl", "tabdpt", "tabpfn35", "kumo"]
FIELDS = ["group", "dataset", "seed", "fold", "macro_f1", "accuracy",
          "bal_acc", "weighted_f1", "gmean", "auroc", "auprc", "pc_f1",
          "params", "sec"]


def main():
    from sklearn.metrics import f1_score
    data, res = ROOT / "data" / "singlelabel", ROOT / "results"
    out_dir = res / "prior_correction"
    out_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        z = np.load(res / "preds" / "fm_rerun" / f"{arm}.npz",
                    allow_pickle=True)
        keys = sorted({tuple(k.split("__")[:2]) for k in z.files})
        rows, single = [], []
        for ds, kk in keys:
            k = int(kk[1:])
            key = f"{ds}__{kk}"
            raw = np.load(data / ds / "raw.npz", allow_pickle=True)
            f = np.load(data / ds / "folds.npz", allow_pickle=True)
            y = raw["y"]
            tr, te = f[f"train_{k}"], f[f"test_{k}"]
            assert np.array_equal(te, z[f"{key}__te"]), key
            seed, fold = (int(v) for v in f["meta"][k])
            P = np.asarray(z[f"{key}__proba"], dtype=float)
            cls_ = np.asarray(z[f"{key}__classes"])
            prior = np.array([(y[tr] == c).mean() for c in cls_])
            Q = P / prior
            Q = Q / Q.sum(1, keepdims=True)
            pred = cls_[Q.argmax(1)]
            rows.append(dict(
                group=f"{arm}_pc", dataset=ds, seed=seed, fold=fold,
                macro_f1=float(f1_score(y[te], pred, average="macro",
                                        zero_division=0)),
                params="prior_corrected", sec="",
                **ext_metrics(y[te], pred, Q, cls_)))
            if arm == "tabdpt":
                pred = cls_[P.argmax(1)]
                single.append(dict(
                    group="tabdpt_single", dataset=ds, seed=seed, fold=fold,
                    macro_f1=float(f1_score(y[te], pred, average="macro",
                                            zero_division=0)),
                    params="single_pass", sec="",
                    **ext_metrics(y[te], pred, P, cls_)))
        for name, rr in ((arm, rows), ("tabdpt_single", single)):
            if not rr:
                continue
            rr.sort(key=lambda r: (r["dataset"], r["seed"], r["fold"]))
            with open(out_dir / f"{name}.csv", "w", newline="",
                      encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS,
                                   lineterminator="\n")
                w.writeheader()
                w.writerows(rr)
            print(name, len(rr), "splits")


if __name__ == "__main__":
    main()
