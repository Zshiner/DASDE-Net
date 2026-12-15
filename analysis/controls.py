# -*- coding: utf-8 -*-
"""RQ3 control for the distribution branch.

Each control is a model file in experiments/controls/ and is compared with
DASDE-Net on all 690 splits (delta = control - DASDE-Net; two-sided paired
Wilcoxon tests on the splits and on the 23 per-dataset means, unadjusted).

  la0625, la125, la25  the distribution branch is replaced by a class-prior
                       logit adjustment in the training loss of teachers and
                       student, with the strength 0.0625, 0.125 or 0.25; it
                       is not used for prediction

Output: outputs/stats/controls.csv
"""
from __future__ import annotations

import pandas as pd

from ablation import METS, compare
from common import COL2MET, STATS, ensure_dirs, load_ours_k, load_variant

CONTROL_ARMS = ["la0625", "la125", "la25"]


def main():
    ensure_dirs()
    ours = load_ours_k()
    rows = []
    for arm in CONTROL_ARMS:
        df = load_variant("controls", arm).loc[ours.index]
        for m in METS:
            rows.append(dict(arm=arm, metric=COL2MET[m],
                             **compare(df[m].astype(float),
                                       ours[m].astype(float))))
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "controls.csv", index=False, lineterminator="\n")
    print(res.pivot(index="arm", columns="metric", values="delta")
          .loc[CONTROL_ARMS].round(4).to_string())


if __name__ == "__main__":
    main()
