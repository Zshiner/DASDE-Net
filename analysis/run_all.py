# -*- coding: utf-8 -*-
"""Recompute every statistic, table and figure of the paper.

    python analysis/run_all.py            # statistics + tables (about 2 min)
    python analysis/run_all.py --weights  # also the weight case studies
                                          # (trains three models, about 2 min)

Everything is written to outputs/. The weight case studies retrain models, so
their outputs are only regenerated on request. --weights overwrites
outputs/weights and outputs/tcm_weights; the shipped files come from the
environment of the main experiment (see the docstring of weights_case.py),
and other library versions or processors can change a training run.
The paper numbers are then written by sync_paper.py (numbers_en.tex and the
ledger) and checked by check_paper.py.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

STEPS = ["main_table", "stats_pack", "strata", "perclass", "ablation",
         "interaction", "controls", "parameters", "class_weight",
         "prior_correction",
         "efficiency", "weight_tables", "tcm", "expert", "robustness",
         "operating_point",
         "make_tables"]


def main():
    steps = list(STEPS)
    if "--weights" in sys.argv:
        i = steps.index("expert")        # expert.py reads the TCM weights
        steps[i:i] = ["weights_case", "tcm_weights_case"]
    for name in steps:
        t0 = time.time()
        print(f"== {name}", flush=True)
        importlib.import_module(name).main()
        print(f"   done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
