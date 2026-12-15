# -*- coding: utf-8 -*-
"""Re-run DASDE-Net on selected splits and compare with the released results.

Run from the package root, for example

    python experiments/reproduce_splits.py thyroid-new:0 hepatitis:0

Each argument is <dataset>:<k>, where k = 3 x seed + fold (0 to 29) is one of
the fixed splits in data/singlelabel/<dataset>/folds.npz. The script prints
the largest absolute difference over the seven metrics and the E* values of
the ten networks. Library versions or processors other than those of the
main experiment change floating-point rounding and can change a training
run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.chdir(ROOT)                  # the data paths are relative to the root

from run_splits import FIELDS, one_split  # noqa: E402

import pandas as pd  # noqa: E402

METRICS = [f for f in FIELDS if f.endswith("_fin")]


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    ref = pd.read_csv(ROOT / "results" / "main" / "dasde_net.csv",
                      float_precision="round_trip").set_index(["ds", "k"])
    worst = 0.0
    for item in argv:
        ds, k = item.split(":")
        r = one_split(("dasde_net/dasde_net.py", "data/singlelabel", ds,
                       int(k), ""))
        if "error" in r:
            print(r["error"])
            return 1
        old = ref.loc[(ds, int(k))]
        dmax = max(abs(float(r[m]) - float(old[m])) for m in METRICS)
        worst = max(worst, dmax)
        print(f"{ds} k{k}: E* {r['E']} (released {old['E']}), macro-F1 "
              f"{r['f1_fin']:.6f} (released {old['f1_fin']:.6f}), largest "
              f"difference over the seven metrics {dmax:.2e}", flush=True)
    print(f"largest difference overall {worst:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
