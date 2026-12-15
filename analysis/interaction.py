# -*- coding: utf-8 -*-
"""RQ3 component interactions: three 2 x 2 factorial contrasts on 690 splits.

Per split, with the third component kept in place,
    Int_AB = full - A_off - B_off + AB_off
    Int_AC = full - A_off - C_off + AC_off
    Int_BC = full - B_off - C_off + BC_off
where full is DASDE-Net. Each contrast is averaged over the splits and tested
against zero with a two-sided one-sample Wilcoxon signed-rank test, and once
more on its 23 per-dataset means (column ds_p); both tests are unadjusted.
ds_pos counts the data sets with a positive mean. A negative value means that
the score loss after removing both components exceeds the sum of the losses
after removing each alone; equivalently, each component adds less when the
other is present (partly overlapping effects), and a positive value means the
opposite.

Output: outputs/stats/interaction.csv
"""
from __future__ import annotations

import pandas as pd

from common import (COL2MET, STATS, conflict, ensure_dirs, load_ours_k,
                    load_variant, paired_wilcoxon)

MET = ["f1_fin", "gm_fin", "bac_fin", "wf1_fin", "acc_fin", "auc_fin",
       "ap_fin"]
PAIRS = [("AB", "A_off", "B_off", "AB_off"),
         ("AC", "A_off", "C_off", "AC_off"),
         ("BC", "B_off", "C_off", "BC_off")]


def main():
    ensure_dirs()
    ours = load_ours_k()
    rows = []
    for tag, *names in PAIRS:
        u, v, uv = (load_variant("ablation", a).loc[ours.index]
                    for a in names)
        for col in MET:
            i_ = (ours[col] - u[col] - v[col] + uv[col]).astype(float)
            m = i_.groupby(level=0).mean()
            rows.append(dict(pair=tag, metric=COL2MET[col],
                             value=float(i_.mean()), p=paired_wilcoxon(i_),
                             conflict=conflict(i_),
                             ds_p=paired_wilcoxon(m),
                             ds_pos=int((m > 0).sum())))
    res = pd.DataFrame(rows)
    res.to_csv(STATS / "interaction.csv", index=False, lineterminator="\n")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
