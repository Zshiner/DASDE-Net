# -*- coding: utf-8 -*-
"""RQ1 rank statistics for macro-F1: Friedman test, Nemenyi critical
difference, paired effect measures and the critical difference diagram.

1. Friedman test over 21 models x 23 data sets (per-dataset means over the 30
   splits, rank 1 = best, ties get the average rank; scipy applies the tie
   correction), with the Iman-Davenport F transformation.
2. Nemenyi CD = q_0.05(k) * sqrt(k (k + 1) / (6 N)), q from the studentized
   range distribution divided by sqrt(2) (Demsar, 2006).
3. Paired effect measures per split, d = DASDE-Net - baseline: win-loss
   difference (#d>0 - #d<0) / n, with ties contributing zero, and the
   matched-pairs rank-biserial correlation on the ranks of |d| after
   dropping zeros.
4. Critical difference diagram.

Outputs: outputs/stats/friedman.csv, avg_rank.csv, effect_size.csv,
outputs/figures/cd_macro_f1_en.pdf (+ .png).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from common import (BASELINES, DISPLAY, FIGS, OURS_COL, STATS, ensure_dirs,
                    load_baseline, load_ours)

MET = "macro_f1"


def cd_diagram(names, ranks, cd, path_pdf, path_png):
    """Demsar-style critical difference diagram, best (lowest rank) left."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "Nimbus Roman",
                                  "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["pdf.fonttype"] = 42
    order = np.argsort(ranks)
    names = [names[i] for i in order]
    ranks = [float(ranks[i]) for i in order]
    k = len(names)
    lo = math.floor(min(ranks))
    hi = math.ceil(max(ranks))
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] <= cd + 1e-12:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    n_half = (k + 1) // 2
    # The figure is drawn at its printed size (16 cm wide) and placed in the
    # article without scaling, so the font sizes below are the printed sizes.
    # Vertical positions are in inches; one rank spans `s` inches.
    W, mar = 16 / 2.54, 1.42          # width, margin for the model labels
    s = (W - 2 * mar) / (hi - lo)
    fs, lw_thin, ink = 8, 0.7, "#000000"
    y_ax = 0.0                         # rank axis
    y_cd = y_ax + 0.42                 # CD bar
    y_cl = [y_ax - 0.10 - li * 0.075 for li in range(len(cliques))]
    row_h = 0.17
    y0 = (y_cl[-1] if y_cl else y_ax) - 0.16
    y_lab = [y0 - i * row_h for i in range(n_half)]
    bottom, top = y_lab[-1] - 0.10, y_cd + 0.20
    H = top - bottom
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(lo - mar / s, hi + mar / s)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    ax.plot([lo, hi], [y_ax, y_ax], color=ink, lw=lw_thin)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y_ax, y_ax + 0.05], color=ink, lw=lw_thin)
        ax.text(t, y_ax + 0.08, str(t), ha="center", va="bottom",
                fontsize=fs, color=ink)
    ax.plot([lo, lo + cd], [y_cd, y_cd], color=ink, lw=1.6,
            solid_capstyle="butt")
    for x in (lo, lo + cd):
        ax.plot([x, x], [y_cd - 0.04, y_cd + 0.04], color=ink, lw=lw_thin)
    ax.text(lo + cd / 2, y_cd + 0.06, f"CD = {cd:.2f}", ha="center",
            va="bottom", fontsize=fs, color=ink)
    for (a, b), y in zip(cliques, y_cl):
        # the bar ends exactly at its two end models
        ax.plot([ranks[a], ranks[b]], [y, y], color=ink,
                lw=2.0, solid_capstyle="butt")
    for idx, (nm, rk) in enumerate(zip(names, ranks)):
        left = idx < n_half
        y = y_lab[idx if left else idx - n_half]
        x_lab = lo - 0.10 / s if left else hi + 0.10 / s
        ha = "right" if left else "left"
        bold = "bold" if nm == DISPLAY["OURS"] else "normal"
        ax.plot([rk, rk], [y_ax, y], color=ink, lw=0.5, zorder=1)
        ax.plot([rk, x_lab + (0.03 / s if left else -0.03 / s)],
                [y, y], color=ink, lw=0.5, zorder=1)
        ax.text(x_lab, y, f"{nm}  {rk:.2f}" if left
                else f"{rk:.2f}  {nm}", ha=ha, va="center", fontsize=fs,
                color=ink, fontweight=bold)
    # fixed metadata so that the files are reproducible byte for byte with
    # the same matplotlib version and fonts
    fig.savefig(path_pdf, metadata={"CreationDate": None, "ModDate": None,
                                    "Creator": None, "Producer": None})
    fig.savefig(path_png, dpi=600, metadata={"Software": None})
    plt.close(fig)


def main():
    ensure_dirs()
    ours = load_ours()
    arms = {g: load_baseline(g) for g in BASELINES}
    oc = OURS_COL[MET]
    per_ds = {g: arms[g][MET].astype(float).groupby(level=0).mean()
              for g in BASELINES}
    per_ds["OURS"] = ours[oc].astype(float).groupby(level=0).mean()
    tab = pd.DataFrame(per_ds).loc[sorted(per_ds["OURS"].index)]
    assert tab.notna().all().all(), "missing data set"
    k, N = tab.shape[1], tab.shape[0]
    chi2, p = friedmanchisquare(*[tab[c].to_numpy() for c in tab.columns])
    F = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p_id = float(f_dist.sf(F, k - 1, (k - 1) * (N - 1)))
    q05 = float(studentized_range.ppf(0.95, k, np.inf)) / math.sqrt(2)
    cd = q05 * math.sqrt(k * (k + 1) / (6.0 * N))
    avg_rank = tab.rank(axis=1, ascending=False).mean()
    fried = dict(metric=MET, k=k, N=N, friedman_chi2=float(chi2),
                 friedman_p=float(p), iman_davenport_F=float(F),
                 iman_davenport_p=p_id, q_005=q05, CD=cd)
    eff_rows = []
    for g in BASELINES:
        a = arms[g][MET].astype(float).dropna()
        common = a.index.intersection(ours.index)
        d = (ours.loc[common, oc].to_numpy(dtype=float)
             - a.loc[common].to_numpy())
        nz = d[d != 0.0]
        dom = (float((d > 0).sum()) - float((d < 0).sum())) / len(d)
        if len(nz):
            rk = rankdata(np.abs(nz))
            rp = float(rk[nz > 0].sum())
            rm = float(rk[nz < 0].sum())
            rrb = (rp - rm) / (rp + rm)
        else:
            rrb = 0.0
        eff_rows.append(dict(metric=MET, arm=g, n_pair=len(d),
                             n_nonzero=len(nz), win_loss=dom,
                             rank_biserial=rrb))
    pd.DataFrame([fried]).to_csv(STATS / "friedman.csv", index=False,
                                 lineterminator="\n")
    pd.DataFrame([dict(metric=MET, model=m_, avg_rank=float(r_))
                  for m_, r_ in avg_rank.items()]
                 ).to_csv(STATS / "avg_rank.csv", index=False,
                          lineterminator="\n")
    pd.DataFrame(eff_rows).to_csv(STATS / "effect_size.csv", index=False,
                                  lineterminator="\n")

    ar = avg_rank.sort_values()
    cd_diagram([DISPLAY[m_] for m_ in ar.index], list(ar.to_numpy()),
               cd, FIGS / "cd_macro_f1_en.pdf", FIGS / "cd_macro_f1_en.png")
    print(f"{MET}: chi2={chi2:.1f} p={p:.2e} F_ID={F:.2f} "
          f"p={p_id:.2e} CD={cd:.3f}")


if __name__ == "__main__":
    main()
