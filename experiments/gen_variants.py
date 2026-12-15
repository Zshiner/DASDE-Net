# -*- coding: utf-8 -*-
"""Write the model files of the ablations, controls and parameter variants.

    python experiments/gen_variants.py

Every file is a standalone copy of dasde_net/dasde_net.py in which only the part
under study is changed. Each replacement must match the reference file exactly
once, otherwise the script stops. The change is stated in the first lines of
the docstring of each file. Unless stated otherwise, a variant trains N_NET
networks and averages them, as DASDE-Net does.

experiments/ablation/    components A (segment encoding), B (distribution
                         branch) and C (two-stage self-distillation), their
                         joint removals and targeted changes
experiments/controls/    class-prior logit adjustment instead of the branch
                         (la*)
experiments/parameters/  one constant changed at a time
"""
from __future__ import annotations

import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dasde_net" / "dasde_net.py"
HEAD = '"""DASDE-Net: distribution-aware self-distilled ensemble network.\n'


def const(old, new):
    """Replace the start of a constant line (anchored at the line start)."""
    return [("\n" + old, "\n" + new)]


def between(src, a, b):
    """Text of src from a (included) to b (excluded); both occur once."""
    assert src.count(a) == 1 and src.count(b) == 1, (a, b)
    return src[src.index(a):src.index(b)]


# ---------------------------------------------------------- component A
ENC = "        self._enc = SegEncoder().fit(X, yi)\n"
MARK_B = ("# ---------------- Network with the distribution branch "
          "(component B) ------\n")
RAW = [(ENC, "        self._enc = RawScaler().fit(X, yi)      # no segments\n"),
       (MARK_B, '''class RawScaler:
    """No segments: the raw values, min-max scaled to [0, 1]."""

    def fit(self, X, yi):
        self.min_ = X.min(0)
        r = X.max(0) - self.min_
        self.rng_ = np.where(r > 0, r, 1.0)
        return self

    def transform(self, X):
        return np.clip((X - self.min_) / self.rng_, 0.0, 1.0)


''' + MARK_B)]
UQ = [("            th = np.unique(greedy_edges(xf, yi, BINS,\n"
       "                                        max(2, n // 64)))\n",
       "            th = np.unique(np.quantile(              # equal frequency\n"
       "                xf, np.linspace(0.0, 1.0, BINS + 1)[1:-1]))\n")]
PLE = ("            v = (xf[:, None] - a[None, :]) / (b - a)[None, :]\n"
       "            cols.append(np.clip(v, 0.0, 1.0))\n")
STEP = [(PLE, "            v = (xf[:, None] - a[None, :]) / (b - a)[None, :]\n"
              "            cols.append(np.ceil(np.clip(v, 0.0, 1.0)))"
              "   # 0/1 steps\n")]
OH = [(PLE, "            v = np.zeros((len(xf), len(a)))          # one-hot\n"
            "            if len(b) > 1:   # one segment only: constant, "
            "column of 0\n"
            "                v[np.arange(len(xf)), np.searchsorted(\n"
            "                    edges[1:-1], xf, side=\"right\")] = 1.0\n"
            "            cols.append(v)\n")]


def gini(base):
    old = between(
        base, "    pr = np.maximum(np.asarray(prior, dtype=np.float64), "
        "EPS)\n", "    j = int(np.argmax(gain))\n")
    return [(old, "\n    def _imp(c):                    # size x Gini "
                  "impurity\n"
                  "        m = c.sum(1)\n"
                  "        return m - (c ** 2).sum(1) / np.maximum(m, EPS)\n\n"
                  "    gain = _imp(tot[None, :]) - (_imp(left) "
                  "+ _imp(right))\n")]


# ---------------------------------------------------------- component B
NOBRANCH = const("RATIO = 1.0 ", "RATIO = 0.0 ")
OLD_D = ("        self._D = torch.tensor(distribution_matrix(C, Y), "
         "dtype=torch.float)\n")
RAND = [(OLD_D,
         "        # the networks of an ensemble share one random matrix\n"
         "        D = np.random.default_rng(self.seed % SEED_STEP).normal("
         "size=(q, L))\n"
         "        D = D - D.mean(1, keepdims=True)   # random, centred like D\n"
         "        self._D = torch.tensor(D, dtype=torch.float)\n")]
OLD_P = "        params = list(self.net.parameters())\n"
TRAIN = [(OLD_D,
          "        self._D = nn.Parameter(torch.tensor("
          "distribution_matrix(C, Y),\n"
          "                                            "
          "dtype=torch.float))\n"),
         (OLD_P, "        params = list(self.net.parameters()) + [self._D]"
                 "   # trained\n")]

# ---------------------------------------------------------- component C
NOEMA = const("EMA_DECAY = 0.95 ", "EMA_DECAY = 0.0 ")
M1 = const("MULT = 1.5 ", "MULT = 1.0 ")
OLD_ST = ("    student = Network(seed, epochs=max(1, int(round(E * MULT))), "
          "soft=soft)\n")
NOSOFT = [(OLD_ST, "    student = Network(seed, epochs=max(1, int(round(E * "
                   "MULT))))   # hard labels\n")]
COFF = NOSOFT + NOEMA + M1


def branch_only(base):
    """The scores of the branch alone: nothing is trained, no teachers.
    All networks would be identical, so one is enough."""
    return [("        return self.net(z) / self._T1 + self.branch(z)\n",
             "        return self.branch(z)               # the branch "
             "alone\n"),
            (OLD_P, "        return self                         # nothing "
                    "is trained\n" + OLD_P),
            (between(base, "    cls = np.unique(y[tr])\n",
                     "    return student\n"),
             "    student = Network(seed).fit(X[tr], y[tr])\n"
             "    student.e_star_ = 0\n")] + const("N_NET, SEED_STEP = 10,",
                                                   "N_NET, SEED_STEP = 1,")


def logit_adjustment(tau):
    return NOBRANCH + [
        ("        zv = None\n        if self.early_va is not None:\n",
         "        cnt = Y.sum(0)      # class-prior offset, training loss "
         "only\n"
         "        pi = (cnt + 0.5) / (cnt + 0.5).sum()\n"
         f"        offset = torch.tensor({tau} * np.log(pi), "
         "dtype=torch.float)\n"
         "        zv = None\n        if self.early_va is not None:\n"),
        ("                lg = self.scores(z[idx])\n",
         "                lg = self.scores(z[idx]) + offset\n")]


H_, D_ = "HIDDEN, DEPTH = 256, 2 ", "DROPOUT, LR, WD = 0.10, 0.001,"
A_, N_ = "ALPHA, SHARP = 0.2, 2.0 ", "N_NET, SEED_STEP = 10,"
PARAMETERS = {
    "bin4": const("BINS = 16 ", "BINS = 4 "),
    "bin8": const("BINS = 16 ", "BINS = 8 "),
    "bin32": const("BINS = 16 ", "BINS = 32 "),
    "bin64": const("BINS = 16 ", "BINS = 64 "),
    "h128": const(H_, "HIDDEN, DEPTH = 128, 2 "),
    "h512": const(H_, "HIDDEN, DEPTH = 512, 2 "),
    "h768": const(H_, "HIDDEN, DEPTH = 768, 2 "),
    "d1": const(H_, "HIDDEN, DEPTH = 256, 1 "),
    "d3": const(H_, "HIDDEN, DEPTH = 256, 3 "),
    "dr0": const(D_, "DROPOUT, LR, WD = 0.0, 0.001,"),
    "dr20": const(D_, "DROPOUT, LR, WD = 0.20, 0.001,"),
    "lr05": const(D_, "DROPOUT, LR, WD = 0.10, 0.0005,"),
    "lr20": const(D_, "DROPOUT, LR, WD = 0.10, 0.002,"),
    "r05": const("RATIO = 1.0 ", "RATIO = 0.5 "),
    "r2": const("RATIO = 1.0 ", "RATIO = 2.0 "),
    "n1": const(N_, "N_NET, SEED_STEP = 1,"),
    "n3": const(N_, "N_NET, SEED_STEP = 3,"),
    "n5": const(N_, "N_NET, SEED_STEP = 5,"),
    "n20": const(N_, "N_NET, SEED_STEP = 20,"),
    "cv5": const("N_FOLD = 3 ", "N_FOLD = 5 "),
    "m100": M1,
    "m125": const("MULT = 1.5 ", "MULT = 1.25 "),
    "m175": const("MULT = 1.5 ", "MULT = 1.75 "),
    "m200": const("MULT = 1.5 ", "MULT = 2.0 "),
    "m250": const("MULT = 1.5 ", "MULT = 2.5 "),
    "a10": const(A_, "ALPHA, SHARP = 0.1, 2.0 "),
    "a40": const(A_, "ALPHA, SHARP = 0.4, 2.0 "),
    "s10": const(A_, "ALPHA, SHARP = 0.2, 1.0 "),
    "s30": const(A_, "ALPHA, SHARP = 0.2, 3.0 "),
    "ema90": const("EMA_DECAY = 0.95 ", "EMA_DECAY = 0.90 "),
    "ema99": const("EMA_DECAY = 0.95 ", "EMA_DECAY = 0.99 "),
}


def variants(b):
    """folder -> {arm: (what is changed, replacements)}"""
    G = gini(b)
    abl = {
        "A_off": ("no segment encoding: the raw values, min-max scaled to "
                  "[0, 1]", RAW),
        "B_off": ("no distribution branch", NOBRANCH),
        "C_off": ("simplified training: hard labels, no parameter averaging, "
                  "E* epochs (the inner folds still set E*)", COFF),
        "AB_off": ("A and B off", RAW + NOBRANCH),
        "AC_off": ("A and C off", RAW + COFF),
        "BC_off": ("B and C off", NOBRANCH + COFF),
        "ABC_off": ("A, B and C off", RAW + NOBRANCH + COFF),
        "A1_gini": ("cut points by the decrease of the Gini impurity", G),
        "A2_uq": ("equal-frequency cut points", UQ),
        "A3_step": ("0/1 steps instead of the relative position inside a "
                    "segment", STEP),
        "A4_oh": ("one-hot segments instead of cumulative coordinates", OH),
        "B1_rand": ("the branch uses random weights, centred over the "
                    "classes, instead of D", RAND),
        "B2_train": ("the branch starts at D and is trained", TRAIN),
        "B3_only": ("the branch alone, without a network or training",
                    branch_only(b)),
        "AB1_nodist": ("no distribution weights: Gini cut points and no "
                       "branch", G + NOBRANCH),
        "N1_linear": ("no hidden layers: a linear output layer on the "
                      "coordinates, plus the branch",
                      const(H_, "HIDDEN, DEPTH = 256, 0 ")),
        "C1_kd": ("no soft targets", NOSOFT),
        "C2_ema": ("no parameter averaging (decay 0 equals the current "
                   "parameters)", NOEMA),
    }
    ctl = {
        "la0625": ("class-prior logit adjustment of strength 0.0625 in the "
                   "training loss instead of the branch",
                   logit_adjustment(0.0625)),
        "la125": ("class-prior logit adjustment of strength 0.125 in the "
                  "training loss instead of the branch",
                  logit_adjustment(0.125)),
        "la25": ("class-prior logit adjustment of strength 0.25 in the "
                 "training loss instead of the branch",
                 logit_adjustment(0.25)),
    }
    par = {k: ("one constant changed", s) for k, s in PARAMETERS.items()}
    return {"ablation": abl, "controls": ctl, "parameters": par}


def main():
    b = BASE.read_text(encoding="utf-8")
    if b.count(HEAD) != 1:
        raise SystemExit("unexpected first docstring line of dasde_net.py")
    n_all = 0
    for folder, arms in variants(b).items():
        out = HERE / folder
        out.mkdir(exist_ok=True)
        for old in out.glob("*.py"):
            old.unlink()
        for arm, (what, subs) in arms.items():
            t = b
            for old, new in subs:
                if t.count(old) != 1:
                    raise SystemExit(f"{arm}: {t.count(old)} matches of "
                                     f"{old[:60]!r}, expected one")
                t = t.replace(old, new)
            if folder == "parameters":
                old_l = [x for x in b.splitlines() if x not in t.splitlines()]
                new_l = [x for x in t.splitlines() if x not in b.splitlines()]
                assert len(old_l) == len(new_l) == 1, arm
                what = (new_l[0].split("#")[0].strip() + " instead of "
                        + old_l[0].split("#")[0].strip())
            t = t.replace(HEAD, f'"""Variant {arm}: {what}.\n\n'
                          "Written by experiments/gen_variants.py from "
                          "dasde_net/dasde_net.py; only\nthe part named above "
                          "is changed. The docstring of dasde_net.py "
                          "follows.\n\n" + HEAD[3:], 1)
            ast.parse(t)
            (out / f"{arm}.py").write_text(t, encoding="utf-8", newline="\n")
            n_all += 1
        print(f"{folder}: {len(arms)} files ({' '.join(arms)})")
    print(f"wrote {n_all} variants")


if __name__ == "__main__":
    main()
