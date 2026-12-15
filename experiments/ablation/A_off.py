# -*- coding: utf-8 -*-
"""Variant A_off: no segment encoding: the raw values, min-max scaled to [0, 1].

Written by experiments/gen_variants.py from dasde_net/dasde_net.py; only
the part named above is changed. The docstring of dasde_net.py follows.

DASDE-Net: distribution-aware self-distilled ensemble network.

Reference implementation of the paper. One fixed configuration is used for
all data sets; nothing is searched per data set. Both places where the
training distribution enters the model use the same statistic, the
distribution weight of a non-negative column h for class l,

    w_l(h) = mean of h in class l / mean of h, minus its mean over the classes

(the class-wise weights of DANN; Zhao et al., Engineering Applications of
Artificial Intelligence 175, 114562, 2026). With the indicator of a segment S
as column, mean of h in class l / mean of h equals P(l | S) / P(l).

Component A, segment encoding
  Every feature is cut on its own into at most BINS segments with at least
  max(2, n // 64) fitting rows each. The gain of a cut is the size-weighted
  change of the distribution weights from the segment to its two parts; the
  cut with the largest gain is made first. A value becomes 1 for the segments
  below it, its relative position for the segment that holds it and 0 for the
  segments above it. All coordinates are divided by one number, the standard
  deviation of all entries of the fitting rows. The raw value is not kept.

Component B, distribution branch
  Every network adds a fixed linear term to its scores,

      scores(z) = net(z) / T1 + (z @ D) / T2,

  followed by a softmax. net has two hidden layers of HIDDEN units (ReLU,
  dropout) and a linear output layer without intercept. D holds the
  distribution weights of the segment coordinates of the fitting rows,
  rescaled by one number; it is never trained. T1 and T2 are the standard
  deviations of the two parts on the fitting rows before training (dropout
  on), so the two parts enter 1 : 1. The loss is the cross-entropy; there is
  no class weight, no resampling and no class bias.

Component C, two-stage self-distillation (every network)
  Stage 1: stratified N_FOLD-fold cross-validation inside the training fold.
  The teachers have the structure of the student and use the original labels;
  they stop early on the macro-F1 of their held-out part. E* is the epoch at
  which the mean of the validation curves is highest.
  Stage 2: the student is fitted on the whole training fold for
  round(MULT x E*) epochs. Its targets are (1 - ALPHA) x one-hot label +
  ALPHA x soft label; the soft label of a row is the sharpened probability
  vector of the teacher that has not seen the row.
  Validation, snapshots and the delivered parameters all use the moving
  average of the parameters (decay EMA_DECAY, bias-corrected).

Ensemble
  N_NET networks are trained independently, network j with the seed
  seed + SEED_STEP x j and its own run of component C. The segments, D and T2
  of the students are identical, because they are computed from the whole
  training fold without random numbers. The prediction is the mean of the
  probability vectors of the N_NET students.

Usage as a module
  model = fit_dasde_net(X, y, tr, seed)    # tr: indices of the training rows
  proba = model.predict_proba(X_new)      # columns follow model.classes_

Usage on one split, from the package root
  python dasde_net/dasde_net.py <dataset> <split>
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# ---------------- Constants (the same for all data sets) ----------------
BINS = 16                 # A: max segments per feature
HIDDEN, DEPTH = 256, 2    # width and number of the hidden layers
DROPOUT, LR, WD = 0.10, 0.001, 0.0002
RATIO = 1.0               # B: weight of the distribution branch (1 : 1)
N_NET, SEED_STEP = 10, 10007   # networks, distance of their seeds
EMA_DECAY = 0.95          # C: moving average of the parameters
N_FOLD = 3                # C: inner folds of stage 1
MULT = 1.5                # C: epoch multiplier of stage 2
ALPHA, SHARP = 0.2, 2.0   # C: weight of the soft label, sharpening exponent
ES_PATIENCE, ES_MAX_EP = 16, 1000   # C: early stopping of stage 1

EPS = 1e-12


def batch_size(n):
    """Batch size from the number of fitting rows (a fixed rule)."""
    b = 2 ** max(0, math.floor(math.log2(max(1, n) / 16)))
    return max(1, min(max(32, min(1024, b)), n))


# ---------------- Distribution weights ----------------

def distribution_matrix(X, Y):
    """Distribution weights of the columns of X, rescaled by one number.

    The steps follow the reference implementation of DANN: every column is
    min-max scaled to [0, 100]; D[f, l] = (mean of column f in class l
    - 0.5 x mean of column f) / mean of column f; each row is centred over
    the classes, which removes the constant 0.5; the matrix is centred by its
    global mean and divided by its global range; undefined entries (constant
    columns, empty classes) are set to 0.
    X: (n, q) inputs, Y: (n, L) one-hot labels; returns (q, L), float64.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y)
    mn, mx = X.min(0), X.max(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Xs = 100.0 * (X - mn) / (mx - mn)
        ave = Xs.mean(0)
        cols = []
        for l in range(Y.shape[1]):
            m = Y[:, l] == 1
            cols.append((Xs[m].mean(0) - 0.5 * ave) / ave if m.any()
                        else np.full(X.shape[1], np.nan))
        D = np.stack(cols, axis=1)
        D = D - D.mean(1, keepdims=True)
        tmp = np.where(np.isnan(D), 0.0, D)
        D = (D - tmp.mean()) / (tmp.max() - tmp.min())
    return np.where(np.isfinite(D), D, 0.0)


# ---------------- Component A: segment encoding ----------------

def _best_split(xs, ys, L, min_leaf, prior, N):
    """Best cut of a sorted 1-D subrange by the change of the distribution
    weights.

    The distribution weight of a segment S for class l is P(l | S) / P(l)
    minus its mean over the classes. gain = sum over the two parts of
    (n_part / N) x sum over l of |w_part,l - w_parent,l|, with N the number
    of fitting rows; it is 0 when both parts have the class make-up of the
    parent. Returns (gain, threshold, index of the last row of the left part).
    """
    n = len(xs)
    if n < 2 * min_leaf:
        return 0.0, None, None
    oh = np.zeros((n, L))
    oh[np.arange(n), ys] = 1.0
    cs = np.cumsum(oh, axis=0)
    tot = cs[-1]
    ok = np.flatnonzero(np.diff(xs) > EPS)
    ok = ok[(ok + 1 >= min_leaf) & (n - ok - 1 >= min_leaf)]
    if len(ok) == 0:
        return 0.0, None, None
    left = cs[ok]
    right = tot[None, :] - left
    nl = left.sum(1)
    nr = right.sum(1)
    pr = np.maximum(np.asarray(prior, dtype=np.float64), EPS)

    def _w(c, m):
        r = c / np.maximum(m, EPS)[:, None] / pr[None, :]
        return r - r.mean(1, keepdims=True)

    wp = _w(tot[None, :], np.array([tot.sum()]))
    gain = ((nl / N) * np.abs(_w(left, nl) - wp).sum(1)
            + (nr / N) * np.abs(_w(right, nr) - wp).sum(1))
    j = int(np.argmax(gain))
    if gain[j] <= EPS:
        return 0.0, None, None
    i = int(ok[j])
    return float(gain[j]), float((xs[i] + xs[i + 1]) / 2.0), i


def greedy_edges(xf, yi, bins=BINS, min_leaf=None):
    """Cut points of one feature: best-first splitting into at most ``bins``
    segments, largest gain first, only cuts with a strictly positive gain.
    """
    xf = np.asarray(xf, dtype=np.float64)
    yi = np.asarray(yi)
    n = len(xf)
    if min_leaf is None:
        min_leaf = max(2, n // 64)
    L = int(yi.max()) + 1
    o = np.argsort(xf, kind="mergesort")
    xs, ys = xf[o], yi[o]
    segs = []
    prior = np.bincount(ys, minlength=L) / float(n)
    g, thr, i = _best_split(xs, ys, L, min_leaf, prior, n)
    if thr is not None:
        segs.append((g, thr, 0, n, i))
    out = []
    while segs and len(out) < bins - 1:
        segs.sort(key=lambda t: -t[0])
        g, thr, a, b, i = segs.pop(0)
        out.append(thr)
        for a2, b2 in ((a, i + 1), (i + 1, b)):
            if b2 - a2 < 2 * min_leaf:
                continue
            g2, t2, i2 = _best_split(xs[a2:b2], ys[a2:b2], L, min_leaf,
                                     prior, n)
            if t2 is not None:
                segs.append((g2, t2, a2, b2, a2 + i2))
    return np.unique(np.asarray(out, dtype=np.float64))


class SegEncoder:
    """Cut points of every feature and the cumulative coordinates."""

    def fit(self, X, yi):
        n, F = X.shape
        self.edges_ = []
        for f in range(F):
            xf = X[:, f]
            lo, hi = float(xf.min()), float(xf.max())
            if hi - lo <= EPS:
                self.edges_.append(None)  # constant feature: one zero column
                continue
            th = np.unique(greedy_edges(xf, yi, BINS,
                                        max(2, n // 64)))
            th = th[(th > lo) & (th < hi)]
            edges = np.concatenate([[lo], th, [hi]])
            edges = edges[np.concatenate([[True], np.diff(edges) > EPS])]
            self.edges_.append(edges if len(edges) >= 2 else None)
        return self

    def transform(self, X):
        cols = []
        for f, edges in enumerate(self.edges_):
            xf = X[:, f]
            if edges is None:
                cols.append(np.zeros((len(xf), 1)))
                continue
            a, b = edges[:-1], edges[1:]
            v = (xf[:, None] - a[None, :]) / (b - a)[None, :]
            cols.append(np.clip(v, 0.0, 1.0))
        return np.concatenate(cols, axis=1)


class RawScaler:
    """No segments: the raw values, min-max scaled to [0, 1]."""

    def fit(self, X, yi):
        self.min_ = X.min(0)
        r = X.max(0) - self.min_
        self.rng_ = np.where(r > 0, r, 1.0)
        return self

    def transform(self, X):
        return np.clip((X - self.min_) / self.rng_, 0.0, 1.0)


# ---------------- Network with the distribution branch (component B) ------

class Network:
    """One network and its distribution branch.

    early_va = (X, y): stop early on the macro-F1 of these rows and restore
    the best epoch (stage 1). Otherwise train for ``epochs`` epochs (stage 2).
    soft: soft labels of the fitting rows (stage 2), None for hard labels.
    """

    def __init__(self, seed, epochs=ES_MAX_EP, early_va=None, soft=None):
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.early_va = early_va
        self.soft = soft

    def inputs(self, X):
        """Coordinates of X divided by the global scale (network input z)."""
        C = self._enc.transform(np.asarray(X, dtype=np.float64))
        return torch.tensor(C / self._s, dtype=torch.float)

    def branch(self, z):
        return RATIO * (z @ self._D) / self._T2

    def scores(self, z):
        """The scores that go into the softmax."""
        return self.net(z) / self._T1 + self.branch(z)

    def fit(self, X, y):
        torch.set_num_threads(1)
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, L = len(yi), len(self.classes_)
        Y = np.eye(L)[yi]
        # ---- A: coordinates (all in [0, 1]) and one global scale ----
        self._enc = RawScaler().fit(X, yi)      # no segments
        C = self._enc.transform(X)
        self._s = max(float(C.std()), EPS)
        z = self.inputs(X)
        q = z.shape[1]
        # ---- network (default initialisation) and B (fixed matrix D) ----
        torch.manual_seed(self.seed)
        layers, d = [], q
        for _ in range(DEPTH):
            layers += [nn.Linear(d, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT)]
            d = HIDDEN
        self.net = nn.Sequential(*layers, nn.Linear(d, L, bias=False))
        self._D = torch.tensor(distribution_matrix(C, Y), dtype=torch.float)
        with torch.no_grad():   # before training, dropout on
            self._T1 = max(float(self.net(z).std()), 1e-3)
            self._T2 = max(float((z @ self._D).std()), 1e-3)
        params = list(self.net.parameters())
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        # ---- C: targets, held-out rows, moving average ----
        target = torch.tensor(Y, dtype=torch.float)
        if self.soft is not None:
            target = ((1.0 - ALPHA) * target
                      + ALPHA * torch.tensor(self.soft, dtype=torch.float))
        zv = None
        if self.early_va is not None:
            from sklearn.metrics import f1_score
            zv, yv = self.inputs(self.early_va[0]), self.early_va[1]
            self.va_curve_ = []
            best, best_w, wait = -1.0, None, 0
        avg, n_avg = [torch.zeros_like(p) for p in params], 0

        def averaged():
            c = 1.0 - EMA_DECAY ** n_avg
            return [a / c for a in avg]

        def load(ws):
            with torch.no_grad():
                for p, w in zip(params, ws):
                    p.copy_(w)

        # ---- training ----
        gen = torch.Generator().manual_seed(self.seed)
        bs = batch_size(n)
        for _ in range(ES_MAX_EP if zv is not None else self.epochs):
            self.net.train()
            perm = (torch.randperm(n, generator=gen) if bs < n
                    else torch.arange(n))
            for i0 in range(0, n, bs):
                idx = perm[i0:i0 + bs]
                lg = self.scores(z[idx])
                loss = nn.functional.cross_entropy(lg, target[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            n_avg += 1
            with torch.no_grad():
                for a, p in zip(avg, params):
                    a.mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)
            if zv is None:
                continue
            now = [p.detach().clone() for p in params]
            load(averaged())
            self.net.eval()
            with torch.no_grad():
                pred = self.scores(zv).argmax(1).numpy()
            f1 = float(f1_score(yv, self.classes_[pred], average="macro",
                                zero_division=0))
            self.va_curve_.append(f1)
            if f1 > best:
                best, wait = f1, 0
                best_w = [p.detach().clone() for p in params]
            else:
                wait += 1
            load(now)
            if wait >= ES_PATIENCE:
                break
        load(best_w if zv is not None else averaged())
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.scores(self.inputs(X)), dim=1).numpy()


# ---------------- Component C: two-stage self-distillation ----------------

def fit_two_stage(X, y, tr, seed):
    """Run both stages on the training rows tr; return the student."""
    from sklearn.model_selection import StratifiedKFold
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    cls = np.unique(y[tr])
    Q = np.zeros((len(tr), len(cls)))
    curves = []
    cv = StratifiedKFold(N_FOLD, shuffle=True, random_state=seed)
    for itr, iva in cv.split(X[tr], y[tr]):
        m = Network(seed, early_va=(X[tr][iva], y[tr][iva]))
        m.fit(X[tr][itr], y[tr][itr])
        curves.append(m.va_curve_)
        P = m.predict_proba(X[tr][iva])
        for j, c in enumerate(m.classes_):
            Q[iva, int(np.where(cls == c)[0][0])] = P[:, j]
    lmin = min(len(c) for c in curves)
    E = int(np.argmax(np.mean([c[:lmin] for c in curves], axis=0))) + 1
    soft = np.power(np.maximum(Q, EPS), SHARP)
    soft = soft / soft.sum(1, keepdims=True)
    student = Network(seed, epochs=max(1, int(round(E * MULT))), soft=soft)
    student.fit(X[tr], y[tr])
    student.e_star_ = E
    return student


# ---------------- Ensemble ----------------

class DASDENet:
    """The students of the networks; their probabilities are averaged."""

    def __init__(self, members):
        self.members = members
        self.classes_ = members[0].classes_
        self.e_star_ = [m.e_star_ for m in members]

    def predict_proba(self, X):
        return np.mean([np.asarray(m.predict_proba(X), dtype=np.float64)
                        for m in self.members], axis=0)


def fit_dasde_net(X, y, tr, seed):
    """Train N_NET networks independently, each with both stages."""
    return DASDENet([fit_two_stage(X, y, tr, int(seed) + SEED_STEP * j)
                    for j in range(N_NET)])


fit_arm = fit_dasde_net    # entry point used by experiments/run_splits.py


def main():
    import sys
    from pathlib import Path
    if len(sys.argv) < 3:
        print(__doc__)
        return
    ds, k = sys.argv[1], int(sys.argv[2])
    root = Path("data/singlelabel") / ds
    raw = np.load(root / "raw.npz", allow_pickle=True)
    fz = np.load(root / "folds.npz", allow_pickle=True)
    X = np.asarray(raw["X"], dtype=np.float64)
    y = np.asarray(raw["y"]).ravel()
    tr, te = fz[f"train_{k}"], fz[f"test_{k}"]
    seed = int(fz["meta"][k][0])
    m = fit_arm(X, y, tr, seed)
    pred = np.asarray(m.classes_)[m.predict_proba(X[te]).argmax(1)]
    from sklearn.metrics import f1_score
    f1 = f1_score(y[te], pred, average="macro", zero_division=0)
    print(f"{ds} k{k} seed{seed}  E*={m.e_star_}  macro-F1={f1:.4f}  "
          f"accuracy={float((pred == y[te]).mean()):.4f}")


if __name__ == "__main__":
    main()
