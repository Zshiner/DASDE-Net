# -*- coding: utf-8 -*-
"""Weights of a fitted DASDE-Net model.

The functions read a trained model (fit_dasde_net). They take no part in
training and do not change predict_proba. Labels are not used.

Units. z(x) are the segment coordinates of x divided by the global scale, the
input of the networks. S_c(x) is the mean over the networks of the score of
class c (the numbers that enter the softmax, distribution branch included).
A score has a meaning only relative to the other classes, so all weights are
centred: for every coordinate they sum to 0 over the classes. Positive
weights support the class.

1. Weights of a single case, case_weights
  For one case the on/off pattern of the hidden units is fixed, so every
  network is a linear function of z there. Averaging these functions over the
  networks and adding the distribution branch gives weights W and an
  intercept b for this case with

      S_c(x) = b_c(x) + sum_a z_a(x) W_a,c(x).

  This holds exactly (up to rounding) for the mean score S, which is not the
  same as the logarithm of the mean probability; the class with the highest S
  is almost always the predicted class, and analysis/ reports how often.

2. One table for the whole model, matched_table
  A table gives one weight to every coordinate (one segment of one feature)
  and class, plus one intercept per class:

      score_c(x) = b_c + sum_a z_a(x) M_a,c,   probabilities = softmax(score).

  The table is the one whose probabilities are closest to those of the model:
  it minimises

      mean over synthetic rows of KL(model || table) + LAM / 2 x ||M - A||^2,

  where the anchor A is the mean of the case weights over the training rows.
  The synthetic rows are mixtures of two training rows: each feature is taken
  from the second row with a probability drawn between 0 and MIX. The problem
  is convex. Cells with little support stay near the anchor, so no cell is
  empty. The table is matched to the predictions of the model; it is an
  approximation and not a set of model parameters, so it should always be
  reported together with its agreement with the model (agreement).

3. Reading the table
  segment_weights   M / scale: the change of the class scores when a value
                    moves through the whole segment upwards (the coordinate
                    goes from 0 to 1).
  feature_scores    contribution of each feature to the scores of a case,
                    relative to a reference case.
  value_table       mean of feature_scores over the cases of a table row (one
                    value of one feature). For a presence feature this is
                    exactly the score of "present" minus that of "absent".
  cut_order, value_rows   define the rows: features with at most MAX_LEVELS
                    distinct values are listed value by value, the others are
                    cut at the first N_CUTS cut points accepted by component
                    A; a missing-value marker gets its own row.
  top_weights       the largest rows per class by absolute value.

Unit tests: test_dasde_net_weights.py.
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn
from scipy.optimize import minimize

import dasde_net

# ---------------- Constants ----------------
MIX = 0.25                   # highest probability of taking the second row
SYN_PER_ROW, SYN_MAX = 20, 6000   # synthetic rows: min(20 n, 6000)
LAM = 0.01                   # penalty on the distance from the anchor
N_CUTS = 3                   # rows of continuous features: first accepted cuts
MAX_LEVELS = 4               # features with at most four values: by value
MAX_ITER = 400               # iterations of the optimiser (L-BFGS-B)


def centred(a):
    """Subtract the mean over the last axis (the classes)."""
    return a - a.mean(-1, keepdims=True)


def softmax(S):
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def _num(t):
    return t.detach().double().numpy()


class Reader:
    """A fitted model as double-precision arrays (read-only copy)."""

    def __init__(self, model):
        m0 = model.members[0]
        self.enc, self.scale = m0._enc, m0._s
        # the fixed branch; D and T2 are the same in all networks
        self.branch = dasde_net.RATIO * _num(m0._D) / float(m0._T2)
        self.nets = []
        for m in model.members:
            m.net.eval()
            layers = [v for v in m.net if isinstance(v, nn.Linear)]
            if len(layers) != 3:
                raise ValueError("the networks must have two hidden layers")
            a, b, c = layers
            self.nets.append((_num(a.weight), _num(a.bias), _num(b.weight),
                              _num(b.bias), _num(c.weight), float(m._T1)))
        feature, segment, lo, hi = [], [], [], []
        for f, e in enumerate(self.enc.edges_):
            for s in range(1 if e is None else len(e) - 1):
                feature.append(f)
                segment.append(s + 1)
                lo.append(-np.inf if e is None else float(e[s]))
                hi.append(np.inf if e is None else float(e[s + 1]))
        # feature, number within the feature and bounds of every coordinate
        # (infinite bounds: the feature was constant in training)
        self.feature = np.asarray(feature)
        self.segment = np.asarray(segment)
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)

    def z(self, X):
        """Network input of raw rows."""
        return (self.enc.transform(np.asarray(X, dtype=np.float64))
                / self.scale)

    def mean_score(self, z):
        """S: mean over the networks of the class scores, branch included."""
        out = z @ self.branch
        for W1, b1, W2, b2, Wo, T1 in self.nets:
            h = np.maximum(np.maximum(z @ W1.T + b1, 0.0) @ W2.T + b2, 0.0)
            out = out + h @ Wo.T / T1 / len(self.nets)
        return out


def case_weights(model, X, batch=64):
    """Exact weights of single cases (see the module docstring).

    X holds raw rows. Returns a dict: W (N, q, L) weights of the coordinates
    and b (N, L) intercepts, both centred over the classes, z (N, q) the
    coordinates, S (N, L) the centred mean scores and err_max, the largest
    |b + sum_a z_a W_a - S|.
    """
    R = Reader(model)
    z = R.z(X)
    N, L = len(z), R.branch.shape[1]
    W = np.tile(R.branch[None], (N, 1, 1))
    b = np.zeros((N, L))
    for W1, b1, W2, b2, Wo, T1 in R.nets:
        for i in range(0, N, batch):
            zi = z[i:i + batch]
            h1 = zi @ W1.T + b1
            o1 = (h1 > 0).astype(float)
            h2 = np.maximum(h1, 0.0) @ W2.T + b2
            o2 = (h2 > 0).astype(float)
            A = (Wo[None] * o2[:, None, :]) @ W2 * o1[:, None, :]  # (B, L, H)
            W[i:i + batch] += (A @ W1).transpose(0, 2, 1) / T1 / len(R.nets)
            b[i:i + batch] += (A @ b1 + (Wo[None] * o2[:, None, :]) @ b2
                               ) / T1 / len(R.nets)
    W, b, S = centred(W), centred(b), centred(R.mean_score(z))
    err = float(np.abs(b + np.einsum("na,nac->nc", z, W) - S).max())
    return dict(W=W, b=b, z=z, S=S, err_max=err)


def mean_case_weights(R, z):
    """Mean of the case weights over the rows z (not centred), the anchor."""
    M = np.zeros_like(R.branch)
    for W1, b1, W2, b2, Wo, T1 in R.nets:
        h1 = z @ W1.T + b1
        o1 = h1 > 0
        o2 = np.maximum(h1, 0.0) @ W2.T + b2 > 0
        S = np.zeros((Wo.shape[0], W1.shape[0]))
        for a in range(0, len(z), 64):
            A = (Wo[None] * o2[a:a + 64][:, None, :]) @ W2       # (B, L, H)
            S += (A * o1[a:a + 64][:, None, :]).sum(0)
        M += (S / len(z) @ W1).T / T1 / len(R.nets)
    return M + R.branch


def mix_rows(X, n_syn, max_p, rng):
    """Synthetic rows: each feature comes from one of two training rows; the
    second one is used with a probability drawn per row from [0, max_p)."""
    n = len(X)
    i, j = rng.integers(0, n, n_syn), rng.integers(0, n, n_syn)
    p = rng.uniform(0.0, max_p, n_syn)[:, None]
    return np.where(rng.random((n_syn, X.shape[1])) < p, X[j], X[i])


def fit_table(Z, P, w, A, lam):
    """Table closest to the probabilities P on the rows Z with weights w.

    Minimises mean KL(P || softmax(Z M + b)) + lam / 2 x ||M - A||^2 and
    returns M (q, L) and b (L), centred over the classes.
    """
    q, L = Z.shape[1], P.shape[1]
    A = centred(A)
    w = (w / w.sum())[:, None]

    def objective(v):
        M, b = v[:q * L].reshape(q, L), v[q * L:]
        S = Z @ M + b
        S = S - S.max(1, keepdims=True)
        E = np.exp(S)
        t = E.sum(1, keepdims=True)
        loss = -(w * P * (S - np.log(t))).sum()
        G = (E / t - P) * w
        D = M - A
        g = np.concatenate([(Z.T @ G + lam * D).ravel(), G.sum(0)])
        return loss + 0.5 * lam * float((D * D).sum()), g

    v0 = np.zeros(q * L + L)
    v0[:q * L] = A.ravel()
    r = minimize(objective, v0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=MAX_ITER, maxfun=2 * MAX_ITER,
                              maxcor=20, ftol=1e-13, gtol=1e-8))
    M, b = r.x[:q * L].reshape(q, L), r.x[q * L:]
    return centred(M), b - b.mean()


class WeightTable:
    """One weight per coordinate and class and one intercept per class."""

    def __init__(self, reader, M, b):
        self.reader, self.M, self.b = reader, M, b
        self.scale = reader.scale
        self.feature, self.segment = reader.feature, reader.segment
        self.lo, self.hi = reader.lo, reader.hi

    def scores(self, X):
        return self.reader.z(X) @ self.M + self.b

    def proba(self, X):
        return softmax(self.scores(X))

    def segment_weights(self):
        """(q, L) change of the scores for crossing a segment upwards."""
        return self.M / self.scale

    def feature_scores(self, X, ref):
        """(N, F, L) contribution of each feature relative to the case ref.
        scores(X) = scores(ref) + the sum over the features."""
        d = self.reader.z(X) - self.reader.z(np.asarray(ref)[None])
        out = np.zeros((len(d), int(self.feature.max()) + 1,
                        self.M.shape[1]))
        for f in range(out.shape[1]):
            cols = np.flatnonzero(self.feature == f)
            out[:, f] = d[:, cols] @ self.M[cols]
        return out


def matched_table(model, X, seed):
    """The table closest to the model; X: raw training rows, no labels.

    seed is the seed of the split; it only sets the synthetic rows.
    """
    X = np.asarray(X, dtype=np.float64)
    R = Reader(model)
    anchor = mean_case_weights(R, R.z(X))
    rng = np.random.default_rng(int(seed) * 1000 + round(100 * MIX))
    Xs = mix_rows(X, min(SYN_PER_ROW * len(X), SYN_MAX), MIX, rng)
    M, b = fit_table(R.z(Xs), model.predict_proba(Xs), np.ones(len(Xs)),
                     anchor, LAM)
    return WeightTable(R, M, b)


def agreement(P, Q):
    """How close the probabilities Q of a table are to those of the model, P:
    share of rows with the same class, mean total variation distance and mean
    KL divergence KL(P || Q)."""
    lp, lq = (np.log(np.maximum(v, 1e-12)) for v in (P, Q))
    return dict(agree=float((Q.argmax(1) == P.argmax(1)).mean()),
                tv=float(0.5 * np.abs(P - Q).sum(1).mean()),
                kl=float((P * (lp - lq)).sum(1).mean()))


# ---------------------------------------------------------- table rows

def cut_order(xf, yi, bins=None):
    """Cut points of one feature in the order in which component A accepts
    them (the model stores them sorted). xf, yi: the feature and the class
    indices (0 .. L - 1) of the rows on which the encoder was fitted."""
    xf = np.asarray(xf, dtype=np.float64)
    yi = np.asarray(yi)
    n, L = len(xf), int(yi.max()) + 1
    bins = dasde_net.BINS if bins is None else bins
    min_leaf = max(2, n // 64)
    prior = np.bincount(yi, minlength=L) / float(n)
    o = np.argsort(xf, kind="mergesort")
    xs, ys = xf[o], yi[o]

    def split(a, b):
        return dasde_net._best_split(xs[a:b], ys[a:b], L, min_leaf, prior, n)

    segs, out = [], []
    g, t, i = split(0, n)
    if t is not None:
        segs.append((g, t, 0, n, i))
    while segs and len(out) < bins - 1:
        segs.sort(key=lambda s: -s[0])
        g, t, a, b, i = segs.pop(0)
        out.append(t)
        for a2, b2 in ((a, i + 1), (i + 1, b)):
            if b2 - a2 < 2 * min_leaf:
                continue
            g2, t2, i2 = split(a2, b2)
            if t2 is not None:
                segs.append((g2, t2, a2, b2, a2 + i2))
    return out


def value_rows(x, ref_value, cuts=None, missing=None, level_names=None,
               max_levels=MAX_LEVELS, n_cuts=N_CUTS):
    """Split the values of one feature into table rows.

    Returns a list of dicts: label, mask, lower, upper (NaN when listed by
    value), level (name of the value, or ""), is_reference (the row of the
    reference value itself, weight 0) and missing.
    x            (N,) values of the feature in the explained cases
    ref_value    value of the reference case
    cuts         result of cut_order; required when the feature has more
                 than max_levels distinct values
    missing      missing-value marker (omit if there is none); missing
                 values get their own row and use no cut point
    level_names  {value: name}, used when listing value by value
    """
    x = np.asarray(x, dtype=np.float64)
    miss = np.zeros(len(x), dtype=bool) if missing is None else x == missing
    v = np.unique(x[~miss])
    names = level_names or {}
    rows = []

    def add(label, mask, lower=np.nan, upper=np.nan, level="",
            is_reference=False, is_missing=False):
        if mask.any():
            rows.append(dict(label=label, mask=mask, lower=lower,
                             upper=upper, level=level,
                             is_reference=is_reference, missing=is_missing))

    if len(v) <= max_levels:
        for u in v:
            name = names.get(float(u), f"{u:g}")
            add(name, (x == u) & ~miss, level=name,
                is_reference=bool(u == ref_value))
    else:
        if cuts is None:
            raise ValueError("cuts is required when a feature has more than "
                             "max_levels values")
        use = sorted([t for t in cuts if t > v.min()][:n_cuts])
        bounds = [-np.inf] + use + [np.inf]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if np.isfinite(a) and np.isfinite(b):
                lab = f"{a:g} to {b:g}"
            else:
                lab = f"<= {b:g}" if np.isfinite(b) else f"> {a:g}"
            add(lab, (x > a) & (x <= b) & ~miss, float(a), float(b))
    add("not recorded", miss, is_missing=True)
    return rows


def value_table(table, X, rows, ref):
    """Weights of table rows: mean of feature_scores over the cases of a row.

    rows is [(feature column, boolean mask), ...]. Returns value (R, L) and
    n (R,), the number of cases per row."""
    C = table.feature_scores(X, ref)
    value = np.zeros((len(rows), table.M.shape[1]))
    n = np.zeros(len(rows), dtype=int)
    for r, (f, m) in enumerate(rows):
        m = np.asarray(m, dtype=bool)
        if not m.any():
            raise ValueError(f"row {r} has no cases")
        value[r], n[r] = C[m, f].mean(0), int(m.sum())
    return value, n


def top_weights(value, row_names, class_names, k=5, rows=None):
    """Top k weights per class, ranked by absolute value, signs kept.

    rows optionally restricts the rows that are ranked (row indices).
    Returns {class: [(row index, row name, signed weight), ...]}; ties in
    absolute value keep the row order (stable sort).
    """
    value = np.asarray(value, dtype=np.float64)
    idx = np.arange(value.shape[0]) if rows is None else np.asarray(rows)
    out = {}
    for c, name in enumerate(class_names):
        order = idx[np.argsort(-np.abs(value[idx, c]), kind="stable")[:k]]
        out[str(name)] = [(int(i), row_names[i], float(value[i, c]))
                          for i in order]
    return out
