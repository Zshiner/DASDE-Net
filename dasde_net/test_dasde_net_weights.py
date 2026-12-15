# -*- coding: utf-8 -*-
"""Unit tests of dasde_net_weights.py on synthetic data (CPU, well under a minute).

    python dasde_net/test_dasde_net_weights.py      # or: pytest dasde_net
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import dasde_net  # noqa: E402
import dasde_net_weights as W  # noqa: E402

CACHE = {}


def data():
    """Three classes, two continuous features, one presence feature, one
    constant feature and a missing-value marker (-1) in the last feature."""
    rng = np.random.default_rng(3)
    n = 240
    y = np.repeat([0, 1, 2], [140, 70, 30])
    X = np.zeros((n, 5))
    X[:, 0] = rng.normal(size=n) + 1.2 * (y == 1)
    X[:, 1] = rng.normal(size=n) + 1.5 * (y == 2) * (X[:, 0] > 0)
    X[:, 2] = (rng.random(n) < 0.2 + 0.5 * (y == 2)).astype(float)
    X[:, 3] = 7.0
    X[:, 4] = np.where(rng.random(n) < 0.1, -1.0, rng.integers(0, 12, n))
    p = rng.permutation(n)
    return X[p], y[p]


def fitted():
    if not CACHE:
        X, y = data()
        n_net = dasde_net.N_NET
        dasde_net.N_NET = 3               # three networks are enough here
        try:
            model = dasde_net.fit_dasde_net(X, y, np.arange(160), 0)
        finally:
            dasde_net.N_NET = n_net
        CACHE.update(X=X, y=y, model=model, tr=X[:160], te=X[160:],
                     ref=np.array([0.0, 0.0, 0.0, 7.0, 5.0]),
                     table=W.matched_table(model, X[:160], 0))
    return CACHE


def test_case_weights_reproduce_the_mean_score():
    c = fitted()
    before = c["model"].predict_proba(c["te"])
    r = W.case_weights(c["model"], c["te"])
    assert r["err_max"] < 1e-9
    assert np.abs(r["W"].sum(2)).max() < 1e-9       # centred over the classes
    # reading the weights leaves the model unchanged
    assert np.array_equal(before, c["model"].predict_proba(c["te"]))
    # the mean score is the mean over the networks of net / T1 + branch
    S = np.mean([m.scores(m.inputs(c["te"])).detach().double().numpy()
                 for m in c["model"].members], axis=0)
    assert np.abs(W.centred(S) - r["S"]).max() < 1e-4


def test_anchor_is_the_mean_of_the_case_weights():
    c = fitted()
    R = W.Reader(c["model"])
    A = W.centred(W.mean_case_weights(R, R.z(c["tr"])))
    assert np.abs(A - W.case_weights(c["model"], c["tr"])["W"].mean(0)
                  ).max() < 1e-12


def test_matched_table_is_reproducible_and_closer_than_the_anchor():
    c = fitted()
    t = c["table"]
    again = W.matched_table(c["model"], c["tr"], 0)
    assert np.array_equal(t.M, again.M) and np.array_equal(t.b, again.b)
    assert np.abs(t.M.sum(1)).max() < 1e-9 and abs(t.b.sum()) < 1e-9
    R = t.reader
    Z = R.z(c["tr"])
    P = c["model"].predict_proba(c["tr"])
    A = W.centred(W.mean_case_weights(R, Z))
    anchor = W.softmax(Z @ A + (W.centred(R.mean_score(Z)) - Z @ A).mean(0))
    assert (W.agreement(P, t.proba(c["tr"]))["kl"]
            < W.agreement(P, anchor)["kl"])


def test_fit_table_reaches_the_optimum():
    c = fitted()
    R = c["table"].reader
    Z, P = R.z(c["tr"]), c["model"].predict_proba(c["tr"])
    A, lam = W.centred(W.mean_case_weights(R, Z)), 0.05
    w = np.ones(len(Z))
    M, b = W.fit_table(Z, P, w, A, lam)

    def loss(M_, b_):
        Q = np.maximum(W.softmax(Z @ M_ + b_), 1e-300)
        kl = (P * (np.log(np.maximum(P, 1e-300)) - np.log(Q))).sum(1).mean()
        return kl + 0.5 * lam * ((M_ - A) ** 2).sum()
    best = loss(M, b)
    rng = np.random.default_rng(0)
    for _ in range(20):
        dM = 1e-2 * W.centred(rng.normal(size=M.shape))
        db = 1e-2 * W.centred(rng.normal(size=b.shape))
        assert loss(M + dM, b + db) > best
    # a very large penalty returns the anchor
    M2, _ = W.fit_table(Z, P, w, A, 1e6)
    assert np.abs(M2 - A).max() < 1e-4


def test_feature_scores_add_up():
    c = fitted()
    t = c["table"]
    f = t.feature_scores(c["te"], c["ref"])
    assert f.shape == (len(c["te"]), 5, 3)
    back = t.scores(c["ref"][None]) + f.sum(1)
    assert np.abs(back - t.scores(c["te"])).max() < 1e-9
    assert np.abs(f[:, 3]).max() == 0.0               # constant feature


def test_segment_weights_are_whole_segment_changes():
    c = fitted()
    t = c["table"]
    sw = t.segment_weights()
    for j in np.flatnonzero(t.feature == 0):
        x = np.tile(c["ref"], (2, 1))
        x[0, 0], x[1, 0] = t.lo[j], t.hi[j]
        s = t.scores(x)
        assert np.abs((s[1] - s[0]) - sw[j]).max() < 1e-9
    k = int(np.flatnonzero(t.feature == 3)[0])
    assert t.lo[k] == -np.inf and t.hi[k] == np.inf


def test_value_table_of_a_presence_feature():
    c = fitted()
    t, X, ref = c["table"], c["X"], c["ref"]
    rows = W.value_rows(X[:, 2], 0.0)
    assert [r["label"] for r in rows] == ["0", "1"]
    assert [r["is_reference"] for r in rows] == [True, False]
    value, n = W.value_table(t, X, [(2, r["mask"]) for r in rows], ref)
    assert np.abs(value[0]).max() == 0.0 and n.sum() == len(X)
    present, absent = ref.copy(), ref.copy()
    present[2], absent[2] = 1.0, 0.0
    d = t.scores(present[None])[0] - t.scores(absent[None])[0]
    assert np.abs(value[1] - d).max() < 1e-9


def test_cut_order_replays_the_encoder():
    c = fitted()
    X, y = c["tr"], np.unique(c["y"][:160], return_inverse=True)[1]
    enc = c["table"].reader.enc
    for f in (0, 1, 2, 4):
        cuts = W.cut_order(X[:, f], y)
        e = enc.edges_[f]
        inner = np.unique([v for v in cuts if e[0] < v < e[-1]])
        assert np.array_equal(inner, e[1:-1])
    assert W.cut_order(X[:, 3], y) == []              # constant feature


def test_value_rows_and_top_weights():
    c = fitted()
    X = c["X"]
    y = np.unique(c["y"][:160], return_inverse=True)[1]
    cuts = W.cut_order(c["tr"][:, 4], y)
    rows = W.value_rows(X[:, 4], 5.0, cuts=cuts, missing=-1.0)
    assert rows[-1]["missing"] and rows[-1]["mask"].sum() == (
        X[:, 4] == -1).sum()
    masks = np.array([r["mask"] for r in rows])
    assert (masks.sum(0) == 1).all()                  # every case in one row
    assert len(rows) <= W.N_CUTS + 2
    v = np.array([[0.1, -0.1], [-0.5, 0.5], [0.3, -0.3]])
    top = W.top_weights(v, ["a", "b", "c"], ["x", "y"], k=2)
    assert top["x"] == [(1, "b", -0.5), (2, "c", 0.3)]
    assert top["y"] == [(1, "b", 0.5), (2, "c", -0.3)]


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok  ", t.__name__, flush=True)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
