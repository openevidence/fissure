"""Regression tests for scale-invariant predict_proba(), single-pass tl.predict(), and D>8 k-NN precision."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from fissure import Fissure, tl
from fissure import _core as fissure_core
from fissure._knn import _ivf_knn_cpu, _ivf_knn_query_cpu, compute_knn, query_knn


class _MockAnnData:
    """Minimal duck-typed AnnData container for testing fissure.tl without hard anndata dependency."""

    def __init__(self, X: np.ndarray) -> None:
        self.X = X
        self.obs: dict = {}
        self.uns: dict = {}
        self.obsm: dict = {}

    def copy(self) -> "_MockAnnData":
        out = _MockAnnData(self.X.copy())
        out.obs = dict(self.obs)
        out.uns = dict(self.uns)
        out.obsm = dict(self.obsm)
        return out


def test_predict_proba_scale_invariance_below_1e6():
    """predict_proba() and OOD novelty must remain invariant under 1e-12 scaling just like fit()."""
    rng = np.random.default_rng(7)
    D = 12
    c0 = np.zeros(D, dtype=np.float64)
    c1 = np.zeros(D, dtype=np.float64)
    c1[0] = 8.0
    c2 = np.zeros(D, dtype=np.float64)
    c2[1] = 15.0

    X_tr = np.vstack([
        c0 + rng.standard_normal((120, D)) * 0.5,
        c1 + rng.standard_normal((120, D)) * 0.5,
    ])
    X_in = np.vstack([
        c0 + rng.standard_normal((30, D)) * 0.5,
        c1 + rng.standard_normal((30, D)) * 0.5,
    ])
    X_ood = c2 + rng.standard_normal((30, D)) * 0.5

    m_orig = Fissure(device="cpu").fit(X_tr.astype(np.float32))
    m_small = Fissure(device="cpu").fit(X_tr * 1e-12)
    assert m_orig.n_clusters_ == 2 and m_small.n_clusters_ == 2

    p_in_o, nov_in_o = m_orig.predict_proba(X_in.astype(np.float32))
    p_in_s, nov_in_s = m_small.predict_proba(X_in * 1e-12)
    p_ood_o, nov_ood_o = m_orig.predict_proba(X_ood.astype(np.float32))
    p_ood_s, nov_ood_s = m_small.predict_proba(X_ood * 1e-12)

    assert np.allclose(p_in_o, p_in_s, atol=1e-4)
    assert np.allclose(p_ood_o, p_ood_s, atol=1e-4)
    assert np.allclose(nov_in_o, nov_in_s, rtol=1e-3, atol=1e-5)
    assert np.allclose(nov_ood_o, nov_ood_s, rtol=1e-3, atol=1e-5)


def test_tl_predict_single_knn_pass_with_n_clusters(monkeypatch):
    """tl.predict(..., n_clusters=k) must run query_knn once while matching Fissure.predict(n_clusters=k)."""
    rng = np.random.default_rng(13)
    D = 10
    X_tr = np.vstack([
        rng.standard_normal((80, D)) * 0.4 + np.eye(1, D, 0)[0] * 0.0,
        rng.standard_normal((80, D)) * 0.4 + np.eye(1, D, 0)[0] * 8.0,
        rng.standard_normal((80, D)) * 0.4 + np.eye(1, D, 1)[0] * 8.0,
    ]).astype(np.float32)
    X_q = np.vstack([
        rng.standard_normal((20, D)) * 0.4,
        rng.standard_normal((20, D)) * 0.4 + np.eye(1, D, 0)[0] * 8.0,
        rng.standard_normal((20, D)) * 0.4 + np.eye(1, D, 1)[0] * 8.0,
    ]).astype(np.float32)

    adata_ref = _MockAnnData(X_tr)
    adata_q = _MockAnnData(X_q)
    tl.fissure(adata_ref, device="cpu")
    assert adata_ref.uns["fissure"]["n_clusters"] >= 3

    direct_model = Fissure(device="cpu").fit(X_tr)
    expected = direct_model.predict(X_q, n_clusters=2)

    calls = {"n": 0}
    orig_qknn = fissure_core.query_knn

    def counting_qknn(*args, **kwargs):
        calls["n"] += 1
        return orig_qknn(*args, **kwargs)

    monkeypatch.setattr(fissure_core, "query_knn", counting_qknn)
    tl.predict(adata_q, adata_ref, n_clusters=2, device="cpu")

    assert calls["n"] == 1
    assert np.array_equal(np.asarray(adata_q.obs["fissure"], dtype=int), expected)


def test_exact_knn_cpu_no_norm_cancellation_d20():
    """D>8 exact CPU k-NN and query_knn must not suffer float32 ||x||^2 cancellation on +-10000 clusters."""
    rng = np.random.default_rng(1)
    Xa = rng.standard_normal((100, 20)).astype(np.float32)
    Xb = rng.standard_normal((100, 20)).astype(np.float32)
    Xa[:, 0] += 10000.0
    Xb[:, 0] -= 10000.0
    X = np.vstack([Xa, Xb])
    Xc = (X.astype(np.float64) - X.mean(axis=0, dtype=np.float64)).astype(np.float32)

    _, dist = compute_knn(Xc, k=6, device="cpu")
    D_true = cdist(Xc.astype(np.float64), Xc.astype(np.float64))
    np.fill_diagonal(D_true, np.inf)
    D_true_topk = np.sort(D_true, axis=1)[:, :6]

    assert np.all(dist[:, 0] > 0.0)
    assert np.allclose(dist, D_true_topk, rtol=1e-4, atol=1e-4)

    _, qdist = query_knn(Xc, Xc[:20], k=6, device="cpu")
    Q_true = np.sort(cdist(Xc[:20].astype(np.float64), Xc.astype(np.float64)), axis=1)[:, :6]
    assert np.allclose(qdist[:, 1:], Q_true[:, 1:], rtol=1e-4, atol=1e-4)
    assert np.allclose(qdist, Q_true, rtol=1e-4, atol=5e-4)


def test_ivf_knn_cpu_bucket_shift_no_cancellation():
    """IVF k-NN and IVF query on CPU must subtract bucket centroids so +-10000 clusters keep local precision."""
    rng = np.random.default_rng(5)
    Xa = rng.standard_normal((200, 12)).astype(np.float32)
    Xb = rng.standard_normal((200, 12)).astype(np.float32)
    Xa[:, 0] += 10000.0
    Xb[:, 0] -= 10000.0
    X = np.vstack([Xa, Xb])

    _, dist = _ivf_knn_cpu(X, k=6, n_probe=16)
    D_true = cdist(X.astype(np.float64), X.astype(np.float64))
    np.fill_diagonal(D_true, np.inf)
    D_true_topk = np.sort(D_true, axis=1)[:, :6]

    assert np.all(dist[:, 0] > 0.0)
    assert np.allclose(dist, D_true_topk, rtol=1e-4, atol=1e-4)

    _, qdist = _ivf_knn_query_cpu(X, X[:30], k=6, n_probe=16)
    Q_true = np.sort(cdist(X[:30].astype(np.float64), X.astype(np.float64)), axis=1)[:, :6]
    assert np.allclose(qdist, Q_true, rtol=1e-4, atol=1e-4)
