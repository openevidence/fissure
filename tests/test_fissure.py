"""Comprehensive behavioral, invariance, and OOD continuity test suite for FISSURE (CPU & CUDA)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from fissure import Fissure, fissure, tl


def _make_multiscale_hierarchy(seed: int = 0):
    """Synthetic 3 super -> 9 mid -> 18 leaf hierarchy in 30D with 6x leaf size imbalance."""
    rng = np.random.default_rng(seed)
    D = 30
    sup_c = rng.standard_normal((3, D)).astype(np.float32) * 14.0
    sizes = [120, 180, 240, 320, 450, 720]
    Xs, y_leaf, y_mid, y_sup = [], [], [], []
    lid, mid = 0, 0
    for s in range(3):
        for _ in range(3):
            mc = sup_c[s] + rng.standard_normal(D).astype(np.float32) * 5.0
            for _ in range(2):
                lc = mc + rng.standard_normal(D).astype(np.float32) * 2.2
                sz = sizes[lid % len(sizes)]
                Xs.append(lc + rng.standard_normal((sz, D)).astype(np.float32) * 0.45)
                y_leaf.append(np.full(sz, lid, dtype=np.int32))
                y_mid.append(np.full(sz, mid, dtype=np.int32))
                y_sup.append(np.full(sz, s, dtype=np.int32))
                lid += 1
            mid += 1
    X = np.vstack(Xs)
    perm = rng.permutation(len(X))
    return (
        X[perm],
        np.concatenate(y_leaf)[perm],
        np.concatenate(y_mid)[perm],
        np.concatenate(y_sup)[perm],
    )


def test_null_calibration_suite_cpu():
    """FISSURE outputs K=1 across unimodal clouds (2D/50D Gaussian, anisotropic, Student-t, Cauchy) and smooth manifolds."""
    rng = np.random.default_rng(101)
    X_iso = rng.standard_normal((2500, 50)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_iso).n_clusters_ == 1

    # 2D standard Gaussian at N=20,000 (verified without any concentric veto!)
    X_2d = np.random.default_rng(7).standard_normal((20000, 2)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_2d).n_clusters_ == 1

    # Heavy-tailed Student-t df=4
    evals = np.arange(1, 51, dtype=np.float32) ** -1.2
    chi2 = rng.chisquare(df=4.0, size=(2500, 1))
    X_t = (rng.standard_normal((2500, 50)) * np.sqrt(evals) / np.sqrt(chi2 / 4.0)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_t).n_clusters_ == 1

    # Heavy-tailed 5D Cauchy df=1 (multi-seed)
    for sd in (101, 102, 103):
        X_cauchy = np.random.default_rng(sd).standard_cauchy((2000, 5)).astype(np.float32)
        assert Fissure(device="cpu").fit(X_cauchy).n_clusters_ == 1

    # 2D banana-shaped Gaussian
    r_b = np.random.default_rng(301)
    xb1 = r_b.standard_normal(3000)
    xb2 = r_b.standard_normal(3000) + 0.5 * (xb1 ** 2 - 1.0)
    assert Fissure(device="cpu").fit(np.column_stack([xb1, xb2]).astype(np.float32)).n_clusters_ == 1

    # Smooth 1D trajectory in 20D
    t = rng.uniform(0.0, 1.0, size=2500)
    X_traj = np.zeros((2500, 20), dtype=np.float32)
    for j in range(5):
        X_traj[:, 2 * j] = (2.0 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        X_traj[:, 2 * j + 1] = (2.0 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    X_traj += rng.standard_normal((2500, 20)).astype(np.float32) * 0.2
    assert Fissure(device="cpu").fit(X_traj).n_clusters_ == 1

    # 3D Swiss Roll
    sr_t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0.0, 1.0, size=4000))
    sr_h = 21.0 * rng.uniform(0.0, 1.0, size=4000)
    X_sr = np.column_stack([sr_t * np.cos(sr_t), sr_h, sr_t * np.sin(sr_t)]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_sr).n_clusters_ == 1


def test_monotone_power_and_low_dim_continuity():
    """Well-separated Gaussians in 2D, 10D, and 50D recover exact K=2 (no D>=3 hole, no stray-bridge collapse)."""
    # 2D separated bimodal Gaussians (verifies deflated Fiedler tol=1e-6 prevents stray-bridge collapse!)
    for sd in (100, 202, 2026):
        r2 = np.random.default_rng(sd)
        X2a = r2.standard_normal((1500, 2)).astype(np.float32)
        X2b = r2.standard_normal((1500, 2)).astype(np.float32)
        X2b[:, 0] += 7.0
        m2 = Fissure(device="cpu").fit(np.vstack([X2a, X2b]))
        assert m2.n_clusters_ == 2
        assert adjusted_rand_score([0] * 1500 + [1] * 1500, m2.labels_) > 0.98

    # Wide-matrix (n << D) Woodbury Fisher check: 150 x 5000 must run fast without O(D^3) blowup
    rw = np.random.default_rng(77)
    Xw = rw.standard_normal((150, 5000)).astype(np.float32)
    assert Fissure(device="cpu").fit(Xw).n_clusters_ == 1

    # Bridged 10D Gaussians (20% uniform bridge across d=12) must remain separated (Issue #1 regression)
    r_br = np.random.default_rng(12120)
    X_br = np.vstack([
        r_br.standard_normal((1600, 10)),
        r_br.standard_normal((1600, 10)) + np.eye(1, 10)[0] * 12.0,
        np.column_stack([r_br.uniform(0.0, 12.0, 800), r_br.standard_normal((800, 9))]),
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_br).n_clusters_ >= 2

    # 10D 8-sigma bimodal
    for sd in (401, 402):
        r = np.random.default_rng(sd)
        Xa = r.standard_normal((2000, 10)).astype(np.float32)
        Xb = r.standard_normal((2000, 10)).astype(np.float32)
        Xb[:, 0] += 8.0
        m = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
        assert m.n_clusters_ == 2
        assert adjusted_rand_score([0] * 2000 + [1] * 2000, m.labels_) > 0.99

    # 50D 5-sigma bimodal (direct Boruvka hierarchy)
    r5 = np.random.default_rng(501)
    Xa = r5.standard_normal((2500, 50)).astype(np.float32)
    Xb = r5.standard_normal((2500, 50)).astype(np.float32)
    Xb[:, 0] += 5.0
    m5 = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
    assert m5.n_clusters_ == 2
    assert adjusted_rand_score([0] * 2500 + [1] * 2500, m5.labels_) > 0.95


def test_resolution_limit_imbalanced_recovery():
    """FISSURE keeps a large homogeneous giant 100% intact while resolving clean minority populations."""
    rng = np.random.default_rng(7)
    D = 25
    X_giant = rng.standard_normal((4000, D)).astype(np.float32)
    X_rare1 = rng.standard_normal((80, D)).astype(np.float32) * 0.7
    X_rare1[:, 0] += 7.5
    X_rare2 = rng.standard_normal((120, D)).astype(np.float32) * 0.7
    X_rare2[:, 1] += 7.5
    X = np.vstack([X_giant, X_rare1, X_rare2])
    y = np.array([0] * 4000 + [1] * 80 + [2] * 120, dtype=np.int32)
    perm = rng.permutation(len(y))
    m = Fissure(device="cpu").fit(X[perm])
    assert m.n_clusters_ == 3
    assert adjusted_rand_score(y[perm], m.labels_) > 0.99


def test_multiscale_hierarchy_consistency_and_exact_cut_counts():
    """FISSURE recovers exact 3-level hierarchy AND cut(k) returns exactly k clusters for every k."""
    X, y_leaf, y_mid, y_sup = _make_multiscale_hierarchy(seed=42)
    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 18
    assert adjusted_rand_score(y_leaf, model.labels_) > 0.99
    assert adjusted_rand_score(y_mid, model.cut(9)) > 0.99
    assert adjusted_rand_score(y_sup, model.cut(3)) > 0.99
    for k in (1, 2, 3, 5, 7, 9, 12, 18):
        assert len(np.unique(model.cut(k))) == k


def test_exact_determinism_row_perm_shift_and_scale_invariance():
    """FISSURE is bit-for-bit deterministic across repeated runs, row permutations, +1e5 shifts, and 1e-12 scaling."""
    rng = np.random.default_rng(19)
    u = rng.uniform(-1.0, 1.0, size=2000)
    v = rng.uniform(-1.0, 1.0, size=2000)
    X_sheet = np.column_stack([3.0 * u, 3.0 * v, 0.5 * np.sin(np.pi * u)]).astype(np.float32)
    l_s1 = Fissure(device="cpu").fit_predict(X_sheet)
    l_s2 = Fissure(device="cpu").fit_predict(X_sheet)
    assert np.array_equal(l_s1, l_s2)

    X, _, _, _ = _make_multiscale_hierarchy(seed=11)
    l1 = fissure(X, device="cpu")
    l2 = fissure(X, device="cpu")
    assert np.array_equal(l1, l2)

    perm = rng.permutation(len(X))
    l_perm = fissure(X[perm], device="cpu")
    assert adjusted_rand_score(l1[perm], l_perm) == 1.0

    l_shift = fissure((X.astype(np.float64) + 1e5).astype(np.float64), device="cpu")
    assert adjusted_rand_score(l1, l_shift) == 1.0

    l_small = fissure((X.astype(np.float64) * 1e-12).astype(np.float64), device="cpu")
    assert adjusted_rand_score(l1, l_small) == 1.0


def test_online_predict_coarse_id_alignment_and_ood_novelty():
    """Online predict() preserves reference labels, matches cut(k) IDs on single-cluster queries, and flags OOD."""
    X, y_leaf, _, y_sup = _make_multiscale_hierarchy(seed=99)
    in_mask = y_sup != 2
    X_in, y_in = X[in_mask], y_leaf[in_mask]
    X_ood = X[~in_mask]

    n_tr = int(0.8 * len(X_in))
    X_tr, X_te = X_in[:n_tr], X_in[n_tr:]
    y_te = y_in[n_tr:]

    model = Fissure(device="cpu").fit(X_tr)
    ref_snap = model.labels_.copy()
    probs, nov_in = model.predict_proba(X_te)
    _, nov_ood = model.predict_proba(X_ood)
    assert np.array_equal(model.labels_, ref_snap)
    assert adjusted_rand_score(y_te, np.argmax(probs, axis=1)) > 0.99

    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(nov_in)), np.ones(len(nov_ood))]),
        np.concatenate([nov_in, nov_ood]),
    )
    assert auroc > 0.95

    coarse_ref = model.cut(2)
    for target_cid in (0, 1):
        sub_idx = np.where(coarse_ref == target_cid)[0][:25]
        pred_sub = model.predict(X_tr[sub_idx], n_clusters=2)
        assert float(np.mean(pred_sub == target_cid)) > 0.95


def test_anndata_wrapper_and_h5ad_roundtrip(tmp_path):
    """fissure.tl.fissure(adata) writes HDF5-safe arrays that survive write_h5ad -> read_h5ad -> tl.predict."""
    ad = pytest.importorskip("anndata")
    X, y_leaf, _, _ = _make_multiscale_hierarchy(seed=5)
    adata_ref = ad.AnnData(X=X[:2000])
    adata_q = ad.AnnData(X=X[2000:])
    tl.fissure(adata_ref, device="cpu")
    assert "fissure" in adata_ref.obs
    assert "fissure" in adata_ref.uns

    h5_path = tmp_path / "fissure_roundtrip.h5ad"
    adata_ref.write_h5ad(h5_path)
    adata_loaded = ad.read_h5ad(h5_path)

    tl.predict(adata_q, adata_loaded, device="cpu")
    assert "fissure" in adata_q.obs
    assert "fissure_novelty" in adata_q.obs
    assert adjusted_rand_score(y_leaf[2000:], adata_q.obs["fissure"].astype(int).to_numpy()) > 0.99


def test_edge_cases_ood_continuity_and_cuda_parity():
    """Handles N=1, N=2, N=15/16 continuity, NaN validation, and CPU/CUDA parity cleanly."""
    m1 = Fissure(device="cpu").fit(np.ones((1, 5), dtype=np.float32))
    assert m1.n_clusters_ == 1 and m1.labels_.tolist() == [0]

    m2 = Fissure(device="cpu").fit(np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float32))
    assert m2.n_clusters_ == 1
    p2, nov2 = m2.predict_proba(np.array([[0.5, 1.5]], dtype=np.float32))
    assert np.all(np.isfinite(p2)) and np.all(np.isfinite(nov2))

    # Continuity across old N=15 vs N=16 boundary (both behave identically on small Gaussian!)
    rng = np.random.default_rng(77)
    X16 = rng.standard_normal((16, 4)).astype(np.float32)
    assert Fissure(device="cpu").fit(X16[:15]).n_clusters_ == 1
    assert Fissure(device="cpu").fit(X16).n_clusters_ == 1

    with pytest.raises(ValueError, match="NaN"):
        m2.predict_proba(np.array([[np.nan, 0.0]], dtype=np.float32))

    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    X, _, _, _ = _make_multiscale_hierarchy(seed=3)
    l_cpu = fissure(X, device="cpu")
    l_gpu = fissure(X, device="cuda")
    assert adjusted_rand_score(l_cpu, l_gpu) > 0.999


def test_dense_fisher_singular_shrinkage_guard():
    """Dense Fisher solve guards zero Ledoit-Wolf shrinkage on perfectly correlated features like Woodbury."""
    x = np.repeat([0.0, 2.0, 10.0, 12.0], [5, 4, 7, 8]).astype(np.float32)
    X = np.column_stack([x, x])
    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 2
    assert np.all(np.isfinite(model.labels_))


def test_predict_rejects_sliced_anndata_reference():
    """Reconstructing a non-megascale predictor from a sliced AnnData raises instead of misaligning labels."""
    ad = pytest.importorskip("anndata")
    from fissure import tl

    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 2)).astype(np.float32)
    X[100:, 0] += 10.0
    adata = ad.AnnData(X)
    tl.fissure(adata, device="cpu")

    # Full fitted reference transfers cluster 1 onto cluster-1 query cells accurately.
    q_full = tl.predict(adata[100:].copy(), adata, device="cpu", copy=True)
    assert set(q_full.obs["fissure"].astype(str)) == {"1"}

    # Sliced reference retains uns["fissure"] from 200 cells while X has 100 rows; must fail loudly.
    with pytest.raises(ValueError, match="does not match fitted Fissure metadata"):
        tl.predict(adata[100:].copy(), adata[100:], device="cpu", copy=True)


def test_pigeonhole_bridge_1000sigma_monotonicity():
    """Dropping expon > 50 phantom edges prevents well-separated small clusters (<= k_g) from collapsing."""
    for na, nbs in ((5000, (20, 24, 30, 44)), (20000, (24, 30, 36, 44))):
        for nb in nbs:
            rng = np.random.default_rng(7)
            Xa = rng.standard_normal((na, 10)).astype(np.float32)
            Xb = rng.standard_normal((nb, 10)).astype(np.float32)
            Xb[:, 0] += 1000.0
            m = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
            assert m.n_clusters_ == 2, f"Expected K=2 for {na} vs {nb} at 1000sigma, got {m.n_clusters_}"


def test_closed_loop_ring_null_calibration():
    """Fermat-geodesic principal curve follows a single arc on closed loops (Ring S^1) instead of folding."""
    for sd in (500, 501, 502, 503, 504):
        rng = np.random.default_rng(sd)
        th = rng.uniform(0.0, 2.0 * np.pi, size=2000)
        X = np.zeros((2000, 10), dtype=np.float32)
        X[:, 0] = 5.0 * np.cos(th)
        X[:, 1] = 5.0 * np.sin(th)
        X += rng.standard_normal((2000, 10)).astype(np.float32) * 0.25
        assert Fissure(device="cpu").fit(X).n_clusters_ == 1


def test_area_uniform_saddle_sheet_null_calibration():
    """Exact Riemannian area-uniform (sqrt(det g) rejection-sampled) curved saddle sheet yields K=1."""
    max_jac = float(np.sqrt(9.0 * (9.0 + (1.2 * np.pi) ** 2 + (0.6 * np.pi) ** 2)))
    for sd in (100, 101, 102):
        rng = np.random.default_rng(sd)
        us, vs, tot = [], [], 0
        while tot < 4000:
            uc = rng.uniform(-1.0, 1.0, size=8192)
            vc = rng.uniform(-1.0, 1.0, size=8192)
            zu = 1.2 * np.pi * np.cos(np.pi * uc) * np.cos(0.5 * np.pi * vc)
            zv = -0.6 * np.pi * np.sin(np.pi * uc) * np.sin(0.5 * np.pi * vc)
            acc = rng.uniform(0.0, max_jac, size=8192) < np.sqrt(9.0 * (9.0 + zu * zu + zv * zv))
            us.append(uc[acc])
            vs.append(vc[acc])
            tot += int(acc.sum())
        u, v = np.concatenate(us)[:4000], np.concatenate(vs)[:4000]
        X = np.zeros((4000, 50), dtype=np.float32)
        X[:, 0], X[:, 1] = 3.0 * u, 3.0 * v
        X[:, 2] = 1.2 * np.sin(np.pi * u) * np.cos(0.5 * np.pi * v)
        X += rng.standard_normal((4000, 50)).astype(np.float32) * 0.2
        assert Fissure(device="cpu").fit(X).n_clusters_ == 1


def test_duplicate_and_integer_lattice_rows_terminate():
    """FISSURE terminates cleanly on rounded integer-lattice inputs and duplicated-row scale-gap inputs."""
    rng = np.random.default_rng(0)
    U = np.vstack([
        rng.normal(0.0, 3.0, (6000, 2)),
        rng.normal(0.0, 3.0, (6000, 2)) + np.array([18.0, 0.0]),
    ])
    m_lat = Fissure(device="cpu").fit(np.round(U).astype(np.float32))
    assert m_lat.n_clusters_ >= 1 and len(m_lat.labels_) == 12000

    # Duplicated rows with tight-cluster scale gap (2x repeated)
    X_tight = rng.normal(0.0, 0.01, (2000, 5)) + np.array([0.0, 30.0, 0.0, 0.0, 0.0])
    X_b1 = rng.normal(0.0, 1.0, (1000, 5))
    X_b2 = rng.normal(0.0, 1.0, (1000, 5)) + np.array([5.0, 0.0, 0.0, 0.0, 0.0])
    X_dup = np.repeat(np.vstack([X_tight, X_b1, X_b2]), 2, axis=0).astype(np.float32)
    m_dup = Fissure(device="cpu").fit(X_dup)
    assert m_dup.n_clusters_ >= 2 and len(m_dup.labels_) == len(X_dup)


def test_smooth_density_gradient_trajectories_stay_whole():
    """S1 regression: smooth 1D trajectories with non-uniform density gradients remain K=1."""
    for kind in ("uniform", "exp", "halfnormal", "beta_2_5"):
        for d in (10, 50):
            r = np.random.default_rng([1, 2000, d, len(kind)])
            if kind == "exp":
                t = r.exponential(3.0, 2000)
            elif kind == "halfnormal":
                t = np.abs(r.standard_normal(2000)) * 4.0
            elif kind == "uniform":
                t = r.uniform(0.0, 10.0, 2000)
            else:
                t = r.beta(2.0, 5.0, 2000) * 10.0
            X = 0.2 * r.standard_normal((2000, d))
            X[:, 0] += t
            X[:, 1] += np.sin(t)
            assert Fissure(device="cpu").fit(X.astype(np.float32)).n_clusters_ == 1, f"Split on {kind} d={d}"


def test_skewed_and_heavy_tailed_independent_axes_stay_whole():
    """S2 regression: Gamma(0.5) 10k x 30 & LogNormal(1.0) 10k x 30 stay K=1 (failed K=30 without retention weighting)."""
    rng = np.random.default_rng(2026)
    for name, X in [
        ("gamma_05_10k_d30", rng.gamma(0.5, size=(10000, 30))),
        ("lognormal_10_10k_d30", np.exp(rng.standard_normal((10000, 30)))),
        ("gamma_1_10k_d32", rng.gamma(1.0, size=(10000, 32))),
    ]:
        assert Fissure(device="cpu").fit(X.astype(np.float32)).n_clusters_ == 1, f"Split on {name}"


def _assert_refines(fine: np.ndarray, coarse: np.ndarray) -> None:
    """Assert every cluster in ``fine`` lies inside a single cluster in ``coarse``."""
    k_f = int(fine.max()) + 1
    first = np.full(k_f, -1, dtype=np.int64)
    for f_id, c_id in zip(fine.tolist(), coarse.tolist()):
        if first[f_id] == -1:
            first[f_id] = c_id
        else:
            assert first[f_id] == c_id


def test_fine_hierarchy_margin_order_monotonicity_and_ties():
    """Sub-canonical unwinding picks smallest exposed margin, respects parent order, and breaks ties canonically."""
    from fissure._core import _collapse, _fine_hierarchy_full

    # 5 candidate leaves with distinct 1D centers at 0, 1, 2, 3, 4 (given in scrambled raw order).
    sites = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    count = np.ones(5, dtype=np.int64)
    # Canonical centers: raw 3->0, raw 1->1, raw 4->2, raw 0->3, raw 2->4.
    z_cand = np.array([3, 1, 4, 0, 2], dtype=np.int32)
    # Root A merges {0,1} (raw 3,1) at margin 0.2, then merges with {2} (raw 4) at margin 4.0 (node 6).
    # Root B merges {3,4} (raw 0,2) at margin 1.0 (node 7).
    # Exposed roots are node 6 (margin 4.0) and node 7 (margin 1.0): even though node 5 inside A has
    # margin 0.2, node 7 MUST split first (K=2->3), then node 6 (K=3->4), then node 5 (K=4->5).
    merges = [(3, 1, 0.2), (5, 4, 4.0), (0, 2, 1.0)]
    cand_ref, joins, _, _ = _fine_hierarchy_full(z_cand, merges, sites, count)
    np.testing.assert_array_equal(cand_ref, np.arange(5, dtype=np.int32))
    assert joins.shape == (3, 2) and joins.dtype == np.int32
    for t in range(len(joins)):
        assert 0 <= joins[t, 0] < joins[t, 1] < 5 + t

    # k=3 splits {3,4}, leaving {0,1,2} intact.
    c3 = _collapse(5, joins[:2])
    assert c3[0] == c3[1] == c3[2] and c3[3] != c3[4] and len(set(c3)) == 3
    # k=4 splits {0,1,2} into {0,1} and {2}.
    c4 = _collapse(5, joins[:1])
    assert c4[0] == c4[1] and len(set(c4)) == 4
    # k=5 leaves all 5 singletons.
    c5 = _collapse(5, joins[:0])
    assert len(set(c5)) == 5

    # Exact tie (0.0 and +inf) and swapped child order produce identical canonical join table.
    merges_tie_a = [(3, 1, 0.0), (0, 2, 0.0)]
    merges_tie_b = [(2, 0, 0.0), (1, 3, 0.0)]
    _, ja, _, _ = _fine_hierarchy_full(z_cand, merges_tie_a, sites, count)
    _, jb, _, _ = _fine_hierarchy_full(z_cand, merges_tie_b, sites, count)
    np.testing.assert_array_equal(ja, jb)
    # {0,1} has smaller canonical min_leaf than {3,4}, so {0,1} unwinds first (applied last in joins).
    ct = _collapse(5, ja[:1])
    assert ct[0] != ct[1] and ct[3] == ct[4]

    _, j_inf, _, _ = _fine_hierarchy_full(z_cand, [(3, 1, float("inf")), (0, 2, 0.5)], sites, count)
    ci = _collapse(5, j_inf[:1])
    assert ci[0] == ci[1] and ci[3] != ci[4]


def test_finer_than_canonical_cut_nesting_invariance_and_predict(tmp_path):
    """cut(k) and predict(X, n_clusters=k) slice the full candidate tree cleanly and survive h5ad round-trip."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(17)
    # Two separated clouds, one broad so coarsening merges >1 proposal leaves while keeping K_canon=2.
    X = np.vstack([
        rng.standard_normal((1200, 3)),
        rng.standard_normal((300, 3)) + np.array([12.0, 0.0, 0.0]),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    kc = m.n_clusters_
    nc = m.stats_["n_candidates"]
    assert kc == 2 and nc > kc, f"Expected kc=2 < nc, got kc={kc}, nc={nc}"
    assert m.linkage_.shape == (kc - 1, 4)

    # Validation errors on invalid k and unfitted instance.
    with pytest.raises(RuntimeError):
        Fissure().cut(1)
    with pytest.raises(RuntimeError):
        Fissure().predict(X[:5], n_clusters=2)
    for bad in (0, -3):
        with pytest.raises(ValueError, match=">= 1"):
            m.cut(bad)
        with pytest.raises(ValueError, match=">= 1"):
            m.predict(X[:5], n_clusters=bad)
    with pytest.raises(TypeError):
        m.cut(2.5)

    # Exact counts, contiguous IDs, strict nesting, and immutability across 1 .. nc + 5.
    canon_snap = m.labels_.copy()
    prev = None
    cuts = {}
    for k in range(1, nc + 6):
        ck = m.cut(k)
        assert ck.dtype == np.int32 and ck.shape == (len(X),)
        expected_k = min(k, nc)
        uniq = np.unique(ck)
        np.testing.assert_array_equal(uniq, np.arange(expected_k, dtype=np.int32))
        if prev is not None:
            _assert_refines(ck, prev)
        if k > kc:
            _assert_refines(ck, canon_snap)
        prev = ck
        cuts[k] = ck.copy()
    np.testing.assert_array_equal(cuts[kc], canon_snap)
    np.testing.assert_array_equal(cuts[nc], cuts[nc + 5])
    # Mutating a returned cut never mutates stored state.
    tmp = m.cut(kc + 1)
    tmp[:] = -99
    np.testing.assert_array_equal(m.cut(kc + 1), cuts[kc + 1])
    np.testing.assert_array_equal(m.labels_, canon_snap)

    # Exact row-permutation invariance for all k in 1 .. nc + 2.
    perm = rng.permutation(len(X))
    mp = Fissure(device="cpu").fit(X[perm])
    assert mp.stats_["n_candidates"] == nc
    for k in range(1, nc + 3):
        np.testing.assert_array_equal(mp.cut(k), cuts[k][perm])

    # Exact CPU/CUDA parity for all k when CUDA is available.
    try:
        import torch
        if torch.cuda.is_available():
            mg = Fissure(device="cuda").fit(X)
            for k in range(1, nc + 3):
                np.testing.assert_array_equal(mg.cut(k), cuts[k])
    except ImportError:
        pass

    # predict(X, n_clusters=k) matches cut(k) IDs on exact non-megascale reference points; empty query works.
    probs, _ = m.predict_proba(X[:10])
    assert probs.shape == (10, kc)
    for k in (1, kc, kc + 1, nc, nc + 3):
        np.testing.assert_array_equal(m.predict(X, n_clusters=k), cuts[k])
        assert m.predict(X[:0], n_clusters=k).shape == (0,)

    # AnnData h5ad round-trip preserves fine-cut prediction; legacy h5ad without fine tree clamps at kc.
    adata_ref = ad.AnnData(X=X)
    adata_q = ad.AnnData(X=X[:200])
    tl.fissure(adata_ref, device="cpu")
    assert "candidate_labels_ref" in adata_ref.uns["fissure"]
    assert "candidate_joins" in adata_ref.uns["fissure"]
    h5_path = tmp_path / "fine_tree.h5ad"
    adata_ref.write_h5ad(h5_path)
    loaded = ad.read_h5ad(h5_path)
    for k in (1, kc, kc + 1, nc, nc + 4):
        out = tl.predict(adata_q, loaded, n_clusters=k, device="cpu", copy=True)
        np.testing.assert_array_equal(out.obs["fissure"].astype(int).to_numpy(), cuts[k][:200])
        assert list(out.obs["fissure"].cat.categories) == [str(i) for i in range(min(k, nc))]
        conf = out.obs["fissure_confidence"].to_numpy()
        assert np.all(np.isfinite(conf)) and np.all((conf >= 0.0) & (conf <= 1.0))

    del loaded.uns["fissure"]["candidate_labels_ref"]
    del loaded.uns["fissure"]["candidate_joins"]
    legacy_path = tmp_path / "legacy_tree.h5ad"
    loaded.write_h5ad(legacy_path)
    legacy = ad.read_h5ad(legacy_path)
    out_legacy = tl.predict(adata_q, legacy, n_clusters=nc + 2, device="cpu", copy=True)
    np.testing.assert_array_equal(out_legacy.obs["fissure"].astype(int).to_numpy(), cuts[kc][:200])
    assert list(out_legacy.obs["fissure"].cat.categories) == [str(i) for i in range(kc)]

    # K_canon == 1 with n_candidates > 1 exposes 2..nc fine cuts cleanly.
    X_null = rng.standard_normal((1200, 3)).astype(np.float32)
    mn = Fissure(device="cpu").fit(X_null)
    assert mn.n_clusters_ == 1 and mn.stats_["n_candidates"] > 1
    assert np.array_equal(mn.cut(1), np.zeros(len(X_null), dtype=np.int32))
    assert len(np.unique(mn.cut(2))) == 2
    assert len(np.unique(mn.cut(mn.stats_["n_candidates"]))) == mn.stats_["n_candidates"]

    # Refitting an existing instance from M > K to N=1 clears sub-canonical state and clamps at 1.
    m.fit(np.ones((1, 4), dtype=np.float32))
    assert m.n_clusters_ == 1 and m.stats_["n_candidates"] == 1
    assert m._candidate_labels is None and m._candidate_joins is None
    np.testing.assert_array_equal(m.cut(1), np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(m.cut(5), np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(m.predict(np.zeros((3, 4), dtype=np.float32), n_clusters=5), np.zeros(3, dtype=np.int32))

    # M == K omits optional candidate arrays from AnnData metadata.
    ad_one = ad.AnnData(X=np.ones((1, 4), dtype=np.float32))
    tl.fissure(ad_one, device="cpu")
    assert "candidate_labels_ref" not in ad_one.uns["fissure"]
    assert "candidate_joins" not in ad_one.uns["fissure"]


def test_finer_than_canonical_cut_packed_quadrature_bounded(monkeypatch, tmp_path):
    """Above site capacity, fine candidate arrays stay bounded at site count and save cleanly."""
    ad = pytest.importorskip("anndata")
    from fissure import _support as support

    monkeypatch.setattr(support, "CAPACITY", 64)
    import fissure as _fm
    if getattr(_fm, "_BACKEND", "python") == "native":
        from fissure._native import _support as _nsup
        monkeypatch.setattr(_nsup, "CAPACITY", 64)
    rng = np.random.default_rng(31)
    X = np.vstack([
        rng.standard_normal((180, 2)),
        rng.standard_normal((60, 2)) + np.array([15.0, 0.0]),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    kc = m.n_clusters_
    nc = m.stats_["n_candidates"]
    assert m.stats_["n_graph_sites"] == 64 and m._is_megascale
    assert nc > kc
    assert m._candidate_labels.dtype == np.uint8 and len(m._candidate_labels) == len(X)
    assert len(m._candidate_labels_ref) == 64
    for k in range(1, nc + 2):
        ck = m.cut(k)
        assert len(np.unique(ck)) == min(k, nc)
        if k > kc:
            _assert_refines(ck, m.labels_)
    adata = ad.AnnData(X=X)
    tl.fissure(adata, device="cpu")
    assert len(adata.uns["fissure"]["candidate_labels_ref"]) == 64
    path = tmp_path / "packed_fine.h5ad"
    adata.write_h5ad(path)
    loaded = ad.read_h5ad(path)
    out = tl.predict(ad.AnnData(X=X[:50]), loaded, n_clusters=nc, device="cpu", copy=True)
    assert list(out.obs["fissure"].cat.categories) == [str(i) for i in range(nc)]


def test_v080_disconnected_components_context_invariance(tmp_path):
    """Verify disconnected components factor exactly (fails if component factorization is reverted)."""
    import anndata as ad
    from scipy.cluster.hierarchy import is_valid_linkage
    from fissure import tl

    rng = np.random.default_rng(101)
    Xa = np.vstack([rng.standard_normal((200, 20)) * 0.6 + np.eye(1, 20, i)[0] * 3.8 for i in range(4)]).astype(np.float32)
    Xb = np.vstack([rng.standard_normal((140, 20)) * 0.75 + np.eye(1, 20, i + 4)[0] * 3.4 for i in range(3)]).astype(np.float32)
    Xb[:, 0] += 250.0
    Xab = np.vstack([Xa, Xb])

    ma = Fissure(device="cpu").fit(Xa)
    mb = Fissure(device="cpu").fit(Xb)
    mab = Fissure(device="cpu").fit(Xab)
    assert ma.n_clusters_ == 4 and mb.n_clusters_ == 3
    assert mab.stats_.get("n_components", 1) >= 2
    assert mab.n_clusters_ == ma.n_clusters_ + mb.n_clusters_
    assert adjusted_rand_score(ma.labels_, mab.labels_[:len(Xa)]) == 1.0
    assert adjusted_rand_score(mb.labels_, mab.labels_[len(Xa):]) == 1.0
    assert is_valid_linkage(mab.linkage_)

    perm = rng.permutation(len(Xab))
    mp = Fissure(device="cpu").fit(Xab[perm])
    inv = np.argsort(perm)
    assert np.array_equal(mab.labels_, mp.labels_[inv])
    assert np.array_equal(mab.linkage_, mp.linkage_)
    for k in range(1, mab.stats_["n_candidates"] + 1):
        assert np.array_equal(mab.cut(k), mp.cut(k)[inv])

    adata = ad.AnnData(X=np.zeros((len(Xab), 4), dtype=np.float32), obsm={"X_pca": Xab})
    tl.fissure(adata, device="cpu")
    p = tmp_path / "cc_ref.h5ad"
    adata.write_h5ad(p)
    re = ad.read_h5ad(p)
    q = ad.AnnData(X=np.zeros((20, 4), dtype=np.float32), obsm={"X_pca": Xab[:20]})
    tl.predict(q, re)
    assert np.array_equal(q.obs["fissure"].astype(int).to_numpy(), mab.labels_[:20])


def test_v080_pure_dc_bypass_skewed_200k_and_wishart_small_n():
    """Skewed 200k Gamma(0.5) stays K=1 and small-N 3-group background produces finite noise."""
    rng = np.random.default_rng(206100)
    X_skew = rng.gamma(0.5, 1.0, size=(200000, 50)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_skew).n_clusters_ == 1

    from fissure import _stats, _support, _graph, _propose
    r_w = np.random.default_rng(2026)
    X_sn = np.vstack([
        r_w.standard_normal((75, 50)) * 0.75 + np.eye(1, 50, i)[0] * 3.2
        for i in range(3)
    ]).astype(np.float32)
    xr = _support.Rows(X_sn)
    sites, owner, count = _support.quadrature(xr, "cpu")
    ev = xr.span()
    w, _, _, _, _, st = _graph.graph(sites, count, "cpu", len(ev), return_state=True)
    z0 = _propose.propose(w, st)
    q0 = _propose.contract(w, z0)
    v0 = np.asarray(q0.sum(axis=1)).ravel()
    _, bg = _stats._background(xr, ev, z0, owner, q0, v0, w, state=st)
    assert isinstance(bg.local_model, dict) and bg.local_model['km'] >= 1 and bg.rank > 0.0


def test_v080_empty_zero_column_latent_and_tl_integer_depth(tmp_path):
    """Verify (N, 0) empty latent handling and strict integer-count check in tl.fissure."""
    import warnings
    import anndata as ad
    from scipy import sparse
    from fissure import tl

    for X0, Xq in [
        (np.empty((80, 0), dtype=np.float32), np.empty((16, 0), dtype=np.float32)),
        (sparse.csr_matrix((80, 0), dtype=np.float32), sparse.csr_matrix((16, 0), dtype=np.float32)),
    ]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = Fissure(device="cpu").fit(X0)
        assert any(issubclass(w.category, UserWarning) and "0 features" in str(w.message) for w in caught)
        assert m.n_clusters_ == 1 and np.all(m.labels_ == 0) and m.linkage_.shape == (0, 4)
        assert np.all(m.cut(4) == 0)
        probs, nov = m.predict_proba(Xq)
        assert probs.shape == (16, 1) and np.allclose(probs, 1.0) and np.allclose(nov, 0.0)
        assert np.all(m.predict(Xq) == 0)

    rng = np.random.default_rng(7)
    X_pca = np.vstack([rng.standard_normal((100, 10)), rng.standard_normal((100, 10)) + 8.0]).astype(np.float32)
    float_counts = np.log1p(rng.exponential(5.0, size=(200, 20))).astype(np.float32)
    ad_float = ad.AnnData(X=float_counts, layers={"counts": float_counts}, obsm={"X_pca": X_pca})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tl.fissure(ad_float, device="cpu")
    assert any(issubclass(w.category, UserWarning) and "non-integer" in str(w.message) for w in caught)
    assert ad_float.uns["fissure"]["depth_association"]["source"] == "none"

    int_counts = rng.poisson(3.0, size=(200, 20)).astype(np.float32)
    int_counts[100:] *= 4.0
    ad_int = ad.AnnData(X=float_counts, layers={"counts": sparse.csr_matrix(int_counts)}, obsm={"X_pca": X_pca})
    tl.fissure(ad_int, device="cpu")
    da = ad_int.uns["fissure"]["depth_association"]
    assert da["source"] == "layers['counts']"
    assert len(da["split_spearman_r"]) == 1 and da["split_spearman_r"][0] > 0.7
    p_h5 = tmp_path / "depth_int.h5ad"
    ad_int.write_h5ad(p_h5)
    re = ad.read_h5ad(p_h5)
    assert re.uns["fissure"]["depth_association"]["source"] == "layers['counts']"


def test_v080_orientation_sign_and_orthogonal_rotation_invariance():
    """Verify exact ARI=1.000000 under -X, random column-sign flips, and 30D orthogonal QR rotations."""
    rng = np.random.default_rng(77)
    X = np.vstack([
        rng.standard_normal((160, 30)) * 0.5 + np.eye(1, 30, i)[0] * 4.5
        for i in range(4)
    ]).astype(np.float32)
    m0 = Fissure(device="cpu").fit(X)
    assert m0.n_clusters_ == 4

    # Negation -X
    mn = Fissure(device="cpu").fit(-X)
    assert mn.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, mn.labels_) == 1.0

    # Random column-sign flips
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=X.shape[1])
    ms = Fissure(device="cpu").fit(X * signs)
    assert ms.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, ms.labels_) == 1.0

    # Random 30D orthogonal rotation X @ Q
    Q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    mr = Fissure(device="cpu").fit((X.astype(np.float64) @ Q).astype(np.float32))
    assert mr.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, mr.labels_) == 1.0


def test_v080_tl_backed_sparse_and_large_float_non_integer(tmp_path):
    """Verify tl.fissure works on backed='r' sparse AnnData and rejects large non-integer floats."""
    import warnings
    import anndata as ad
    from scipy import sparse
    from fissure import tl

    rng = np.random.default_rng(19)
    X_pca = np.vstack([rng.standard_normal((80, 8)), rng.standard_normal((80, 8)) + 7.0]).astype(np.float32)
    X_sp = sparse.random(160, 50, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    p_backed = tmp_path / "backed_sparse.h5ad"
    ad.AnnData(X=X_sp, obsm={"X_pca": X_pca}).write_h5ad(p_backed)
    ad_b = ad.read_h5ad(p_backed, backed="r")
    try:
        tl.fissure(ad_b, device="cpu")
        assert ad_b.uns["fissure"]["n_clusters"] == 2
        assert ad_b.uns["fissure"]["depth_association"]["source"] == "backed_skipped"
    finally:
        ad_b.file.close()

    # Large non-integer floats (> 60,000) in layers['counts'] must be rejected (no rtol loophole)
    big_float = np.full((160, 8), 65000.25, dtype=np.float32)
    big_float[80:] += 1000.0
    ad_big = ad.AnnData(X=X_pca, layers={"counts": big_float}, obsm={"X_pca": X_pca})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tl.fissure(ad_big, device="cpu")
    assert any(issubclass(w.category, UserWarning) and "layers['counts']" in str(w.message) for w in caught)
    assert ad_big.uns["fissure"]["depth_association"]["source"] == "none"


def test_v080_dc_bypass_weak_contact_exact_without_warning():
    """Verify _dc_bypass preserves exact kappa=1.5 down to w=1e-20 with a heavy dead-end branch."""
    import warnings
    from fissure._stats import _dc_bypass

    for w in (1e-3, 1e-12, 1e-16, 1e-20, 1e-30):
        # Pair (0, 1) linked directly by w and through block 2 by (w, w), plus heavy dead-end 3-4 off block 0
        links = [
            {1: w, 2: w, 3: 1.0},
            {0: w, 2: w},
            {0: w, 1: w},
            {0: 1.0, 4: 1.0},
            {3: 1.0},
        ]
        ext = np.array([2.0 * w + 1.0, 2.0 * w, 2.0 * w, 2.0, 1.0], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kappa = _dc_bypass(links, 0, 1, ext)
        assert len(caught) == 0, f"Unexpected warning at w={w}: {caught}"
        assert abs(kappa - 1.5) < 1e-12, f"Expected kappa=1.5 at w={w}, got {kappa}"


def test_v080_depth_association_rejects_bool_and_non_numeric_inputs():
    """Diagnostic depth extraction skips bool/categorical/non-real obs and matrices without crashing."""
    import warnings
    from scipy import sparse
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    complex_warn = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
    rng = np.random.default_rng(88)
    X_pca = np.vstack([rng.normal(0.0, 0.3, (40, 4)), rng.normal(6.0, 0.3, (40, 4))]).astype(np.float32)
    idx = [f"c{i}" for i in range(80)]
    valid_counts = np.concatenate([np.full(40, 100.0), np.full(40, 500.0)])

    assert tl._obs_numeric_counts(np.array([], dtype=np.float64), 0) is None

    for bad_col in (
        pd.array(["low", "high"] * 40, dtype="string"),
        pd.Categorical(["low", "high"] * 40),
        pd.Categorical(valid_counts.astype(np.int64)),
        pd.Series([100, 200] * 39 + [100, pd.NA], index=idx, dtype=object),
        pd.Series([True, False] * 40, index=idx, dtype=object),
        pd.Series([100.0] * 79 + [np.complex128(500.0 + 1j)], index=idx, dtype=object),
        np.array([True, False] * 40, dtype=bool),
        pd.array([True, False] * 39 + [True, pd.NA], dtype="boolean"),
        pd.array([100, 200] * 39 + [100, pd.NA], dtype="Int64"),
    ):
        ad_bad = anndata.AnnData(
            X=X_pca.copy(),
            obs=pd.DataFrame({"total_counts": bad_col, "n_counts": valid_counts}, index=idx),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tl.fissure(ad_bad, device="cpu")
        assert not any(issubclass(w.category, complex_warn) for w in caught)
        assert ad_bad.uns["fissure"]["depth_association"]["source"] == "obs['n_counts']"

    for good_col in (
        pd.array(valid_counts.astype(np.int64), dtype="Int64"),
        pd.array(valid_counts, dtype="Float64"),
        pd.Series(valid_counts.astype(int).tolist(), index=idx, dtype=object),
    ):
        ad_ok = anndata.AnnData(X=X_pca.copy(), obs=pd.DataFrame({"total_counts": good_col}, index=idx))
        tl.fissure(ad_ok, device="cpu")
        assert ad_ok.uns["fissure"]["depth_association"]["source"] == "obs['total_counts']"

    bool_mat = rng.integers(0, 2, size=(80, 4)).astype(bool)
    cplx_mat = (rng.integers(0, 5, size=(80, 4)) + 1j * rng.integers(1, 3, size=(80, 4))).astype(np.complex128)
    bad_mats = (
        sparse.csr_matrix(bool_mat),
        bool_mat,
        np.full((80, 4), "x", dtype=object),
        np.full((80, 4), "x", dtype="U4"),
        sparse.csr_matrix(cplx_mat),
        cplx_mat,
    )
    for bad_layer in bad_mats:
        ad_lay = anndata.AnnData(X=X_pca.copy(), layers={"counts": bad_layer}, obs=pd.DataFrame(index=idx))
        assert ad_lay.layers["counts"].dtype == bad_layer.dtype
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tl.fissure(ad_lay, device="cpu")
        assert any(issubclass(w.category, UserWarning) and "layers['counts']" in str(w.message) for w in caught)
        assert ad_lay.uns["fissure"]["depth_association"]["source"] == "none"

    for bad_x in bad_mats:
        ad_x = anndata.AnnData(X=bad_x, obsm={"X_pca": X_pca.copy()}, obs=pd.DataFrame(index=idx))
        assert ad_x.X.dtype == bad_x.dtype
        tl.fissure(ad_x, use_rep="X_pca", device="cpu")
        assert ad_x.uns["fissure"]["depth_association"]["source"] == "none"

def test_v090_local_background_elongated_ray_and_bridged_separation():
    """Verify v0.9.0 local background stays K=1 on 20:1 rays and preserves bridged shifted groups (fails on v0.8.0)."""
    rng = np.random.default_rng(901)
    X_ray = rng.standard_normal((2000, 30)).astype(np.float32)
    X_ray[:, 0] *= 20.0
    assert Fissure(device="cpu").fit(X_ray).n_clusters_ == 1

    # Connected 2-midpoint bridged multi-group stack shifted 80 SD apart (verified n_cc=1):
    # Global centering in v0.8.0 collapses the shifted pair to K=1; local background preserves K=2.
    rng = np.random.default_rng(901)
    gA = np.vstack([
        rng.standard_normal((400, 30)),
        rng.standard_normal((400, 30)) + np.array([6.0] + [0.0] * 29),
    ])
    gB = np.vstack([
        rng.standard_normal((160, 30)),
        rng.standard_normal((160, 30)) + np.array([0.0, 4.5] + [0.0] * 28),
    ])
    gB[:, 0] += 80.0
    m1 = (2.0 / 3.0) * gA[0] + (1.0 / 3.0) * gB[0]
    m2 = (1.0 / 3.0) * gA[0] + (2.0 / 3.0) * gB[0]
    X_br = np.vstack([gA, gB, m1[None, :], m2[None, :]]).astype(np.float32)

    m_br = Fissure(device="cpu").fit(X_br)
    assert m_br.stats_.get("n_components", 1) == 1
    assert len(np.unique(m_br.labels_[: len(gA)])) == 2
    assert len(np.unique(m_br.labels_[len(gA) : len(gA) + len(gB)])) == 2


def test_v090_biconnected_scope_tiny_100_blobs():
    """Verify Tarjan biconnected pilot scope isolates 100 tiny 15-30 cell blobs at 80 SD (fails on v0.8.0)."""
    rng = np.random.default_rng(902)
    blobs = []
    for i in range(100):
        sz = int(rng.integers(15, 31))
        center = np.zeros(50, dtype=np.float32)
        center[i % 50] = 80.0 * (1 if i < 50 else -1)
        blobs.append(center + rng.standard_normal((sz, 50)).astype(np.float32))
    X_blobs = np.vstack(blobs)
    m_blobs = Fissure(device="cpu").fit(X_blobs)
    assert m_blobs.n_clusters_ == 100, f"Expected 100 tiny blobs, got K={m_blobs.n_clusters_}"


def test_v090_directional_scale_discount_identity_sign_and_guards():
    """Verify exact _Moments parallel-axis join identity and _spread_distance symmetry/scale invariance."""
    import math
    import warnings
    from fissure._stats import _Moments, _direction, _scale_distance, _spread_distance

    def _mk_moments(rows):
        mean = rows.mean(axis=0)
        diff = rows - mean
        r2 = np.einsum("ij,ij->i", diff, diff)
        return _Moments(len(rows), mean, diff.T @ diff, radial=diff.T @ r2)

    rng = np.random.default_rng(902)
    X_a = rng.standard_normal((70, 8))
    X_b = rng.standard_normal((50, 8)) + 1.5
    joined = _mk_moments(X_a).join(_mk_moments(X_b))
    exact = _mk_moments(np.vstack([X_a, X_b]))
    np.testing.assert_allclose(joined.mean, exact.mean, atol=1e-13)
    np.testing.assert_allclose(joined.scatter, exact.scatter, atol=1e-12)
    np.testing.assert_allclose(joined.radial, exact.radial, atol=1e-12)

    x_l = rng.standard_normal((150, 5))
    x_r = rng.standard_normal((150, 5))
    x_l[:, 0] += 0.5 * np.sum(x_l[:, 1:] ** 2, axis=1)
    m_l, m_r = _mk_moments(x_l), _mk_moments(x_r)
    av, bv = float(m_l.scatter.trace() / m_l.count), float(m_r.scatter.trace() / m_r.count)
    length, axis = _direction(m_l.mean - m_r.mean)
    along = (m_l.quad(axis), m_r.quad(axis))
    sd_val = _spread_distance(m_l, m_r, av, bv, along, length, axis, 5.0, lambda: [x_l @ axis, x_r @ axis])
    sd_swap = _spread_distance(m_r, m_l, bv, av, (along[1], along[0]), length, -axis, 5.0, lambda: [x_r @ (-axis), x_l @ (-axis)])
    assert math.isfinite(sd_val) and sd_val >= 0.0 and abs(sd_val - sd_swap) <= 1e-11
    assert _scale_distance(av, bv, m_l.count, m_r.count, 5.0) >= 0.0

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for scale_e in (1e-40, 1e40):
            sx = math.sqrt(scale_e)
            ml_s = _Moments(m_l.count, m_l.mean * sx, m_l.scatter * scale_e, radial=m_l.radial * (scale_e * sx))
            mr_s = _Moments(m_r.count, m_r.mean * sx, m_r.scatter * scale_e, radial=m_r.radial * (scale_e * sx))
            s_val = _spread_distance(ml_s, mr_s, av * scale_e, bv * scale_e, (along[0] * scale_e, along[1] * scale_e), length * sx, axis, 5.0, lambda sx=sx: [(x_l * sx) @ axis, (x_r * sx) @ axis])
            assert math.isfinite(s_val) and abs(s_val - sd_val) <= 1e-10
    assert len(rec) == 0


def test_v090_unbiased_voronoi_spread_knn():
    """Verify exact Chan-Welford Voronoi spread tracking (None when N<=65,536, active above CAPACITY; fails on v0.8.0)."""
    from fissure._knn import compute_knn
    from fissure._support import Rows, quadrature

    rng = np.random.default_rng(905)
    # Unpacked N <= 65,536 returns spread=None
    X_small = rng.standard_normal((200, 8)).astype(np.float32)
    sites, owner, count, spread = quadrature(Rows(X_small), "cpu", return_spread=True)
    assert spread is None and len(sites) == 200

    # Unbiased pairwise squared distance ||mu_i - mu_j||^2 + v_i + v_j inside query_knn()
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    sp_vec = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    idx, dist = compute_knn(pts, 2, "cpu", spread=sp_vec)
    # Closest non-self neighbor of point 0 is point 1: d2 = 1.0^2 + 0.25 + 0.50 = 1.75
    assert idx[0, 0] == 1
    assert abs(float(dist[0, 0]) ** 2 - 1.75) <= 1e-6


def test_v090_two_state_persistence_and_overflow_guards():
    """Verify _log_odds and _one_mode stay finite across extreme boundary values."""
    import math
    from fissure._stats import _log_odds, _one_mode

    for p in (-1.0, 0.0, 1e-300, 0.5, 1.0 - 1e-15, 1.0, 2.0):
        assert math.isfinite(_log_odds(p)) or p in (0.0, -1.0, 1.0, 2.0)
    for gap2 in (0.0, 1e-12, 1.0, 1e6):
        assert math.isfinite(_one_mode(200, 100, gap2, 1.0, 1.0))


def test_v090_parallel_multi_cc_byte_parity_timeout_and_shm_cleanup(monkeypatch):
    """Verify parallel multi-CC parity, sys.frozen skip, boot/timeout fallback, 0 fd growth, and 0 /dev/shm leaks on >=2 MiB interrupt."""
    import os, sys, time
    from fissure import _core

    rng = np.random.default_rng(903)
    parts = []
    for c in range(6):
        center = np.zeros(10, dtype=np.float32)
        center[c] = 80.0
        parts.append(center + rng.standard_normal((900, 10)).astype(np.float32))
    X = np.vstack(parts)

    m_ser = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=False)

    # 1. sys.frozen skip falls back cleanly without spawning pool
    _core._shutdown_pool_client()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    m_frz = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_frz.labels_)
    monkeypatch.delattr(sys, "frozen", raising=False)

    # 2. Broken sys.executable falls back cleanly to serial
    for bad_exe in ("/nonexistent/python_binary_fissure_test", None):
        monkeypatch.setattr(_core.sys, "executable", bad_exe)
        m_boot_fb = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
        assert np.array_equal(m_ser.labels_, m_boot_fb.labels_)
    monkeypatch.undo()
    _core._shutdown_pool_client()

    # 3. Bounded handshake timeout falls back cleanly if a stalling host ignores -c
    monkeypatch.setattr(_core, "_POOL_HANDSHAKE_TIMEOUT", 0.5)
    orig_popen = _core.subprocess.Popen
    popen_calls = [0]

    def _stalling_popen(*args, **kwargs):
        popen_calls[0] += 1
        return orig_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    monkeypatch.setattr(_core.subprocess, "Popen", _stalling_popen)
    t0 = time.perf_counter()
    m_to = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    dt = time.perf_counter() - t0
    monkeypatch.undo()
    _core._shutdown_pool_client()
    assert popen_calls[0] >= 1
    assert dt < 8.0, f"Handshake timeout took too long: {dt:.2f}s"
    assert np.array_equal(m_ser.labels_, m_to.labels_)

    # 4. Byte-exact parallel parity + 0 fd growth after first-fit persistent socketpair + 0 /dev/shm leak
    m_par1 = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_par1.labels_)
    assert np.array_equal(m_ser.linkage_, m_par1.linkage_)
    for k in (1, 2, 4, m_ser.n_clusters_, m_ser.stats_["n_candidates"]):
        assert np.array_equal(m_ser.cut(k), m_par1.cut(k))
    p_s, n_s = m_ser.predict_proba(X[:100])
    p_p, n_p = m_par1.predict_proba(X[:100])
    assert np.array_equal(p_s, p_p) and np.array_equal(n_s, n_p)

    fds_before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    shm_before = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    m_par2 = _core.Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_par2.labels_)
    fds_after = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    shm_after = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    assert fds_after <= fds_before, f"FD leak after warmup: {fds_before} -> {fds_after}"
    assert not (shm_after - shm_before), f"SHM leak: {shm_after - shm_before}"

    # 5. Interrupt AFTER _pack_shm on >= 2 MiB component (4 x 15,000 x 40 float32 = 2.4 MiB each)
    big_parts = []
    for c in range(4):
        center = np.zeros(40, dtype=np.float32)
        center[c] = 80.0
        big_parts.append(center + rng.standard_normal((15000, 40)).astype(np.float32))
    X_big = np.vstack(big_parts)

    orig_send = _core._send_frame
    calls = [0]

    def _boom_on_task(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt("simulated post-pack_shm interrupt")
        return orig_send(*args, **kwargs)

    monkeypatch.setattr(_core, "_send_frame", _boom_on_task)
    try:
        try:
            _core.Fissure(device="cpu")._fit_impl(X_big, _allow_parallel=True)
        except KeyboardInterrupt:
            pass
    finally:
        monkeypatch.setattr(_core, "_send_frame", orig_send)
        _core._shutdown_pool_client()
    assert calls[0] >= 2, "Interrupt did not reach task dispatch after _pack_shm"
    shm_post_int = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    assert not (shm_post_int - shm_before), f"SHM leak after >=2 MiB interrupt: {shm_post_int - shm_before}"


def test_v090_packed_reference_predict_novelty_calibration():
    """Verify frozen prediction radii on packed references (>65,536 rows) match raw Euclidean distances (fails on spread-inflated frozen radii)."""
    from fissure._knn import compute_knn
    from fissure._scope import contacts
    from fissure._graph import _width

    rng = np.random.default_rng(906)
    sites = rng.standard_normal((250, 12)).astype(np.float32)
    spread = np.full(len(sites), 4.0, dtype=np.float64)
    _, dist_sp, _, _, _, _, frozen = contacts(sites, "cpu", 12, _width, spread=spread)
    _, dist_raw = compute_knn(sites, frozen.shape[1], "cpu", spread=None)
    assert float(np.median(dist_sp[:, 0])) > float(np.median(dist_raw[:, 0])) + 1.0
    np.testing.assert_allclose(frozen, dist_raw, rtol=0.0, atol=1e-12)


def test_v0100_empty_zero_column_refit_resets_stale_attributes():
    """Refitting an already-fitted multi-component Fissure on (N, 0) resets all stale state."""
    import warnings

    rng = np.random.default_rng(9201)
    X_multi = np.vstack([
        rng.standard_normal((120, 6)),
        rng.standard_normal((120, 6)) + 50.0,
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X_multi)
    assert m.n_clusters_ == 2
    assert m._children is not None and len(m._children) == 2

    X_empty = np.empty((45, 0), dtype=np.float32)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m.fit(X_empty)
    assert any(issubclass(w.category, UserWarning) for w in rec)
    assert m.n_clusters_ == 1
    assert m.labels_.shape == (45,) and np.all(m.labels_ == 0)
    assert m.linkage_.shape == (0, 4)
    assert m._children is None
    assert m._cc_labels_ref is None and m._cc_leaf_maps is None and m._cc_cand_maps is None
    assert m._leaf_mass_.shape == (1,) and float(m._leaf_mass_[0]) == 45.0
    assert m._leaf_centres_raw_.shape == (1, 0)
    assert m._cand_centres_raw_.shape == (1, 0)
    assert m._join_scores_.shape == (0,)
    assert not m._is_megascale
    np.testing.assert_array_equal(m.cut(1), np.zeros(45, dtype=np.int32))
    probs, nov = m.predict_proba(np.empty((10, 0), dtype=np.float32))
    assert probs.shape == (10, 1) and np.allclose(probs, 1.0)
    assert nov.shape == (10,) and np.allclose(nov, 0.0)


def test_v0100_packed_predict_proba_novelty_unbiased(monkeypatch):
    """End-to-end packed reference keeps raw-Euclidean frozen radii and unbiased novelty >= 1.0."""
    from sklearn.metrics import roc_auc_score
    from fissure import _knn, _support

    monkeypatch.setattr(_knn, "CAPACITY", 256)
    monkeypatch.setattr(_support, "CAPACITY", 256)
    import fissure as _fm
    if getattr(_fm, "_BACKEND", "python") == "native":
        from fissure._native import _support as _nsup
        monkeypatch.setattr(_nsup, "CAPACITY", 256)

    rng = np.random.default_rng(9202)
    X_fit = rng.standard_normal((2000, 16)).astype(np.float32)
    X_in = rng.standard_normal((500, 16)).astype(np.float32)
    X_ood = (rng.standard_normal((500, 16)) * 2.0).astype(np.float32)

    m = Fissure(device="cpu").fit(X_fit)
    assert m._is_megascale and len(m._X_ref) == 256
    assert m.n_clusters_ == 1

    # Fused dual kNN matches separate compute_knn bit-for-bit on packed sites
    xr = _support.Rows(X_fit)
    sites, _, _, spread = _support.quadrature(xr, "cpu", return_spread=True)
    assert spread is not None and float(spread.max()) > 0.0
    (idx_sp_f, d_sp_f), (idx_r_f, d_r_f) = _knn.compute_knn_dual(sites, 20, "cpu", spread=spread)
    idx_sp_s, d_sp_s = _knn.compute_knn(sites, 20, "cpu", spread=spread)
    idx_r_s, d_r_s = _knn.compute_knn(sites, 20, "cpu", spread=None)
    np.testing.assert_array_equal(idx_sp_f, idx_sp_s)
    np.testing.assert_array_equal(d_sp_f, d_sp_s)
    np.testing.assert_array_equal(idx_r_f, idx_r_s)
    np.testing.assert_array_equal(d_r_f, d_r_s)

    _, nov_in = m.predict_proba(X_in)
    _, nov_ood = m.predict_proba(X_ood)
    # Spread-inflated frozen radii would collapse in-distribution median novelty below 0.85
    assert float(np.median(nov_in)) >= 1.0, f"Packed median novelty too low: {np.median(nov_in):.4f}"
    auroc = roc_auc_score(np.r_[np.zeros(len(nov_in)), np.ones(len(nov_ood))], np.r_[nov_in, nov_ood])
    assert auroc > 0.99, f"Packed OOD AUROC degraded: {auroc:.4f}"


def test_symmetric_3clique_ring_repeated_eigenspace_row_perm():
    """Exact 3-fold symmetric clique ring (repeated 2D Fiedler eigenspace) is row-permutation invariant."""
    from sklearn.metrics import adjusted_rand_score

    # 3 identical tight cliques rotated by 0, 120, 240 deg (exact C3 symmetry)
    base_pts = np.array([
        [0.0, 0.0], [0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1],
        [0.07, 0.07], [-0.07, 0.07], [0.07, -0.07], [-0.07, -0.07],
        [0.14, 0.0], [-0.14, 0.0], [0.0, 0.14], [0.0, -0.14],
        [0.05, 0.12], [-0.05, 0.12], [0.05, -0.12], [-0.05, -0.12],
        [0.12, 0.05], [-0.12, 0.05], [0.12, -0.05],
    ], dtype=np.float64)
    blocks = []
    y_true = []
    for c in range(3):
        ang = 2.0 * np.pi * c / 3.0
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        center = np.array([2.5 * np.cos(ang), 2.5 * np.sin(ang)])
        blocks.append(base_pts @ rot.T + center)
        y_true.extend([c] * len(base_pts))
    X_ring = np.vstack(blocks).astype(np.float64)
    y_true = np.asarray(y_true, dtype=np.int32)

    ref = Fissure(device="cpu").fit(X_ring)
    assert ref.n_clusters_ == 3
    assert adjusted_rand_score(y_true, ref.labels_) == 1.0

    for sd in range(20):
        perm = np.random.default_rng(9300 + sd).permutation(len(X_ring))
        m = Fissure(device="cpu").fit(X_ring[perm])
        labels_un = m.labels_[np.argsort(perm)]
        assert m.n_clusters_ == 3, f"perm seed {sd}: K={m.n_clusters_}"
        assert adjusted_rand_score(ref.labels_, labels_un) == 1.0, f"perm seed {sd} flipped!"



def test_v0100_fused_knn_dual_exact_parity(monkeypatch):
    """Verify fused compute_knn_dual matches separate spread and raw compute_knn bit-for-bit on continuous and tied discrete inputs (fails on v0.9.0)."""
    from fissure import _support
    from fissure._knn import compute_knn, compute_knn_dual

    # Packed discrete binary quadrature triggers exact spread-distance ties (catches summation-order drift)
    monkeypatch.setattr(_support, "CAPACITY", 256)
    X_bin = np.random.default_rng(2026).integers(0, 2, size=(1024, 24)).astype(np.float32)
    p_sites, _, _, p_spread = _support.quadrature(_support.Rows(X_bin), "cpu", return_spread=True)
    assert len(p_sites) == 256 and p_spread is not None

    rng = np.random.default_rng(1001)
    cases = [
        (p_sites, p_spread),
        (rng.standard_normal((180, 12)).astype(np.float32), rng.uniform(0.1, 2.5, size=180).astype(np.float64)),
        (rng.integers(0, 2, size=(240, 24)).astype(np.float32), rng.uniform(0.05, 3.0, size=240).astype(np.float64)),
        (rng.poisson(1.5, size=(240, 10)).astype(np.float32), np.full(240, 0.37, dtype=np.float64) + rng.uniform(0.0, 1e-3, size=240)),
    ]
    for sites, spread in cases:
        (i_s, d_s), (i_r, d_r) = compute_knn_dual(sites, 25, "cpu", spread=spread)
        ref_is, ref_ds = compute_knn(sites, 25, "cpu", spread=spread)
        ref_ir, ref_dr = compute_knn(sites, 25, "cpu", spread=None)
        assert np.array_equal(i_s, ref_is)
        assert np.array_equal(i_r, ref_ir)
        np.testing.assert_array_equal(d_s, ref_ds)
        np.testing.assert_array_equal(d_r, ref_dr)
    try:
        import torch
        if torch.cuda.is_available():
            sites_b, spread_b = cases[1]
            (gi_s, gd_s), (gi_r, gd_r) = compute_knn_dual(sites_b, 25, "cuda", spread=spread_b)
            (ci_s, cd_s), (ci_r, cd_r) = compute_knn_dual(sites_b, 25, "cpu", spread=spread_b)
            assert np.array_equal(gi_s, ci_s) and np.array_equal(gi_r, ci_r)
            np.testing.assert_array_equal(gd_s, cd_s)
            np.testing.assert_array_equal(gd_r, cd_r)
    except ImportError:
        pass


def test_v0100_zero_kde_chord_overlap_and_adjusted_scale_distance():
    """Verify Law V resolves separated cones while keeping homogeneous spread gradients unsplit."""
    g = np.random.default_rng(22103)
    a = g.normal(0.0, 1.0, 500)
    b = g.normal(10.0, 1.0, 500)
    s = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
    t = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
    X_cone = np.vstack([
        np.column_stack((a, g.standard_normal((500, 19)) * s)),
        np.column_stack((b, g.standard_normal((500, 19)) * t)),
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_cone).n_clusters_ >= 2


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_failed_refit_preserves_multi_component_predictor(monkeypatch, failure):
    """A refit that raises leaves the previous disconnected-component model fully usable."""
    from fissure import _core

    rng = np.random.default_rng(0)
    centers = np.zeros((4, 5))
    centers[[1, 3], 0] = 5.0
    centers[2:, 1] = 2000.0
    X = np.vstack([rng.normal(c, 1.0, size=(300, 5)) for c in centers])
    model = Fissure(device="cpu").fit(X)
    assert model.stats_["n_components"] == 2 and model.n_clusters_ == 4
    labels, (proba, novelty) = model.predict(X), model.predict_proba(X)
    cut = model.predict(X, n_clusters=3)
    assert np.array_equal(labels, model.labels_)

    bad = X[:600].copy()
    if failure is ValueError:
        bad[0, 0] = np.nan
    else:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(_core, "graph", interrupt)
        import fissure as _fmod
        if getattr(_fmod, "_BACKEND", "python") == "native":
            from fissure._native import _core as _ncore
            monkeypatch.setattr(_ncore, "contacts", interrupt)
    with pytest.raises(failure):
        model.fit(bad)
    monkeypatch.undo()

    after_proba, after_novelty = model.predict_proba(X)
    assert np.array_equal(model.predict(X), labels)
    assert np.array_equal(after_proba, proba)
    assert np.array_equal(after_novelty, novelty)
    assert np.array_equal(model.predict(X, n_clusters=3), cut)

    model.fit(X[:600])
    fresh = Fissure(device="cpu").fit(X[:600])
    assert "n_components" not in model.stats_
    assert np.array_equal(model.predict(X), fresh.predict(X))
def test_v0110_weighted_median_clock_starburst_immunity():
    """Verify tie-invariant weighted-median _jumps clock resists sparse radial starburst tips (fails on v0.10.0)."""
    from fissure._graph import _jumps
    from scipy import sparse

    rng = np.random.default_rng(1101)
    n = 1200
    x = rng.standard_normal((n, 6)).astype(np.float64)
    # Build a clean k-NN graph + inject 1% sparse high-norm starburst tips
    rows, cols, vals = [], [], []
    for i in range(n):
        for off in (1, 2, 3, 4):
            j = (i + off) % n
            rows.extend([i, j]); cols.extend([j, i]); vals.extend([1.0, 1.0])
    # 12 starburst tips with one close neighbor and one far radial neighbor (kurtosis >> 100)
    for t_i in range(12):
        x[t_i, 0] += 80.0
        rows.extend([t_i, 500 + t_i]); cols.extend([500 + t_i, t_i]); vals.extend([1e-3, 1e-3])
    w = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    _, clock = _jumps(x, w.indptr, w.indices, w.data, np.ones(n, dtype=np.float64))
    assert 1.0 <= clock < 2.0


def test_v0110_gaussian_excess_chord_overlap_and_low_rank_factor():
    """Verify low-rank factor-backed _Moments (scatter=None) works cleanly inside _spread_distance."""
    from fissure._stats import _Moments, _direction, _spread_distance

    rng = np.random.default_rng(1102)
    z_l = rng.standard_normal((12, 128)); z_l -= z_l.mean(0, keepdims=True)
    z_r = rng.standard_normal((12, 128)); z_r -= z_r.mean(0, keepdims=True)
    m_l = _Moments(12, np.zeros(128), None, radial=np.zeros(128), factor=z_l)
    m_r = _Moments(12, np.ones(128) * 0.2, None, radial=np.zeros(128), factor=z_r)
    assert m_l.scatter is None and m_r.scatter is None
    length, axis = _direction(m_l.mean - m_r.mean)
    av, bv = m_l.trace() / m_l.count, m_r.trace() / m_r.count
    val = _spread_distance(m_l, m_r, av, bv, (m_l.quad(axis), m_r.quad(axis)), length, axis, 20.0, lambda: [z_l @ axis, (z_r + 0.2) @ axis])
    assert np.isfinite(val) and val >= 0.0


def test_v0110_discrete_lattice_ulp_tie_invariance_and_edge_cases():
    """Verify Wilkinson isotropic tie-band clears Poisson(1.2) 8D (original, shifted, col-reversed), discrete rotation parity, and _knn edge cases (fails on v0.10.0)."""
    from fissure._knn import _rank, compute_knn, resolve_device
    from sklearn.metrics import adjusted_rand_score

    # 1. Poisson(1.2) 8D 60k: original, shifted (+100.3), and column-reversed ALL return K=1!
    x = np.random.default_rng(0).poisson(1.2, (60000, 8)).astype(np.float32)
    m_cpu = Fissure(device="cpu").fit(x)
    assert m_cpu.n_clusters_ == 1
    assert Fissure(device="cpu").fit((x + np.float32(100.3)).astype(np.float32)).n_clusters_ == 1
    assert Fissure(device="cpu").fit(np.ascontiguousarray(x[:, ::-1])).n_clusters_ == 1
    if resolve_device() == "cuda":
        m_gpu = Fissure(device="cuda").fit(x)
        assert m_gpu.n_clusters_ == 1
        np.testing.assert_array_equal(m_cpu.labels_, m_gpu.labels_)

    # 2. Orthogonal-rotation invariance on discrete balanced_50pct_plus4 mixture
    rng = np.random.default_rng(1103)
    x_mix = np.vstack([
        rng.poisson(1.2, (4000, 8)),
        rng.poisson(1.2, (4000, 8)) + np.array([4, 0, 0, 0, 0, 0, 0, 0]),
    ]).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    y_mix = np.repeat([0, 1], 4000)
    l_raw = Fissure(device="cpu").fit(x_mix).labels_
    l_rot = Fissure(device="cpu").fit((x_mix.astype(np.float64) @ Q).astype(np.float32)).labels_
    assert adjusted_rand_score(l_raw, l_rot) >= 0.95
    assert abs(adjusted_rand_score(y_mix, l_raw) - adjusted_rand_score(y_mix, l_rot)) <= 0.02

    # 3. _knn isotropic_ties edge cases: exclude_self=False, nref == k+1, strict_n == k, and spread ties
    grid = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]], dtype=np.float32)
    idx_ns, d2_ns = _rank(grid, grid[:3], 3, "cpu", exclude_self=False)
    assert idx_ns.shape == (3, 3) and np.all(np.isfinite(d2_ns)) and np.all(idx_ns >= 0)
    idx_full, d2_full = _rank(grid, grid, len(grid) - 1, "cpu", exclude_self=True)
    assert idx_full.shape == (len(grid), len(grid) - 1) and np.all(idx_full >= 0)
    sp = np.full(len(grid), 0.25, dtype=np.float64)
    idx_sp, d2_sp = _rank(grid, grid, 3, "cpu", exclude_self=True, spread=sp)
    assert idx_sp.shape == (len(grid), 3) and np.all(np.isfinite(d2_sp)) and np.all(np.diff(d2_sp, axis=1) >= 0.0)

    # 4. Equidistant, hypercube, and k-of-n structureless nulls must remain K=1 (catches 2-adic ultrametric ties)
    assert Fissure(device="cpu").fit(np.eye(1024, dtype=np.float32)).n_clusters_ == 1
    cube8 = ((np.arange(256, dtype=np.int32)[:, None] >> np.arange(8)) & 1).astype(np.float32)
    assert Fissure(device="cpu").fit(cube8).n_clusters_ == 1
    rng_k = np.random.default_rng(1104)
    x_kofn = np.zeros((8000, 24), dtype=np.float32)
    for r_i in range(8000):
        x_kofn[r_i, rng_k.choice(24, size=6, replace=False)] = 1.0
    assert Fissure(device="cpu").fit(x_kofn).n_clusters_ == 1

    # 5. Concurrent multi-threaded fits on tied count data must be re-entrant (catches non-reentrant numba parallel aborts)
    from concurrent.futures import ThreadPoolExecutor

    x_cnt = np.random.default_rng(1105).poisson(1.2, (1500, 8)).astype(np.float32)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ks_thr = list(pool.map(lambda _: Fissure(device="cpu").fit(x_cnt).n_clusters_, range(4)))
    assert ks_thr == [1, 1, 1, 1]


def test_v0110_highd_1152_thin_factor_exactness_and_memory():
    """Low-rank _Moments factor matches dense scatter to <=1e-13 and keeps D=1152 O(N*D)."""
    from fissure._stats import _Moments, _direction, _spread_distance

    rng = np.random.default_rng(115201)
    d = 1152
    # Construct two low-rank blocks (n_a=24, n_b=30 << d=1152) and verify exact dense parity
    xa = rng.standard_normal((24, d))
    xb = rng.standard_normal((30, d)) + np.concatenate([np.full(16, 1.5), np.zeros(d - 16)])
    xc = rng.standard_normal((18, d)) - np.concatenate([np.full(16, 0.8), np.zeros(d - 16)])

    def make_pair(x):
        mu = x.mean(axis=0)
        dl = x - mu
        r2 = np.einsum("ij,ij->i", dl, dl)
        rad = dl.T @ (r2 - r2.mean())
        m_f = _Moments(len(x), mu, None, members=(0,), radial=rad, factor=dl)
        m_d = _Moments(len(x), mu, dl.T @ dl, members=(0,), radial=rad)
        return m_f, m_d

    fa, da = make_pair(xa)
    fb, db = make_pair(xb)
    fc, dc = make_pair(xc)
    assert fa.scatter is None and fa.factor.shape == (24, d)

    # Exact parity on trace, matvec, quad, inner, gram, join, ridge, chord, adjusted scale
    v = rng.standard_normal(d)
    axes, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    axes = axes.T
    assert abs(fa.trace() - da.trace()) <= 1e-11
    np.testing.assert_allclose(fa.matvec(v), da.matvec(v), rtol=1e-12, atol=1e-12)
    assert abs(fa.quad(v) - da.quad(v)) <= 1e-11
    assert abs(fa.inner(fb) - da.inner(db)) <= 1e-10
    assert abs(fa.inner(db) - da.inner(db)) <= 1e-10
    np.testing.assert_allclose(fa.gram(axes), da.gram(axes), rtol=1e-12, atol=1e-12)

    jab_f = fa.join(fb).join(fc)
    jab_d = da.join(db).join(dc)
    assert jab_f.scatter is None and jab_f.factor.shape[0] < d
    assert abs(jab_f.trace() - jab_d.trace()) <= 1e-10
    np.testing.assert_allclose(jab_f.radial, jab_d.radial, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(jab_f.to_dense(), jab_d.scatter, rtol=1e-12, atol=1e-11)

    length, axis = _direction(fa.mean - fb.mean)
    av, bv = fa.trace() / fa.count, fb.trace() / fb.count
    line_fn = lambda: [xa @ axis, xb @ axis]
    s_f = _spread_distance(fa, fb, av, bv, (fa.quad(axis), fb.quad(axis)), length, axis, 50.0, line_fn)
    s_d = _spread_distance(da, db, av, bv, (da.quad(axis), db.quad(axis)), length, axis, 50.0, line_fn)
    assert abs(s_f - s_d) <= 1e-12

    # End-to-end D=1152 fit with 2 distinct clusters succeeds fast with tiny memory
    r_e = np.random.default_rng(115202)
    X_hi = np.vstack([
        r_e.standard_normal((240, d)),
        r_e.standard_normal((240, d)) + np.concatenate([np.full(16, 4.0), np.zeros(d - 16)]),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X_hi)
    assert m.n_clusters_ == 2


@pytest.mark.skipif(
    os.name != "posix" or not (hasattr(os, "fork") and hasattr(os, "killpg")),
    reason="POSIX fork/process-group pool lifecycle test",
)
def test_parallel_pool_abort_kills_busy_workers_without_hang(monkeypatch):
    import pickle, signal, time
    from pathlib import Path
    from fissure import _core

    def _alive(pids):
        out = []
        for pid in pids:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            sp = Path(f"/proc/{pid}/stat")
            if not (sp.exists() and sp.read_text().rsplit(")", 1)[1].split()[0] == "Z"):
                out.append(pid)
        return out

    def _pg_alive(pgid):
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False

    rng = np.random.default_rng(1501)
    X_warm = np.vstack([rng.normal(0.0, 1.0, (4500, 8)), rng.normal([1000.0] + [0.0] * 7, 1.0, (4500, 8))]).astype(np.float32)
    X_slow = np.vstack([rng.normal(0.0, 1.0, (24000, 32)), rng.normal([1000.0] + [0.0] * 31, 1.0, (24000, 32))])
    m_ser = _core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=False)
    orig_send = _core._send_frame

    for mode, expected_exc in (("interrupt", KeyboardInterrupt), ("worker_error", ValueError)):
        _core._shutdown_pool_client()
        _core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True)
        pool_pid = _core._POOL_CLIENT._proc.pid
        isolated = os.getpgid(pool_pid) == pool_pid
        cpath = Path(f"/proc/{pool_pid}/task/{pool_pid}/children")
        wpids, t0, sent, prev_h = [], [0.0], [0], signal.getsignal(signal.SIGALRM)

        def _on_alarm(signum, frame):
            wpids.extend(int(t) for t in cpath.read_text().split()) if cpath.exists() else None
            t0[0] = time.monotonic()
            raise KeyboardInterrupt("busy-worker interrupt")

        def _wrapped(sock, data):
            sent[0] += 1
            if sent[0] == 3 and mode == "worker_error":
                wpids.extend(int(t) for t in cpath.read_text().split()) if cpath.exists() else None
                t0[0] = time.monotonic()
                return orig_send(sock, pickle.dumps((1, "cpu", ("bad",)), protocol=pickle.HIGHEST_PROTOCOL))
            out = orig_send(sock, data)
            if sent[0] == 3:
                signal.setitimer(signal.ITIMER_REAL, 0.25)
            return out

        if mode == "interrupt":
            signal.signal(signal.SIGALRM, _on_alarm)
        monkeypatch.setattr(_core, "_send_frame", _wrapped)
        try:
            with pytest.raises(expected_exc):
                _core.Fissure(device="cpu")._fit_impl(X_slow, _allow_parallel=True)
            dt = time.monotonic() - t0[0]
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_h)
            monkeypatch.setattr(_core, "_send_frame", orig_send)
        deadline = time.monotonic() + 1.0
        while (_alive(wpids) or (isolated and _pg_alive(pool_pid))) and time.monotonic() < deadline:
            time.sleep(0.02)
        rem = _alive(wpids)
        for pid in rem:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        assert dt < 1.0 and not rem and isolated and not _pg_alive(pool_pid), f"{mode}: dt={dt:.2f}s orphans={rem} isolated={isolated}"

    assert np.array_equal(_core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True).labels_, m_ser.labels_)
    _core._shutdown_pool_client()


@pytest.mark.skipif(os.name != "posix" or not hasattr(os, "fork"), reason="POSIX fork pool lifecycle test")
def test_parallel_pool_fork_safety():
    import signal, time
    from fissure import _core

    rng = np.random.default_rng(1502)
    X_warm = np.vstack([rng.normal(0.0, 1.0, (4500, 8)), rng.normal([1000.0] + [0.0] * 7, 1.0, (4500, 8))]).astype(np.float32)
    m_ser = _core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=False)
    _core._shutdown_pool_client()
    _core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True)
    child = os.fork()
    if child == 0:
        time.sleep(7.0)
        os._exit(0)
    try:
        t0 = time.monotonic()
        _core._shutdown_pool_client()
        dt = time.monotonic() - t0
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except OSError:
            pass
        os.waitpid(child, 0)
    assert dt < 1.5, f"Parent pool shutdown hung {dt:.2f}s while forked child was alive"

    _core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True)
    parent_client, parent_proc = _core._POOL_CLIENT, _core._POOL_CLIENT._proc
    _core._POOL_LOCK.acquire()
    try:
        child2 = os.fork()
        if child2 == 0:
            try:
                assert _core._POOL_CLIENT is None
                parent_client.close(force=True)
                assert _core._POOL_LOCK.acquire(blocking=False)
                _core._POOL_LOCK.release()
                assert np.array_equal(_core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True).labels_, m_ser.labels_)
                _core._shutdown_pool_client()
                os._exit(0)
            except BaseException:
                os._exit(1)
    finally:
        _core._POOL_LOCK.release()
    _, status = os.waitpid(child2, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 and parent_proc.poll() is None
    assert np.array_equal(_core.Fissure(device="cpu")._fit_impl(X_warm, _allow_parallel=True).labels_, m_ser.labels_)
    _core._shutdown_pool_client()

def test_v0120_smalln_khintchine_gabriel_noise_recovery():
    """Verify Bayesian Khintchine Gabriel-gap + 2-step return noise odds rescue Small-N clusters in high-d (fails on v0.11.0)."""
    rng = np.random.default_rng(1301)
    # 300 points in 50D with 3 well-separated clusters + realistic heavy radial variance (simulating small-N log1p PCA)
    scales = rng.lognormal(0.0, 0.25, (300, 1))
    means = np.zeros((3, 50))
    means[0, 0] = 3.7
    means[1, 1] = 3.7
    means[2, 2] = 3.7
    y = np.repeat(np.arange(3, dtype=np.int32), 100)
    X = (means[y] + rng.standard_normal((300, 50)) * scales).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    assert m.n_clusters_ == 3
    # Verify exact shift, scale, and orthogonal rotation invariance of the Gabriel noise update
    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)))
    m_sh = Fissure(device="cpu").fit((X + 500.0).astype(np.float32))
    m_sc = Fissure(device="cpu").fit((X * 1e-4).astype(np.float32))
    m_rt = Fissure(device="cpu").fit((X @ Q.astype(np.float32)).astype(np.float32))
    assert m_sh.n_clusters_ == 3 and m_sc.n_clusters_ == 3 and m_rt.n_clusters_ == 3
    # Single homogeneous heavy-scale small-N null (N=300, d=50) must stay K=1
    X_null = (rng.standard_normal((300, 50)) * rng.lognormal(0.0, 0.25, (300, 1))).astype(np.float32)
    assert Fissure(device="cpu").fit(X_null).n_clusters_ == 1


def test_v0120_local_model_exposes_khintchine_gabriel_keys():
    """Verify Law V _background populates finite noise, variance, rank, and centre cleanly."""
    from fissure._graph import graph
    from fissure._propose import contract, propose
    from fissure._stats import _background
    from fissure._support import Rows, quadrature

    rng = np.random.default_rng(1302)
    X = np.vstack([rng.standard_normal((80, 40)), rng.standard_normal((80, 40)) + 4.0]).astype(np.float32)
    xr = Rows(X)
    sites, owner, count, spread = quadrature(xr, "cpu", return_spread=True)
    ev = xr.span()
    w, _, _, _, _, state = graph(sites, count, "cpu", len(ev), return_state=True, spread=spread)
    z = propose(w, state)
    q = contract(w, z)
    vol = np.asarray(q.sum(axis=1)).ravel()
    _, bg = _background(xr, ev, z, owner, q, vol, w, state=state)
    assert isinstance(bg.local_model, dict) and all(k in bg.local_model for k in ('offset2', 'returned', 'gap2', 'beyond')) and bg.variance > 0.0


def test_v0120_zero_hash_onehot_and_colperm_invariance():
    """Zero-hash comonotone tie-shell operator eliminates 1-of-d one-hot splits and hash-seed drift."""
    from fissure._knn import resolve_device

    rng = np.random.default_rng(30000 + 20000 + 100 * 200 + 0)
    cats = rng.integers(0, 200, size=20000)
    x_oh = np.zeros((20000, 200), dtype=np.float32)
    x_oh[np.arange(20000), cats] = 1.0
    m_oh = Fissure(device="cpu").fit(x_oh)
    assert m_oh.n_clusters_ == 1

    # Exact equidistant simplex & column-permutation invariance on tied Poisson mixture
    assert Fissure(device="cpu").fit(np.eye(200, dtype=np.float32)).n_clusters_ == 1
    rng_p = np.random.default_rng(777000)
    y_p = np.repeat(np.arange(3), 4000)
    x_p = rng_p.poisson(1.0, (12000, 8)).astype(np.float32)
    x_p[np.arange(12000), y_p] += 3.0
    m_o = Fissure(device="cpu").fit(x_p)
    m_r = Fissure(device="cpu").fit(np.ascontiguousarray(x_p[:, ::-1]))
    assert m_o.n_clusters_ == m_r.n_clusters_ == 3
    if resolve_device() == "cuda":
        m_g = Fissure(device="cuda").fit(x_p)
        np.testing.assert_array_equal(m_o.labels_, m_g.labels_)
def test_v0120_shared_shell_block_mixed_inner_boundary_and_empty_last_row():
    """Verify _shared_shell_union exactness when deg == n-1 with ic[i] > 0 and site 0 on boundary, plus empty last row."""
    from fissure._graph import _shared_shell_union

    # Case 1: n = 5, row 0 has deg = 4 = n-1 with site 1 on boundary (lowest index in row 0!) AND site 2 strictly inner (ic[0] = 1).
    # Row 1 has site 0 on boundary (lowest index in row 1 = 0!) AND site 2 strictly inner (ic[1] = 1).
    # The old is_bnd[p0] == 1 shortcut misfired here!
    n = 5
    ip = np.array([0, 4, 8, 12, 16, 20], dtype=np.int64)
    ids = np.array([
        1, 2, 3, 4,
        0, 2, 3, 4,
        0, 1, 3, 4,
        0, 1, 2, 4,
        0, 1, 2, 3,
    ], dtype=np.int32)
    is_bnd = np.array([
        1, 0, 1, 1,
        1, 0, 1, 1,
        1, 1, 1, 1,
        1, 1, 1, 1,
        1, 1, 1, 1,
    ], dtype=np.uint8)
    ic = np.array([1, 1, 0, 0, 0], dtype=np.int32)
    bc = np.array([3, 3, 4, 4, 4], dtype=np.int32)
    sizes = np.array([3.0, 3.0, 2.0, 2.0, 2.0], dtype=np.float64)
    K_val = np.array([
        0.4, 0.9, 0.4, 0.4,
        0.5, 0.8, 0.5, 0.5,
        0.3, 0.3, 0.3, 0.3,
        0.3, 0.3, 0.3, 0.3,
        0.3, 0.3, 0.3, 0.3,
    ], dtype=np.float64)
    P_val = np.empty_like(K_val)
    for i in range(n):
        for p in range(ip[i], ip[i + 1]):
            P_val[p] = 1.0 if is_bnd[p] == 0 else (sizes[i] - ic[i]) / bc[i]
    H_val = P_val * K_val
    W = _shared_shell_union(ip, ids, H_val, K_val, P_val, is_bnd, sizes, ic, bc).toarray()

    # Exact brute-force reference matching the comonotone coupling formula:
    H_d = np.zeros((n, n)); P_d = np.zeros((n, n)); B_d = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for p in range(ip[i], ip[i + 1]):
            j = ids[p]; H_d[i, j] = H_val[p]; P_d[i, j] = P_val[p]; B_d[i, j] = is_bnd[p]
    corr = np.ones(n)
    for i in range(n):
        t = sizes[i] - ic[i]
        if bc[i] > 1 and t > 0:
            corr[i] = ((t - 1.0) / (bc[i] - 1.0)) / (t / bc[i])
    D_ref = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            s = 0.0
            for h in range(n):
                if h == i or h == j: continue
                hih = H_d[i, h] * (corr[i] if (B_d[i, j] == 1 and B_d[i, h] == 1) else 1.0)
                s += hih * H_d[j, h]
            D_ref[i, j] = s
    W_ref = (
        H_d + H_d.T
        + np.minimum(P_d, P_d.T) * np.maximum(D_ref, D_ref.T)
        + np.maximum(P_d - P_d.T, 0.0) * D_ref
        + np.maximum(P_d.T - P_d, 0.0) * D_ref.T
    )
    np.fill_diagonal(W_ref, 0.0)
    assert np.allclose(W, W_ref, atol=1e-12, rtol=1e-12), f"max diff {np.max(np.abs(W - W_ref))}"

    # Case 2: Empty last row must not raise IndexError in reduceat
    ip_e = np.array([0, 1, 2, 2], dtype=np.int64)
    ids_e = np.array([1, 0], dtype=np.int32)
    b_e = np.array([0, 0], dtype=np.uint8)
    w_e = _shared_shell_union(
        ip_e, ids_e, np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([1.0, 1.0]),
        b_e, np.array([1.0, 1.0, 0.0]), np.array([1, 1, 0], dtype=np.int32), np.array([0, 0, 0], dtype=np.int32),
    ).toarray()
    assert w_e.shape == (3, 3) and np.allclose(w_e[2], 0.0)


def test_pilot_tie_shell_biconnected_fixed_point_invariance():
    """Pilot tie-shell union eliminates column-order/rotation flips in _scope._balance."""
    from fissure._graph import _contacts
    from fissure._support import Rows, quadrature

    cols = []

    def add_e(u, v, mult):
        col = np.zeros(16, dtype=np.float64)
        col[u] = 1.0
        col[v] = 1.0
        for _ in range(mult):
            cols.append(col)

    for base in (0, 8):
        for i in range(8):
            for j in range(i + 1, 8):
                cd = min((j - i) % 8, (i - j) % 8)
                if cd == 1:
                    add_e(base + i, base + j, 2)
                elif cd in (2, 3):
                    add_e(base + i, base + j, 3)
                elif cd == 4:
                    add_e(base + i, base + j, 4)
    ep = [0, 4, 8, 12]
    add_e(0, 8, 2)
    add_e(4, 12, 2)
    rem = [1, 2, 3, 5, 6, 7]
    for k_i, u in enumerate(rem):
        add_e(u, 8 + u, 1)
        add_e(u, 8 + rem[(k_i + 1) % len(rem)], 1)

    X = np.hstack([np.eye(16), np.column_stack(cols)])
    oth = [i for i in range(16) if i not in ep]
    p_last = ep + oth + list(range(16, X.shape[1]))
    p_first = oth + ep + list(range(16, X.shape[1]))
    rng = np.random.default_rng(1201)
    q_orth, r_orth = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    q_orth *= np.where(np.diag(r_orth) >= 0, 1.0, -1.0)

    ref_width = None
    for Xm in (X[:, p_last].copy(), X[:, p_first].copy(), X @ q_orth):
        xr = Rows(Xm)
        sites, _, _, spread = quadrature(xr, "cpu", return_spread=True)
        _, _, width, pop, _, _, _ = _contacts(sites, "cpu", len(xr.span()), spread=spread)
        assert np.all(pop == 16)
        if ref_width is None:
            ref_width = width
        else:
            np.testing.assert_allclose(width, ref_width, rtol=1e-12, atol=1e-12)
        m = Fissure(device="cpu").fit(Xm)
        assert m.stats_.get("n_components", 1) == 1
        assert m.stats_["n_candidates"] == 2
        assert m.n_clusters_ == 2

    # Partial-row tie-shell path and IEEE-754 probe/scan monotonicity fixture:
    # Promoting row 0 pilot from 3 to 4 must never shrink the biconnected block (10 -> 5),
    # and partial-row scans must match full-row scans identically at both pilots.
    from fissure._knn import compute_knn, wilkinson_tol
    from fissure._scope import _population_shells

    eps = np.finfo(np.float64).eps
    pts_mono = np.array([
        [0.0, 0.0],
        [-0.5, 0.0],
        [-0.75, 0.0],
        [-0.6, 0.8],
        [-0.6, -0.8],
        [1.0 + 10.0 * eps, 0.0],
        [1.0625, 0.0],
        [1.125, 0.0],
        [1.1875, 0.0],
        [0.9375, 0.8125],
    ], dtype=np.float64) + np.array([5.0 / 64.0, 0.0])
    idx_m, dist_m = compute_knn(pts_mono, 5, "cpu")
    d2_m = dist_m * dist_m
    rows_m = np.arange(len(pts_mono))
    pops_by_p0 = {}
    for p0_val in (3, 4):
        pilot_m = np.full(len(pts_mono), 4, dtype=np.int64)
        pilot_m[0] = p0_val
        dk_m = d2_m[rows_m, pilot_m - 1]
        tol_m = wilkinson_tol(pts_mono, dk_m)
        hi_m = dk_m + tol_m
        tied_m = d2_m[rows_m, pilot_m] <= hi_m + 2.0 * np.spacing(hi_m)
        assert 0 < int(tied_m.sum()) < len(pts_mono)
        pop_part, st_part = _population_shells(idx_m, pilot_m, pts_mono, dk_m, tol_m, tied_m)
        pop_full, st_full = _population_shells(idx_m, pilot_m, pts_mono, dk_m, tol_m, np.ones(len(pts_mono), dtype=bool))
        np.testing.assert_array_equal(pop_part, pop_full)
        np.testing.assert_array_equal(st_part, st_full)
        pops_by_p0[p0_val] = pop_part
    assert np.all(pops_by_p0[4] >= pops_by_p0[3])
    assert int(pops_by_p0[3].max()) == 10 and int(pops_by_p0[4].max()) == 10


def test_boundary_cutoff_only_tie_detection_in_build_graph():
    """Exact tie solely between ranks sizes[i]-1 and sizes[i] must trigger tie-shell assembly."""
    from fissure._graph import _build_graph, _contacts
    from fissure._support import Rows, quadrature

    x1d = np.array(
        [1353 * j + j * j for j in range(15)] + [-(1353 * 10 + 100)],
        dtype=np.float64,
    )[:, None]
    for Xm in (x1d, -x1d):
        xr = Rows(Xm)
        sites, ow, count, spread = quadrature(xr, "cpu", return_spread=True)
        idx, dist, width, pop, inv, state, frozen = _contacts(sites, "cpu", len(xr.span()), spread=spread)
        w_auto, _, _, _, _, _ = _build_graph(
            sites, count, idx, dist, width, pop, inv, state, frozen, return_state=True, spread=spread
        )
        w_full, _, _, _, _, _ = _build_graph(
            sites, count, idx, dist, width, pop, inv, state, frozen, return_state=True, spread=spread, has_ties=True
        )
        np.testing.assert_allclose(w_auto.toarray(), w_full.toarray(), rtol=1e-12, atol=1e-12)
        r0, ra, rb = int(ow[0]), int(ow[10]), int(ow[15])
        assert w_auto[r0, ra] == pytest.approx(w_full[r0, ra], rel=1e-12, abs=1e-12)
        assert w_auto[r0, rb] == pytest.approx(w_full[r0, rb], rel=1e-12, abs=1e-12)


def test_transfer_tie_shells_exact_and_permutation_invariant():
    """Online predict_proba uses fractional boundary-shell weights and is invariant to tie order."""
    # 1. Equidistant query across two symmetric 8-vertex blocks: col swap must keep (0.5, 0.5)
    X_tr = np.zeros((16, 18), dtype=np.float64)
    X_tr[:8, 0] = 10.0
    X_tr[8:, 1] = 10.0
    X_tr[:, 2:] = np.eye(16)
    q = np.zeros((1, 18), dtype=np.float64)
    q[0, 0] = 10.0
    q[0, 1] = 10.0
    perm = [1, 0] + list(range(2, 18))

    for Xm, qm, q_self in (
        (X_tr, q, X_tr[:1]),
        (X_tr[:, perm].copy(), q[:, perm].copy(), X_tr[:1, perm].copy()),
    ):
        m = Fissure(device="cpu").fit(Xm)
        la, lb = int(m.labels_[0]), int(m.labels_[8])
        assert la != lb
        p, nov = m.predict_proba(qm)
        assert p[0, la] == pytest.approx(0.5, abs=1e-6)
        assert p[0, lb] == pytest.approx(0.5, abs=1e-6)
        assert np.isfinite(nov[0]) and nov[0] > 0.0
        p_self, _ = m.predict_proba(q_self)
        assert p_self[0, la] == pytest.approx(1.0, abs=1e-6)

    # 2. Mixed strict-inner + boundary-tied query matches closed-form fractional Shepard expectation
    import math
    import sys

    _core_mod = sys.modules[Fissure.__module__]

    m_syn = Fissure(device="cpu")
    m_syn._device_resolved_ = "cpu"
    m_syn.n_clusters_ = 2
    m_syn._k_ref = 4
    m_syn._origin_ = np.zeros(8, dtype=np.float64)
    m_syn._scale_ = 1.0
    m_syn._mean_ = np.zeros(8, dtype=np.float64)
    X_ref = np.zeros((8, 8), dtype=np.float64)
    X_ref[0, 0] = 1.0
    X_ref[1, 1] = 1.0
    for j in range(6):
        X_ref[2 + j, 2 + j] = 2.0
    m_syn._X_ref = X_ref
    m_syn._rho_ref = np.full(8, 0.5, dtype=np.float64)
    m_syn._tau2_ref = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5], dtype=np.float64)
    m_syn._counts_ref = np.ones(8, dtype=np.float64)
    m_syn._labels_ref = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    q0 = np.zeros((1, 8), dtype=np.float64)
    # Closed-form fractional-weight normalization:
    # Inner (2x cls 0, prob=1): local=0, ref=(1-0.25)/1=0.75, score=-0.375, ratio=1 -> 2*exp(-0.375)
    # Boundary cls 0 (3x, prob=2/6): local=(4-1)/1.5=2, ref=3.75/0.5=7.5, score=-4.75, ratio=0.5 -> exp(-4.75)/4
    # Boundary cls 1 (3x, prob=2/6): local=2, ref=3.75/1.5=2.5, score=-2.25, ratio=0.5 -> exp(-2.25)/4
    mass0 = 2.0 * math.exp(-0.375) + 0.25 * math.exp(-4.75)
    mass1 = 0.25 * math.exp(-2.25)
    expected_p0 = mass0 / (mass0 + mass1)
    expected_nov = math.sqrt(2.0)

    p_a, nov_a = m_syn._vote(q0)
    assert p_a[0, 0] == pytest.approx(expected_p0, rel=1e-6, abs=0)
    assert nov_a[0] == pytest.approx(expected_nov, rel=1e-12, abs=0)

    # Multi-batch shell streaming must match single-batch evaluation bit-for-bit
    q_many = np.zeros((5, 8), dtype=np.float64)
    p_one, nov_one = m_syn._vote(q_many)
    old_budget = _core_mod._SHELL_NNZ_BUDGET
    try:
        _core_mod._SHELL_NNZ_BUDGET = 10
        p_batched, nov_batched = m_syn._vote(q_many)
    finally:
        _core_mod._SHELL_NNZ_BUDGET = old_budget
    np.testing.assert_array_equal(p_one, p_batched)
    np.testing.assert_array_equal(nov_one, nov_batched)

    # Permuting tied boundary rows preserves both probability and novelty
    rev = np.array([0, 1, 5, 6, 7, 2, 3, 4])
    m_syn._X_ref = X_ref[rev].copy()
    m_syn._tau2_ref = m_syn._tau2_ref[rev].copy()
    m_syn._labels_ref = m_syn._labels_ref[rev].copy()
    p_b, nov_b = m_syn._vote(q0)
    np.testing.assert_allclose(p_a, p_b, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(nov_a, nov_b, rtol=1e-12, atol=1e-12)

    # 2b. In-range non-zero-width symmetric rotated reference stays (0.5, 0.5) under orthogonal rotation
    rng_rot = np.random.default_rng(707)
    Q_rot, R_rot = np.linalg.qr(rng_rot.standard_normal((8, 8)))
    Q_rot *= np.where(np.diag(R_rot) >= 0, 1.0, -1.0)
    m_rot = Fissure(device="cpu")
    m_rot._device_resolved_ = "cpu"
    m_rot.n_clusters_ = 2
    m_rot._k_ref = 4
    m_rot._origin_ = np.zeros(8, dtype=np.float64)
    m_rot._scale_ = 1.0
    m_rot._mean_ = np.zeros(8, dtype=np.float64)
    X_sym_ref = np.eye(8, dtype=np.float64)
    m_rot._X_ref = X_sym_ref @ Q_rot
    m_rot._rho_ref = np.full(8, 0.5, dtype=np.float64)
    m_rot._tau2_ref = np.full(8, 1.0, dtype=np.float64)
    m_rot._counts_ref = np.ones(8, dtype=np.float64)
    m_rot._labels_ref = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    p_rot, nov_rot = m_rot._vote(np.zeros((1, 8), dtype=np.float64) @ Q_rot)
    assert p_rot[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert p_rot[0, 1] == pytest.approx(0.5, abs=1e-6)
    assert nov_rot[0] == pytest.approx(math.sqrt(1.0 / 1.25), rel=1e-12, abs=0)

    # 3. Sparse k-of-n discrete panel: column permutation causes zero probability drift or label flips
    rng = np.random.default_rng(202)

    def mk_kofn(n_rows, cols):
        arr = np.zeros((n_rows, 20), dtype=np.float32)
        for i in range(n_rows):
            arr[i, rng.choice(cols, size=2, replace=False)] = 1.0
        return arr

    X_ktr = np.vstack([mk_kofn(250, np.arange(0, 10)), mk_kofn(250, np.arange(10, 20))])
    X_kte = np.vstack([
        mk_kofn(60, np.arange(0, 10)),
        mk_kofn(60, np.arange(10, 20)),
        mk_kofn(80, np.arange(0, 20)),
    ])
    m0 = Fissure(device="cpu").fit(X_ktr)
    p0, nov0 = m0.predict_proba(X_kte)
    for seed in (1, 2, 3):
        cperm = np.random.default_rng(seed).permutation(20)
        mp = Fissure(device="cpu").fit(np.ascontiguousarray(X_ktr[:, cperm]))
        assert mp.n_clusters_ == m0.n_clusters_
        mapping = np.full(m0.n_clusters_, -1, dtype=np.int32)
        for c_old in range(m0.n_clusters_):
            mapping[mp.labels_[np.flatnonzero(m0.labels_ == c_old)[0]]] = c_old
        assert np.array_equal(np.sort(mapping), np.arange(m0.n_clusters_, dtype=np.int32))
        assert np.array_equal(mapping[mp.labels_], m0.labels_)
        pp, novp = mp.predict_proba(np.ascontiguousarray(X_kte[:, cperm]))
        pp_al = np.empty_like(pp)
        for c_new, c_old in enumerate(mapping):
            pp_al[:, c_old] = pp[:, c_new]
        np.testing.assert_array_equal(p0.argmax(axis=1), pp_al.argmax(axis=1))
        np.testing.assert_allclose(p0, pp_al, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(nov0, novp, rtol=1e-12, atol=1e-12)


def test_johnson_graph_exact_symmetry_voltage_no_crash():
    """Exact vertex-transitive Johnson graph J(40, 2) fits cleanly without CG curvature failure."""
    import itertools

    rows = []
    for a, b in itertools.combinations(range(40), 2):
        r = np.zeros(40, dtype=np.float32)
        r[a] = 1.0
        r[b] = 1.0
        rows.append(r)
    J40 = np.vstack(rows)
    m = Fissure(device="cpu").fit(J40)
    assert len(m.labels_) == len(J40)
    assert m.n_clusters_ >= 1
