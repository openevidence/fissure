"""Regression, parity, invariance, and edge-case tests for variance-capped exit balance."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from fissure import Fissure
from fissure._core import Fissure as PyFissure
from fissure._native import _graph as ngraph, _native as nlib, _support as nsup


def _make_noisy_categorical(sig_cards, nuis_cards, n_per_group=667, noise=0.1, seed=0, diff_replace=False):
    """3-group categorical 0/1 one-hot table with random answer noise."""
    rng = np.random.default_rng(seed)
    n = 3 * n_per_group
    y = np.repeat(np.arange(3, dtype=np.int32), n_per_group)
    cards = list(sig_cards) + list(nuis_cards)
    cols = []
    for gi, c in enumerate(sig_cards):
        vals = (y + gi) % c
        if noise > 0.0:
            flip = rng.random(n) < noise
            if diff_replace:
                shift = rng.integers(1, c, size=n)
                vals = np.where(flip, (vals + shift) % c, vals)
            else:
                vals = np.where(flip, rng.integers(0, c, size=n), vals)
        oh = np.zeros((n, c), dtype=np.float32)
        oh[np.arange(n), vals] = 1.0
        cols.append(oh)
    for c in nuis_cards:
        vals = rng.integers(0, c, size=n)
        oh = np.zeros((n, c), dtype=np.float32)
        oh[np.arange(n), vals] = 1.0
        cols.append(oh)
    X = np.hstack(cols)
    perm = rng.permutation(n)
    return X[perm], y[perm]


def _make_peaked_null(cards, probs_list, n=2000, seed=0):
    """Single-group independent categorical 0/1 table with skewed/peaked marginals."""
    rng = np.random.default_rng(seed)
    cols = []
    for c, p in zip(cards, probs_list):
        vals = rng.choice(c, size=n, p=p)
        oh = np.zeros((n, c), dtype=np.float32)
        oh[np.arange(n), vals] = 1.0
        cols.append(oh)
    return np.hstack(cols)


def _peaked_probs(c, top):
    p = np.full(c, (1.0 - top) / (c - 1), dtype=np.float64)
    p[0] = top
    return p


def test_noisy_categorical_equal_and_unequal_recovery():
    """3-group categorical 0/1 tables at 0/10/30% noise must not shatter into 20-35 row fragments."""
    # Equal-cardinality [6,6,6] + [6] (v0.19.1 regressed to K=18 at 10%)
    for noise, min_ari in ((0.0, 1.0), (0.10, 0.92), (0.30, 0.70)):
        X, y = _make_noisy_categorical([6, 6, 6], [6], noise=noise, seed=101)
        m = Fissure(device="cpu").fit(X)
        assert m.n_clusters_ == 3, f"eq [6]*4 noise={noise}: got K={m.n_clusters_}"
        assert adjusted_rand_score(y, m.labels_) >= min_ari

    # Unequal-cardinality [3,3,3,3] + [20] and [3,3,3,3] + [25] (v0.19.1 shattered to K=36..43 at 30%)
    for nuis, seed, max_k_30 in (([20], 202, 3), ([25], 303, 4)):
        for noise, min_ari in ((0.0, 1.0), (0.10, 0.90), (0.30, 0.75)):
            X, y = _make_noisy_categorical([3, 3, 3, 3], nuis, noise=noise, seed=seed)
            m = Fissure(device="cpu").fit(X)
            max_k = max_k_30 if noise >= 0.30 else 3
            assert 3 <= m.n_clusters_ <= max_k, f"uneq [3]*4+{nuis} noise={noise}: got K={m.n_clusters_}"
            assert adjusted_rand_score(y, m.labels_) >= min_ari


def test_peaked_categorical_and_product_nulls():
    """Single-group peaked, Zipf, unequal-cardinality, and uneven-Bernoulli 0/1 nulls stay K=1."""
    # Skewed/peaked marginals with zero nuisance columns
    cards_u = [2, 4, 6, 10, 20]
    X_top70 = _make_peaked_null(cards_u, [_peaked_probs(c, 0.70) for c in cards_u], seed=401)
    X_top90 = _make_peaked_null(cards_u, [_peaked_probs(c, 0.90) for c in cards_u], seed=402)
    zipf_cards = [4, 6, 10, 20]
    zipf_p = [np.arange(1, c + 1, dtype=np.float64) ** -1.5 for c in zipf_cards]
    zipf_p = [p / p.sum() for p in zipf_p]
    X_zipf = _make_peaked_null(zipf_cards, zipf_p, seed=6400)
    # Peaked signal-like columns + uniform high-cardinality nuisance column (mimics _settle of 1 cluster)
    X_3x4u20 = _make_peaked_null(
        [3, 3, 3, 3, 20],
        [_peaked_probs(3, 0.80)] * 4 + [np.full(20, 1.0 / 20)],
        seed=6500,
    )
    X_3p1u = _make_peaked_null(
        [6, 6, 6, 6],
        [_peaked_probs(6, 0.90)] * 3 + [np.full(6, 1.0 / 6)],
        seed=405,
    )
    # Uniform unequal product + uneven Bernoulli
    X_2x50 = _make_peaked_null([2, 50], [np.full(2, 0.5), np.full(50, 1.0 / 50)], seed=406)
    rng = np.random.default_rng(407)
    probs_b = np.linspace(0.05, 0.50, 12)
    X_bern = (rng.random((2000, 12)) < probs_b[None, :]).astype(np.float32)

    for name, X in (
        ("top70", X_top70),
        ("top90", X_top90),
        ("zipf", X_zipf),
        ("3x4+u20", X_3x4u20),
        ("3p+1u", X_3p1u),
        ("2x50", X_2x50),
        ("uneven_bern", X_bern),
    ):
        m = Fissure(device="cpu").fit(X)
        assert m.n_clusters_ == 1, f"{name} false split to K={m.n_clusters_}"


def test_adversarial_k2_rare_and_doubled_factor_controls():
    """Connected adversarial K=2 rare (3980+20, 1900+100) and doubled-factor controls stay separated."""
    # Connected adversarial K=2 in 10D (3980+20, single connected component):
    # verifies bulk uses its own crowd(3980, 4000), NOT crowd(20, 4000).
    rg_10 = np.random.default_rng(41065)
    X_10d = np.vstack([
        rg_10.standard_normal((3980, 10)),
        rg_10.standard_normal((20, 10)) + np.array([6.5] + [0.0] * 9),
    ]).astype(np.float32)
    y_rare = np.array([0] * 3980 + [1] * 20)
    m_10d = Fissure(device="cpu").fit(X_10d)
    assert "n_components" not in m_10d.stats_
    assert m_10d.n_clusters_ == 2 and adjusted_rand_score(y_rare, m_10d.labels_) >= 0.95

    # Connected adversarial K=2 in 50D (3980+20, spectral decay covariance)
    rg_50 = np.random.default_rng(45030)
    g_std = np.sqrt(np.arange(1, 51, dtype=np.float32) ** -0.6)
    mu_50 = np.zeros(50, dtype=np.float32)
    mu_50[8:13] = 3.0 * g_std[8:13]
    X_50d = np.vstack([
        rg_50.standard_normal((3980, 50)).astype(np.float32) * g_std,
        mu_50 + rg_50.standard_normal((20, 50)).astype(np.float32) * (0.85 * g_std),
    ])
    m_50d = Fissure(device="cpu").fit(X_50d)
    assert "n_components" not in m_50d.stats_
    assert m_50d.n_clusters_ == 2 and adjusted_rand_score(y_rare, m_50d.labels_) >= 0.95

    # Connected adversarial K=2 in 2D (1900+100)
    rg_2 = np.random.default_rng(42245)
    X_2d = np.vstack([
        rg_2.standard_normal((1900, 2)),
        rg_2.standard_normal((100, 2)) + np.array([4.5, 0.0]),
    ]).astype(np.float32)
    y_2d = np.array([0] * 1900 + [1] * 100)
    m_2d = Fissure(device="cpu").fit(X_2d)
    assert "n_components" not in m_2d.stats_
    assert m_2d.n_clusters_ == 2 and adjusted_rand_score(y_2d, m_2d.labels_) >= 0.90

    # Doubled-factor 2x50 control
    X_dbl = _make_peaked_null([2, 50], [np.full(2, 0.5), np.full(50, 1.0 / 50)], n=2000, seed=502)
    X_dbl[:, :2] *= 2.0
    y_dbl = (X_dbl[:, 0] > 0.5).astype(int)
    m_dbl = Fissure(device="cpu").fit(X_dbl)
    assert m_dbl.n_clusters_ == 2 and adjusted_rand_score(y_dbl, m_dbl.labels_) == 1.0

    # Categorical product + rare 20-row multi-site cluster (4 distinct sites + distinct marker col)
    X_cat_bulk = _make_peaked_null([2, 50], [np.full(2, 0.5), np.full(50, 1.0 / 50)], n=2000, seed=503)
    X_cat = np.zeros((2020, 53), dtype=np.float32)
    X_cat[:2000, :52] = X_cat_bulk
    X_cat[2000:, 0] = 1.0
    X_cat[2000 + np.arange(20), 2 + (np.arange(20) % 4)] = 1.0
    X_cat[2000:, 52] = 3.0
    y_cat = np.array([0] * 2000 + [1] * 20)
    m_cat = Fissure(device="cpu").fit(X_cat)
    assert m_cat.n_clusters_ == 2 and adjusted_rand_score(y_cat, m_cat.labels_) == 1.0


def test_settle_large_scale_relocation_parity():
    """Sub-table coarsening must preserve exact var_pi units & precision even when groups are far apart."""
    # Two peaked-categorical sub-populations shifted by a huge offset along an extra axis so
    # own.source.unit << x.source.unit inside recursive Table.open() (tests Source.relocate()).
    X_a = _make_peaked_null(
        [6, 6, 6, 6],
        [_peaked_probs(6, 0.90)] * 3 + [np.full(6, 1.0 / 6)],
        n=600,
        seed=601,
    ).astype(np.float64)
    X_b = _make_peaked_null(
        [6, 6, 6, 6],
        [_peaked_probs(6, 0.90)] * 3 + [np.full(6, 1.0 / 6)],
        n=600,
        seed=602,
    ).astype(np.float64)
    # Connect A and B via a weak bridge inside one component (so _settle() runs on each group)
    # AND test huge separation (1e4) in float64.
    X_base = np.vstack([
        np.hstack([X_a, np.zeros((600, 1))]),
        np.hstack([X_b, np.full((600, 1), 100.0)]),
    ])
    X_far = np.vstack([
        np.hstack([X_a, np.zeros((600, 1))]),
        np.hstack([X_b, np.full((600, 1), 1.0e6)]),
    ])
    y = np.array([0] * 600 + [1] * 600)
    m_nat_base = Fissure(device="cpu").fit(X_base)
    m_py_base = PyFissure(device="cpu").fit(X_base)
    m_nat_far = Fissure(device="cpu").fit(X_far)
    m_py_far = PyFissure(device="cpu").fit(X_far)
    for m in (m_nat_base, m_py_base, m_nat_far, m_py_far):
        assert m.n_clusters_ == 2
        assert adjusted_rand_score(y, m.labels_) == 1.0


def test_native_python_parity_and_mouth_exits_bit_exactness():
    """Native CPU and Pure Python must agree across low-D, dual-Gram, and slab regimes,
    and Arrangement.mouth_exits(batch) must match stacked single-query calls bit-for-bit."""
    # 1. End-to-end parity: noisy categorical, peaked null, wide dual-Gram (n < d), and high-D slab (n >= d > 128)
    X_a1, _ = _make_noisy_categorical([3, 3, 3, 3], [20], n_per_group=350, noise=0.30, seed=701)
    X_a6, _ = _make_noisy_categorical([6, 6, 6], [6], n_per_group=350, noise=0.10, seed=702)
    rng = np.random.default_rng(703)
    X_wide = np.vstack([
        rng.standard_normal((100, 400)),
        rng.standard_normal((100, 400)) + 1.5,
    ]).astype(np.float32)
    X_slab = np.vstack([
        rng.standard_normal((160, 150)),
        rng.standard_normal((160, 150)) + 1.5,
    ]).astype(np.float32)

    for name, X in (("A1_30", X_a1), ("A6_10", X_a6), ("wide_dual", X_wide), ("highd_slab", X_slab)):
        m_nat = Fissure(device="cpu").fit(X)
        m_py = PyFissure(device="cpu").fit(X)
        assert m_nat.n_clusters_ == m_py.n_clusters_, f"{name}: nat={m_nat.n_clusters_} py={m_py.n_clusters_}"
        assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0, f"{name}: partition mismatch"

    # 2. Direct mouth_exits batch == single bit-exactness, flux CSR validity, count==0, and threads 1 vs 4
    for d_test in (12, 160):
        rng_m = np.random.default_rng(710 + d_test)
        X_m = (rng_m.standard_normal((5, d_test))[rng_m.integers(0, 5, 400)] * 2.0 + rng_m.standard_normal((400, d_test))).astype(np.float32)
        rows = nsup.Rows(X_m)
        sites, _, count, spread = nsup.quadrature(rows)
        graph = ngraph.contacts(sites, count, len(rows.span()), spread)[0]
        z = graph.propose()
        k = int(z.max()) + 1
        sets = [rng_m.choice(k, rng_m.integers(1, min(4, k)), replace=False).tolist() for _ in range(min(16, k))]
        sites_arr = sites.load()
        layout = graph.arrange(z, sites=sites_arr)

        # Empty batch
        e_out, e_ptr, e_col, e_val = layout.mouth_exits([])
        assert e_out.shape == (0, 5) and e_ptr.tolist() == [0] and len(e_col) == 0 and len(e_val) == 0

        # Batch vs single bit-exactness
        b_out, b_ptr, b_col, b_val = layout.mouth_exits(sets)
        assert b_out.shape == (len(sets), 5)
        assert np.all(b_out[:, 4] >= 0.0)
        for q, s in enumerate(sets):
            s_out, s_ptr, s_col, s_val = layout.mouth_exits([s])
            assert np.array_equal(b_out[q : q + 1], s_out)
            p0, p1 = int(b_ptr[q]), int(b_ptr[q + 1])
            assert np.array_equal(b_col[p0:p1], s_col)
            assert np.array_equal(b_val[p0:p1], s_val)
            # CSR row invariants: sorted ascending, disjoint from own proposals, positive, sum == 1
            if p1 > p0:
                cols_q = b_col[p0:p1]
                vals_q = b_val[p0:p1]
                assert np.all(cols_q[1:] > cols_q[:-1])
                assert not (set(cols_q.tolist()) & set(s))
                assert np.all(vals_q > 0.0)
                assert abs(float(vals_q.sum()) - 1.0) < 1e-12

        # 1 vs 4 threads bit-exactness on mouth_exits
        old_fn = nlib.threads
        try:
            nlib.threads = lambda: 1
            l1 = graph.arrange(z, sites=sites_arr)
            o1, p1_arr, c1, v1 = l1.mouth_exits(sets)
            nlib.threads = lambda: 4
            l4 = graph.arrange(z, sites=sites_arr)
            o4, p4_arr, c4, v4 = l4.mouth_exits(sets)
            assert np.array_equal(o1, o4)
            assert np.array_equal(p1_arr, p4_arr)
            assert np.array_equal(c1, c4)
            assert np.array_equal(v1, v4)
        finally:
            nlib.threads = old_fn


def test_five_way_invariance_and_thread_determinism():
    """Shift, uniform scale, orthogonal rotation, row/col permutation, and thread count must preserve partitions."""
    X, _ = _make_noisy_categorical([3, 3, 3, 3], [20], noise=0.30, seed=801)
    X64 = X.astype(np.float64)
    ref = Fissure(device="cpu").fit(X64)
    assert ref.n_clusters_ == 3

    rng = np.random.default_rng(802)
    n, d = X64.shape
    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    row_perm = rng.permutation(n)
    col_perm = rng.permutation(d)

    # Shift, scale, orthogonal rotation, column permutation, row permutation
    for name, X_t, inv_perm in (
        ("shift", X64 + 1000.0, None),
        ("scale", X64 * 73.5, None),
        ("rotate", X64 @ q_mat.T, None),
        ("col_perm", X64[:, col_perm], None),
        ("row_perm", X64[row_perm], row_perm),
    ):
        m = Fissure(device="cpu").fit(X_t)
        assert m.n_clusters_ == ref.n_clusters_, f"{name}: K={m.n_clusters_} != {ref.n_clusters_}"
        expected = ref.labels_ if inv_perm is None else ref.labels_[inv_perm]
        assert adjusted_rand_score(expected, m.labels_) == 1.0, f"{name}: ARI != 1.0"

    # 1 vs 4 threads
    old_fn = nlib.threads
    try:
        nlib.threads = lambda: 1
        l1 = Fissure(device="cpu").fit(X64).labels_
        nlib.threads = lambda: 4
        l4 = Fissure(device="cpu").fit(X64).labels_
        assert adjusted_rand_score(l1, l4) == 1.0
    finally:
        nlib.threads = old_fn


def test_degenerate_concentric_1site_and_constant_edge_cases():
    """1-site blocks have exact var_pi == 0, concentric zero-mean blocks & constant tables never fail."""
    # 1. Constant table -> K=1
    X_const = np.ones((200, 10), dtype=np.float32) * 3.0
    assert Fissure(device="cpu").fit(X_const).n_clusters_ == 1
    assert PyFissure(device="cpu").fit(X_const).n_clusters_ == 1

    # 2. Concentric symmetric shell + center (exact zero mean dipole on both inner/outer symmetric blocks)
    rng = np.random.default_rng(901)
    angles = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    ring_in = np.column_stack([np.cos(angles), np.sin(angles)])
    ring_out = np.column_stack([5.0 * np.cos(angles), 5.0 * np.sin(angles)])
    X_conc = np.vstack([ring_in, ring_out]).astype(np.float64)
    m_nat = Fissure(device="cpu").fit(X_conc)
    m_py = PyFissure(device="cpu").fit(X_conc)
    assert m_nat.n_clusters_ == m_py.n_clusters_ and np.all(np.isfinite(m_nat.labels_))

    # 3. Direct 1-site block var_pi == 0.0 exactness in mouth_exits
    X_small = rng.standard_normal((40, 8)).astype(np.float64)
    rows = nsup.Rows(X_small)
    sites, _, count, spread = nsup.quadrature(rows)
    graph = ngraph.contacts(sites, count, len(rows.span()), spread)[0]
    # Give every site its own proposal so every proposal has 1 site -> var_pi MUST be exact 0.0
    z_sing = np.arange(len(sites), dtype=np.int32)
    layout = graph.arrange(z_sing, sites=sites.load())
    out, _, _, _ = layout.mouth_exits([[0], [1], [2]])
    assert np.all(out[:, 4] == 0.0)
    assert np.all(np.isfinite(out[:, :4]))


def test_unequal_spread_cones_and_highd_simplex_parity():
    """Energy-weighted exit clock + spread cap + closed-target flux protect cones and 10-cluster 40D Gaussians."""
    # Separated unequal-spread cones (wide cone must not one-sidedly swallow closed narrow cone)
    g = np.random.default_rng(22103)
    a = g.normal(0.0, 1.0, 500)
    b = g.normal(10.0, 1.0, 500)
    s0 = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
    t0 = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
    X_cone = np.vstack([
        np.column_stack((a, g.standard_normal((500, 19)) * s0)),
        np.column_stack((b, g.standard_normal((500, 19)) * t0)),
    ]).astype(np.float32)
    mn_cone = Fissure(device="cpu").fit(X_cone)
    mp_cone = PyFissure(device="cpu").fit(X_cone)
    assert mn_cone.n_clusters_ >= 2
    assert mn_cone.n_clusters_ == mp_cone.n_clusters_
    assert adjusted_rand_score(mn_cone.labels_, mp_cone.labels_) == 1.0

    # Ten unequal-size 40D Gaussians (energy-weighted exit clock + f_closed prevent simplex collapse)
    rm = np.random.default_rng(330000 + 2 * 77 + 3000 + 40 + 10)
    pm = np.array([1.3 ** (-j) for j in range(10)], dtype=float)
    pm /= pm.sum()
    ym = np.repeat(np.arange(10), np.maximum(8, np.round(pm * 3000)).astype(int))
    cm = np.linalg.qr(rm.standard_normal((40, 40)))[0][:10] * 4.5 / np.sqrt(2.0)
    Xm = (rm.standard_normal((len(ym), 40)) + cm[ym]).astype(np.float32)
    mn_g10 = Fissure(device="cpu").fit(Xm)
    mp_g10 = PyFissure(device="cpu").fit(Xm)
    assert mn_g10.n_clusters_ >= 7
    assert mn_g10.n_clusters_ == mp_g10.n_clusters_
    assert adjusted_rand_score(mn_g10.labels_, mp_g10.labels_) == 1.0


def test_orthogonal_exit_extreme_scale_and_legacy_sites_none():
    """Orthogonal-to-dipole exits fall back cleanly without math domain errors; 1e+-200 never NaNs; sites=None works."""
    from scipy import sparse
    from fissure._native._stats import coarsen as nat_coarsen
    from fissure._stats import _hy_exit_context, _mouth

    # 1. 100% connected 3D dyadic graph where block 0's outgoing edges are strictly orthogonal to its dipole mu_A.
    #    Block 0 = sites 0,1 at x=1, y=+-0.0625; exits only to sites 2,3 at x=1, y=+-1.0 (dx=0 along x=u_A!).
    pts = np.array([
        [1.0, 0.0625, 0.0],
        [1.0, -0.0625, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.5, 0.0, 0.0],
        [-3.0, 0.0, 0.0],
        [-7.0, 0.0, 0.0],
    ], dtype=np.float64)
    n_s = len(pts)
    edges = [(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 4, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 1.0)]
    rows_e, cols_e, vals_e = [], [], []
    for u, v, wv in edges:
        rows_e.extend([u, v])
        cols_e.extend([v, u])
        vals_e.extend([wv, wv])
    w = sparse.csr_matrix((vals_e, (rows_e, cols_e)), shape=(n_s, n_s), dtype=np.float64)
    v_loc = np.ones(n_s, dtype=np.float64)
    energy = w.copy()
    z = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    count = np.ones(n_s, dtype=np.int64)

    # Pure Python _mouth must fall back to j_out_fb (finite walked_unit > 0)
    inv_lam, xc, sig_x, deg, tot_d = _hy_exit_context(pts, w)
    w_coo = w.tocoo()
    wu_py, mass_py, vpi_py, _ = _mouth(
        w, energy, np.array([0, 1]), np.array([2, 3, 4, 5, 6]),
        inv_lam=inv_lam, xc=xc, sigma_x=sig_x, deg=deg, tot_d=tot_d,
        w_edges=(w_coo.row, w_coo.col, w_coo.data), prop_of_site=z,
    )
    assert np.isfinite(wu_py) and wu_py > 0.0 and np.isfinite(vpi_py) and vpi_py > 0.0

    # Native Arrangement.mouth_exits must match Pure Python and never return inf/NaN
    from types import SimpleNamespace
    mock_g = SimpleNamespace(
        n=n_s,
        ptr=np.ascontiguousarray(w.indptr, dtype=np.int64),
        col=np.ascontiguousarray(w.indices, dtype=np.uint16),
        w=np.ascontiguousarray(w.data, dtype=np.float64),
        v=v_loc,
        count=count,
        device=False,
    )
    arr_nat = nlib.Arrangement(mock_g, z, sites=pts)
    out_nat, _, _, _ = arr_nat.mouth_exits([[0]])
    assert np.isfinite(out_nat[0, 2]) and out_nat[0, 2] > 0.0
    assert abs(float(out_nat[0, 2]) - wu_py) <= 1e-10 * max(1.0, wu_py)
    assert abs(float(out_nat[0, 4]) - vpi_py) <= 1e-12 * max(1.0, vpi_py)

    # 2. Direct extreme-scale Arrangement & _hy_exit_context at 1e200 and 1e-200: zero NaNs in xc / inv_lam / var_pi
    for scale in (1e200, 1e-200):
        pts_s = pts * scale
        il_s, xc_s, sig_s, deg_s, tot_s = _hy_exit_context(pts_s, w)
        assert np.all(np.isfinite(il_s.data)) and np.all(np.isfinite(xc_s)) and np.isfinite(sig_s) and sig_s > 0.0
        _, _, vpi_s, _ = _mouth(
            w, energy, np.array([0, 1]), np.array([2, 3, 4, 5, 6]),
            inv_lam=il_s, xc=xc_s, sigma_x=sig_s, deg=deg_s, tot_d=tot_s,
            w_edges=(w_coo.row, w_coo.col, w_coo.data), prop_of_site=z,
        )
        assert not np.isnan(vpi_s)
        arr_s = nlib.Arrangement(mock_g, z, sites=pts_s)
        out_s, _, _, _ = arr_s.mouth_exits([[0], [1]])
        assert not np.any(np.isnan(out_s))

    # 3. Direct native coarsen(..., sites=None) fallback uses trace-based variance and keeps 12x12 null at K=1
    X_12x12 = _make_peaked_null([12, 12], [np.full(12, 1.0 / 12), np.full(12, 1.0 / 12)], n=2000, seed=950)
    rows_12 = nsup.Rows(X_12x12)
    sites_12, owner_12, cnt_12, spread_12 = nsup.quadrature(rows_12)
    g_12 = ngraph.contacts(sites_12, cnt_12, len(rows_12.span()), spread_12)[0]
    z_prop = g_12.propose()
    assert len(np.unique(z_prop)) > 1
    z_out, *_ = nat_coarsen(rows_12, owner_12, cnt_12, np.zeros_like(z_prop), z_prop, g_12, sites=None)
    assert len(np.unique(z_out)) == 1
