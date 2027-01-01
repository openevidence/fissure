"""Tests for high-rank isotropic support fixes (two-subspace D_s cap and Sherman-Morrison xi)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from fissure import Fissure
from fissure._core import Fissure as PyFissure
from fissure._stats import _Moments, _direction, _scale_distance, _spread_distance


def _mk_moments(x: np.ndarray, idx: int = 0) -> _Moments:
    c = x - x.mean(0, keepdims=True)
    return _Moments(
        len(x),
        x.mean(0),
        c.T @ c,
        (idx,),
        radial=np.einsum("ij,ij,ik->k", c, c, c),
    )


def _gen_smooth_curve_50d(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, size=n)
    x = np.zeros((n, 50), dtype=np.float32)
    for j in range(10):
        x[:, 2 * j] = (2.5 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        x[:, 2 * j + 1] = (2.5 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    x += rng.standard_normal((n, 50)).astype(np.float32) * 0.25
    return x


def test_spread_distance_two_subspace_isotropic_identity_rank1_cap_and_guards():
    """Verify two-subspace _spread_distance preserves isotropic scaling, caps rank-1 tail
    inflation, stays symmetric/scale-invariant with prior > 0, and handles degenerate inputs."""
    rng = np.random.default_rng(2026)
    d = 50
    rank = 48.0

    # 1. Exact isotropic scaling: when both along-axis and transverse variances scale by the
    #    same factor c^2 and blocks are bimodal along axis (one_mode ~ 0), apart == apart_iso.
    base_l = rng.standard_normal((200, d))
    base_r = 2.0 * rng.standard_normal((200, d))
    base_r[:, 0] += 30.0  # strongly bimodal so share ~ 0 and _spread_distance == apart
    # Match exact isotropic ratio along and across axis
    base_l -= base_l.mean(0, keepdims=True)
    base_r -= base_r.mean(0, keepdims=True)
    base_r = 2.0 * base_l.copy()
    base_r[:, 0] += 30.0
    m_l, m_r = _mk_moments(base_l, 0), _mk_moments(base_r, 1)
    prior = 0.0
    av, bv = float(m_l.trace() / m_l.count), float(m_r.trace() / m_r.count)
    length, axis = _direction(m_l.mean - m_r.mean)
    along = (m_l.quad(axis), m_r.quad(axis))
    val_iso = _spread_distance(
        m_l, m_r, av, bv, along, length, axis, rank,
        lambda: [base_l @ axis, base_r @ axis],
        prior,
    )
    expected_iso = _scale_distance(av, bv, m_l.count, m_r.count, rank)
    assert val_iso == pytest.approx(expected_iso, rel=1e-12, abs=1e-12)

    # 2. Rank-1 tail arm along axis: orthogonal dims identical, axis variance 400x larger.
    #    Two-subspace cap charges only 1D along axis instead of all 48 dims.
    x_a = rng.standard_normal((200, d))
    x_a -= x_a.mean(0, keepdims=True)
    x_b = x_a.copy()
    x_b[:, 0] *= 20.0
    x_b[:, 0] += 400.0  # strongly bimodal along axis so one_mode == 0 and we measure apart directly
    ma, mb = _mk_moments(x_a, 0), _mk_moments(x_b, 1)
    prior_t = 1.5
    av_t = (ma.trace() + prior_t) / ma.count
    bv_t = (mb.trace() + prior_t) / mb.count
    len_t, ax_t = _direction(ma.mean - mb.mean)
    al_t = (ma.quad(ax_t), mb.quad(ax_t))
    val_tail = _spread_distance(
        ma, mb, av_t, bv_t, al_t, len_t, ax_t, rank,
        lambda: [x_a @ ax_t, x_b @ ax_t],
        prior_t,
    )
    apart_iso_t = _scale_distance(av_t, bv_t, ma.count, mb.count, rank)
    al_a = (al_t[0] + prior_t / d) / ma.count
    al_b = (al_t[1] + prior_t / d) / mb.count
    expected_1d = _scale_distance(al_a, al_b, ma.count, mb.count, 1.0)
    assert val_tail == pytest.approx(expected_1d, rel=1e-10, abs=1e-12)
    assert val_tail < 0.2 * apart_iso_t

    # 3. Symmetry and extreme scale invariance (1e-40 .. 1e40) with nonzero prior, zero warnings.
    val_swap = _spread_distance(
        mb, ma, bv_t, av_t, (al_t[1], al_t[0]), len_t, -ax_t, rank,
        lambda: [x_b @ (-ax_t), x_a @ (-ax_t)],
        prior_t,
    )
    assert abs(val_tail - val_swap) <= 1e-11
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for sc in (1e-20, 1e20):
            s2 = sc * sc
            ma_s = _Moments(ma.count, ma.mean * sc, ma.scatter * s2, (0,), radial=ma.radial * (s2 * sc))
            mb_s = _Moments(mb.count, mb.mean * sc, mb.scatter * s2, (1,), radial=mb.radial * (s2 * sc))
            v_s = _spread_distance(
                ma_s, mb_s, av_t * s2, bv_t * s2, (al_t[0] * s2, al_t[1] * s2), len_t * sc, ax_t, rank,
                lambda sc=sc: [(x_a * sc) @ ax_t, (x_b * sc) @ ax_t],
                prior_t * s2,
            )
            assert math.isfinite(v_s) and abs(v_s - val_tail) <= 1e-10
    assert len(rec) == 0

    # 4. Degenerate guards: d == 1, rank < 1, length == 0, flat along/perp with prior == 0, extreme slopes.
    x1_l = rng.gamma(0.5, 1.0, (120, 1))
    x1_r = rng.gamma(0.5, 2.0, (120, 1)) + 5.0
    m1_l, m1_r = _mk_moments(x1_l, 0), _mk_moments(x1_r, 1)
    l1, ax1 = _direction(m1_l.mean - m1_r.mean)
    v1 = _spread_distance(
        m1_l, m1_r, m1_l.trace() / m1_l.count, m1_r.trace() / m1_r.count,
        (m1_l.quad(ax1), m1_r.quad(ax1)), l1, ax1, 1.0,
        lambda: [x1_l @ ax1, x1_r @ ax1],
        0.1,
    )
    assert math.isfinite(v1) and v1 >= 0.0

    # Zero along-axis variance on one side with prior=0 must fall back safely (not drop to 0).
    flat_l = rng.standard_normal((80, 5))
    flat_l[:, 0] = 0.0
    full_r = rng.standard_normal((80, 5)) * 2.0
    full_r[:, 0] += 10.0
    mf_l, mf_r = _mk_moments(flat_l, 0), _mk_moments(full_r, 1)
    lf, axf = _direction(mf_l.mean - mf_r.mean)
    vf = _spread_distance(
        mf_l, mf_r, mf_l.trace() / mf_l.count, mf_r.trace() / mf_r.count,
        (mf_l.quad(axf), mf_r.quad(axf)), lf, axf, 4.0,
        lambda: [flat_l @ axf, full_r @ axf],
        0.0,
    )
    assert math.isfinite(vf) and vf > 0.0

    # Extreme third-moment radial vector must not overflow math.exp(half).
    huge_rad = _Moments(ma.count, ma.mean, ma.scatter, (0,), radial=ax_t * 1e12)
    vh = _spread_distance(
        huge_rad, mb, av_t, bv_t, al_t, len_t, ax_t, rank,
        lambda: [x_a @ ax_t, x_b @ ax_t],
        prior_t,
    )
    assert math.isfinite(vh) and vh >= 0.0

    # Zero length and sub-unit rank stay finite and nonnegative.
    vz = _spread_distance(ma, mb, av_t, bv_t, al_t, 0.0, ax_t, 0.5, lambda: [x_a @ ax_t, x_b @ ax_t], prior_t)
    assert math.isfinite(vz) and vz >= 0.0


@pytest.mark.parametrize("backend", ["python", "native"])
def test_innovation_directional_surplus_matches_dense_and_reduces_xi(backend):
    """When two blocks are elongated along their line of centres (v_along > v), the rank-1
    Sherman-Morrison directional covariance update matches the dense matrix inverse and
    strictly reduces innovation compared to ignoring v_along > v."""
    from scipy import sparse

    rng = np.random.default_rng(77)
    d = 50
    n_each = 60
    # Two adjacent pieces of one curve/tube in 50D isotropic noise:
    # noise across 49 dims keeps frame.rank high (~25), while axis 0 has v_along >> v.
    x0 = rng.standard_normal((n_each, d)) * 0.6
    x1 = rng.standard_normal((n_each, d)) * 0.6
    x0[:, 0] = rng.normal(-2.2, 1.4, n_each)
    x1[:, 0] = rng.normal(+2.2, 1.4, n_each)
    # Add a third isotropic group so the frame's within-group rank stays high (~35)
    # while blocks 0 and 1 are pieces of one elongated group along axis 0.
    x2 = rng.standard_normal((n_each * 4, d)) * 0.8
    x2[:, 1] += 4.0
    x = np.vstack([x0, x1, x2])
    x -= x.mean(0, keepdims=True)
    block = np.array([0] * n_each + [1] * n_each + [2] * (n_each * 4), dtype=np.int32)
    home = np.array([0, 0, 1], dtype=np.int32)
    link = np.array([[10.0, 2.0, 0.5], [2.0, 10.0, 0.5], [0.5, 0.5, 40.0]], dtype=np.float64)
    volume = link.sum(1)

    if backend == "native":
        native = pytest.importorskip("fissure._native._stats")
        from fissure._native import _support

        rows = _support.Rows(x, None, False, pages=False)
        rows.span()
        unit = rows.source.unit
        parts = rows.moments(np.arange(len(x), dtype=np.uint16), block, np.bincount(block).astype(np.int64))
        links = link.copy()
        np.fill_diagonal(links, 0.0)
        blocks = native._Blocks(rows, parts, links, volume)
        frame = blocks.frame(home)
        got = frame.contact(parts[0], parts[1], 0.0, 0.3, 1.0, 1.0, 1.0)
    else:
        from fissure import _stats, _support

        rows = _support.Rows(x)
        unit = rows.unit
        blocks = _stats._Blocks(rows, len(rows.span()), block, np.arange(len(x)), sparse.csr_matrix(link))
        frame = blocks.frame(home)
        got = frame.contact(blocks.parts[0], blocks.parts[1], 0.0, 0.3)

    # Dense reference (including between-group motion of the 2 coarse groups)
    # with and without the rank-1 directional term.
    xs = x / unit
    left, right = np.arange(n_each), np.arange(n_each, 2 * n_each)
    a, b = len(left), len(right)
    n, mass = a + b, a * b / (a + b)
    delta = xs[left].mean(0) - xs[right].mean(0)
    axis = delta / np.linalg.norm(delta)
    scatter = sum((xs[r] - xs[r].mean(0)).T @ (xs[r] - xs[r].mean(0)) for r in (left, right))
    inner = scatter + 2.0 * frame.variance / d * np.eye(d)
    v = inner.trace() / (n * frame.rank)
    v_along = float(axis @ inner @ axis) / n
    assert v_along > 2.5 * v  # confirm strong along-axis surplus

    group = home[block]
    centres = np.stack([xs[group == g].mean(0) for g in range(2)])
    sizes = np.bincount(group)
    table = np.sqrt(sizes)[:, None] * centres
    others = table.T @ table / (len(sizes) - 1)

    round_share = inner.trace() ** 2 / (d * np.sum(inner**2))
    prec_base = np.linalg.inv(v * np.eye(d) + (1.0 - round_share) * others)
    prec_dir = np.linalg.inv(
        v * np.eye(d) + (1.0 - round_share) * ((v_along - v) * np.outer(axis, axis) + others)
    )
    kept = v * prec_base
    fisher = 0.5 * np.trace(kept @ kept)
    entropy = math.log(math.comb(n, b))

    def _xi(prec):
        excess = max(0.0, (mass * float(delta @ prec @ delta)) / kept.trace() - 1.0)
        gain = (n + 1) * math.log1p(excess / (n + 1)) - math.log1p(excess)
        return float(np.logaddexp(0.0, fisher * round_share * gain - entropy)) / mass

    xi_dir = _xi(prec_dir)
    xi_base = _xi(prec_base)
    assert got.innovation == pytest.approx(xi_dir, rel=1e-10, abs=1e-14)
    assert xi_base > 0.0 and got.innovation < xi_base * 0.5


def test_highrank_smooth_curves_50d_merge_and_backend_parity():
    """Smooth 50D curves that previously false-split due to high-rank isotropic xi inflation
    now merge cleanly to K=1 with exact Native CPU == Pure Python parity."""
    for n, seed in [(1200, 4005), (1200, 4017), (600, 4013), (600, 4014), (300, 4017)]:
        x = _gen_smooth_curve_50d(n, seed)
        m = Fissure(device="cpu").fit(x)
        assert m.n_clusters_ == 1, f"50D smooth curve n={n} seed={seed} split into K={m.n_clusters_}"

    # Verify exact Native CPU == Pure Python parity on a previously failing curve.
    x_check = _gen_smooth_curve_50d(600, 4013)
    m_nat = Fissure(device="cpu").fit(x_check)
    m_py = PyFissure(device="cpu").fit(x_check)
    np.testing.assert_array_equal(m_nat.labels_, m_py.labels_)


def test_highrank_signal_guardrails_unequal_variance_and_cone():
    """Ensure two-subspace D_s cap and Sherman-Morrison xi preserve separation on genuine
    unequal-variance clusters (concentric, adjacent, multi-axis 50D), CONE 22103, and 1D."""
    # 1. Concentric 5D 5x unequal-variance Gaussians -> K == 2
    rng = np.random.default_rng(101)
    x_conc = np.vstack([
        rng.standard_normal((800, 5)),
        rng.standard_normal((800, 5)) * 5.0,
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_conc).n_clusters_ == 2

    # 2. Adjacent 15D 3x unequal-variance Gaussians -> K == 2
    rng = np.random.default_rng(102)
    x_adj_1 = rng.standard_normal((800, 15)) * 3.0
    x_adj_1[:, 0] += 8.8
    x_adj = np.vstack([rng.standard_normal((800, 15)), x_adj_1]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_adj).n_clusters_ == 2

    # 3. Touching 50D 5-axis 3x unequal-variance Gaussians -> K == 2
    rng = np.random.default_rng(103)
    scale = np.ones(50, dtype=np.float64)
    scale[:5] = 3.0
    x_50_1 = rng.standard_normal((800, 50)) * scale[None, :]
    x_50_1[:, 0] += 6.0
    x_50 = np.vstack([rng.standard_normal((800, 50)), x_50_1]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_50).n_clusters_ == 2

    # 4. Upstream CONE 22103 -> K >= 2
    g = np.random.default_rng(22103)
    a, b = g.normal(0.0, 1.0, 500), g.normal(10.0, 1.0, 500)
    s0 = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
    t0 = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
    x_cone = np.vstack([
        np.column_stack((a, g.standard_normal((500, 19)) * s0)),
        np.column_stack((b, g.standard_normal((500, 19)) * t0)),
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_cone).n_clusters_ >= 2

    # 5. 1D skewed null (K == 1) and 1D bimodal (K == 2)
    r1 = np.random.default_rng(104)
    assert Fissure(device="cpu").fit(r1.gamma(0.3, 1.0, (1500, 1)).astype(np.float32)).n_clusters_ == 1
    x1_bi = np.vstack([r1.normal(0.0, 1.0, (400, 1)), r1.normal(6.0, 1.0, (400, 1))]).astype(np.float32)
    assert Fissure(device="cpu").fit(x1_bi).n_clusters_ == 2


def test_highrank_five_way_invariance_threads_and_backend_parity(monkeypatch):
    """Verify exact 5-way invariance (shift, scale, rotate, row_perm, col_perm),
    thread-count determinism, and Native CPU == Pure Python parity on an anisotropic
    multi-cluster 20D table that actively exercises both D_s and xi."""
    from fissure._native import _native

    rng = np.random.default_rng(505)
    d = 20
    # 3 clusters with unequal spreads and elongation along different axes
    c0 = rng.standard_normal((350, d))
    c0[:, 0] *= 3.0
    c1 = rng.standard_normal((350, d)) * 2.0
    c1[:, 0] += 15.0
    c2 = rng.standard_normal((350, d)) * 0.7
    c2[:, 1] += 10.0
    x = np.vstack([c0, c1, c2]).astype(np.float64)

    monkeypatch.setattr(_native, "threads", lambda: 1)
    base = Fissure(device="cpu").fit(x)
    assert base.n_clusters_ == 3

    # Native CPU == Pure Python exact parity
    py_model = PyFissure(device="cpu").fit(x)
    np.testing.assert_array_equal(base.labels_, py_model.labels_)

    # Thread-count determinism (1 vs 4 threads)
    monkeypatch.setattr(_native, "threads", lambda: 4)
    t4 = Fissure(device="cpu").fit(x)
    np.testing.assert_array_equal(base.labels_, t4.labels_)
    monkeypatch.setattr(_native, "threads", lambda: 1)

    # 1. Translation (shift)
    shift = rng.normal(0.0, 50.0, size=(1, d))
    m_shift = Fissure(device="cpu").fit(x + shift)
    assert adjusted_rand_score(base.labels_, m_shift.labels_) == 1.0

    # 2. Isotropic scaling
    m_scale = Fissure(device="cpu").fit(x * 137.5)
    assert adjusted_rand_score(base.labels_, m_scale.labels_) == 1.0

    # 3. Orthogonal rotation
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    m_rot = Fissure(device="cpu").fit(x @ q)
    assert adjusted_rand_score(base.labels_, m_rot.labels_) == 1.0

    # 4. Row permutation
    perm_r = rng.permutation(len(x))
    m_row = Fissure(device="cpu").fit(x[perm_r])
    assert adjusted_rand_score(base.labels_[perm_r], m_row.labels_) == 1.0

    # 5. Column permutation
    perm_c = rng.permutation(d)
    m_col = Fissure(device="cpu").fit(np.ascontiguousarray(x[:, perm_c]))
    assert adjusted_rand_score(base.labels_, m_col.labels_) == 1.0


def test_innovation_directional_zero_guards_extreme_v_along():
    """Direct callers with exact spherical scatter (directional == 0) and huge/overflowing
    along-axis variance must not hit 0.0 * inf -> NaN in either backend."""
    from types import SimpleNamespace
    from fissure import _stats as py_stats
    from fissure._native import _stats as nat_stats

    d = 4
    a = b = 10
    axis = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mean_l = np.zeros(d, dtype=np.float64)
    mean_r = -axis.copy()

    # Native _Frame._innovation direct call: deviation == 0 -> directional == 0, sum(along) == inf.
    nat_frame = nat_stats._Frame(
        variance=0.0,
        rank=float(d),
        home=np.array([0, 0], dtype=np.int32),
        volume=np.array([10.0, 10.0], dtype=np.float64),
        origin=np.zeros((2, d), dtype=np.float64),
        root_counts=np.array([math.sqrt(20.0)], dtype=np.float64),
        directions=np.zeros((1, 0), dtype=np.float64),
        power=np.zeros(0, dtype=np.float64),
        axes=np.zeros((0, d), dtype=np.float64),
    )
    nat_left = SimpleNamespace(count=a, mean=mean_l, trace=float(d), members=(0,))
    nat_right = SimpleNamespace(count=b, mean=mean_r, trace=float(d), members=(1,))
    meet_ref = SimpleNamespace(length=1.0, axis=axis, along=[2.0, 2.0], square=4.0 * d, deviation=0.0)
    meet_inf = SimpleNamespace(length=1.0, axis=axis, along=[1e308, 1e308], square=4.0 * d, deviation=0.0)
    xi_nat_ref = nat_frame._innovation(nat_left, nat_right, meet_ref)
    xi_nat_inf = nat_frame._innovation(nat_left, nat_right, meet_inf)
    assert math.isfinite(xi_nat_inf) and xi_nat_inf == pytest.approx(xi_nat_ref, rel=1e-12, abs=1e-12)

    # Pure-Python _Frame.contact direct call: exact isotropic scatter (directional == 0) + overflowing quad.
    class _OverflowAlong(_Moments):
        def quad(self, _axis):
            return 1e308

    eye = np.eye(d, dtype=np.float64)
    py_frame = py_stats._Frame(
        rows=SimpleNamespace(data=np.zeros((20, d), dtype=np.float64)),
        variance=0.0,
        rank=float(d),
        home=np.array([0, 0], dtype=np.int32),
        volume=np.array([10.0, 10.0], dtype=np.float64),
        origin=np.zeros((2, d), dtype=np.float64),
        root_counts=np.array([math.sqrt(20.0)], dtype=np.float64),
        directions=np.zeros((1, 0), dtype=np.float64),
        power=np.zeros(0, dtype=np.float64),
        axes=np.zeros((0, d), dtype=np.float64),
    )
    py_l_ref = _Moments(a, mean_l, eye.copy(), (0,), radial=np.zeros(d))
    py_r_ref = _Moments(b, mean_r, eye.copy(), (1,), radial=np.zeros(d))
    py_l_inf = _OverflowAlong(a, mean_l, eye.copy(), (0,), radial=np.zeros(d))
    py_r_inf = _OverflowAlong(b, mean_r, eye.copy(), (1,), radial=np.zeros(d))
    c_py_ref = py_frame.contact(py_l_ref, py_r_ref, 0.0, 0.3)
    c_py_inf = py_frame.contact(py_l_inf, py_r_inf, 0.0, 0.3)
    assert math.isfinite(c_py_inf.innovation)
    assert c_py_inf.innovation == pytest.approx(c_py_ref.innovation, rel=1e-12, abs=1e-12)
    assert c_py_inf.innovation == pytest.approx(xi_nat_inf, rel=1e-12, abs=1e-12)
