"""Independent small dense calculations for the sparse heat comparison."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from fissure._stats import _background, _contour_areas, _interface, _voltage


def test_series_resistance_below_precision_of_a_vertex_degree():
    # Two unit resistors and a link too weak to change either diagonal.
    # Current injected at the far ends traverses all three in series.
    for conductance in (1.0, 1e-12, 1e-36, 1e-120):
        graph = np.diag([1.0, conductance, 1.0], k=1)
        graph = csr_matrix(graph + graph.T)
        current = np.array([1.0, 0.0, 0.0, -1.0])
        voltage, excess, scale = _voltage(graph, current, 2)
        assert scale == conductance
        assert excess == pytest.approx(2.0 * conductance, rel=1e-12, abs=0)
        assert current @ voltage == pytest.approx(1 + 2 * conductance)
        areas = _contour_areas(graph.indptr, graph.indices, graph.data, np.arange(4))
        np.testing.assert_array_equal(areas, [1.0, conductance, 1.0])


@pytest.mark.parametrize("count,left", [(5, 1), (12, 5), (31, 28)])
def test_voltage_and_contours_match_grounded_dense_solution(count, left):
    rng = np.random.default_rng(794 + count)
    raw = rng.lognormal(size=(count, count))
    energy = raw + raw.T
    np.fill_diagonal(energy, 0)
    density = rng.lognormal(size=count)
    current = density.copy()
    current[:left] /= density[:left].sum()
    current[left:] /= -density[left:].sum()
    laplace = np.diag(energy.sum(axis=1)) - energy
    u = np.r_[np.linalg.solve(laplace[:-1, :-1], current[:-1]), 0.0]
    resistance = current @ u
    voltage, excess, scale = _voltage(csr_matrix(energy), current, left)
    np.testing.assert_allclose(voltage - voltage[-1], u * scale, atol=2e-8)
    assert 1 + excess == pytest.approx(resistance * scale, rel=1e-10)

    variation = np.sqrt(energy)
    cut = variation[:left, left:].sum()
    mass = density[:left].sum() * density[left:].sum() / density.sum()
    order = np.argsort(u)
    best, total = cut, 0.0
    for j in range(1, count):
        before, after = order[:j], order[j:]
        flow = -current[before].sum()
        level_mass = density[before].sum() * density[after].sum() / density.sum()
        total += (u[order[j]] - u[order[j - 1]]) * flow**2
        if flow:
            area = variation[np.ix_(before, after)].sum()
            best = min(best, area * level_mass / (flow**4 * mass))
    actual = _interface(csr_matrix(variation), voltage, current, density, mass, 1 + excess, cut)
    assert actual == pytest.approx(best * resistance / total, rel=1e-7)


def test_quotient_noise_matches_dense_stationary_contrasts():
    """Law V _background produces finite positive variance, rank, and table noise."""
    from fissure._graph import graph
    from fissure._propose import contract, propose
    from fissure._support import Rows, quadrature

    rng = np.random.default_rng(91)
    X = np.vstack([
        rng.standard_normal((120, 6)) * 0.5,
        rng.standard_normal((120, 6)) * 0.5 + np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        rng.standard_normal((120, 6)) * 0.5 + np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0]),
    ]).astype(np.float32)
    xr = Rows(X)
    sites, owner, count = quadrature(xr, "cpu")
    ev = xr.span()
    w, _, _, _, _, state = graph(sites, count, "cpu", len(ev), return_state=True)
    z = propose(w, state)
    q0 = contract(w, z)
    v0 = np.asarray(q0.sum(axis=1)).ravel()
    parts, bg = _background(xr, ev, z, owner, q0, v0, w, state=state)
    assert len(parts) == int(z.max()) + 1
    assert isinstance(bg.local_model, dict) and bg.local_model['km'] >= 1 and bg.variance > 0.0 and bg.rank > 0.0


def test_voltage_exact_symmetry_and_near_balanced_scale_invariance():
    """Exact-symmetry cuts exit cleanly without suppressing near-balanced cuts or internal bottlenecks."""
    n = 7
    # 1. Exact symmetry (injection == boundary up to float64 roundoff): uniform 0.1 crossing on equal-degree blocks
    e_sym = np.ones((2 * n, 2 * n), dtype=np.float64) - np.eye(2 * n)
    e_sym *= 0.1
    inj = np.r_[np.full(n, 1.0 / n), np.full(n, -1.0 / n)]
    for alpha in (1e-60, 1.0, 1e60):
        voltage, excess, scale = _voltage(csr_matrix(alpha * e_sym), inj, n)
        assert excess == 0.0
        assert scale == pytest.approx(alpha * 0.1 * n * n, rel=1e-12, abs=0)
        np.testing.assert_allclose(voltage[:n], 1.0, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(voltage[n:], 0.0, rtol=0.0, atol=1e-15)

    # 2. Near-balanced nonzero cut must NOT be swallowed by the guard and must remain scale-invariant
    e_nb = np.ones((2 * n, 2 * n), dtype=np.float64) - np.eye(2 * n)
    e_nb[0, n] += 1e-3
    e_nb[n, 0] += 1e-3
    lap = np.diag(e_nb.sum(axis=1)) - e_nb
    u = np.r_[np.linalg.solve(lap[:-1, :-1], inj[:-1]), 0.0]
    cut_nb = float(e_nb[:n, n:].sum())
    exact_excess = cut_nb * float(inj @ u) - 1.0
    ref_excess = None
    for alpha in (1e-60, 1.0, 1e60):
        voltage, excess, scale = _voltage(csr_matrix(alpha * e_nb), inj, n)
        assert excess == pytest.approx(exact_excess, rel=1e-6, abs=0)
        assert scale == pytest.approx(alpha * cut_nb, rel=1e-12, abs=0)
        if ref_excess is None:
            ref_excess = excess
        else:
            assert excess == pytest.approx(ref_excess, rel=1e-11, abs=0)

    # 3. Four-node paths with tiny nonzero current at a zero-boundary vertex:
    # must not be suppressed by the exact-symmetry guard (unlike a global norm floor).
    for weights_fn, delta, expected_excess in (
        (lambda d: [1.0, 1.0, 1.0], 2.0**-50, 2.0 * (2.0**-50) ** 2),
        (lambda d: [1.0, 1.0, 1.0], 2.0**-52, 2.0 * (2.0**-52) ** 2),
        (lambda d: [1.0, d * d, 1.0], 2.0**-25, 1.0 + (2.0**-25) ** 2),
        (lambda d: [d * d, d * d, 1.0], 2.0**-50, 2.0),
    ):
        g_bn = np.diag(weights_fn(delta), k=1)
        g_bn = csr_matrix(g_bn + g_bn.T)
        inj_bn = np.array([delta, 0.0, 1.0 - delta, -1.0], dtype=np.float64)
        _, excess_bn, scale_bn = _voltage(g_bn, inj_bn, 3)
        assert scale_bn == pytest.approx(1.0, rel=1e-12, abs=0)
        assert excess_bn == pytest.approx(expected_excess, rel=1e-9, abs=0)
