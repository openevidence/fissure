"""Independent small dense calculations for the sparse heat comparison."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from fissure._stats import _contour_areas, _interface, _mouth, _pair, _passage, _voltage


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
    best, total, swept, spent = cut, 0.0, 0.0, 0.0
    for j in range(1, count):
        before, after = order[:j], order[j:]
        flow = -current[before].sum()
        width = u[order[j]] - u[order[j - 1]]
        level_mass = density[before].sum() * density[after].sum() / density.sum()
        area = variation[np.ix_(before, after)].sum()
        total += width * flow**2
        swept += area * abs(flow) * width
        spent += abs(flow) * width
        if flow:
            best = min(best, area * level_mass / (flow**4 * mass))
    thinnest, mean, share = _interface(csr_matrix(variation), voltage, current, density, mass, 1 + excess, cut)
    assert thinnest == pytest.approx(best, rel=1e-7)
    assert mean == pytest.approx(swept / spent, rel=1e-7)
    assert share == pytest.approx(total / resistance, rel=1e-7)


def test_passage_weighs_a_gap_by_the_rows_that_cross_it():
    def width(thinnest, mean, rows, share=1.0, total=1000.0):
        # `rows` observations carry equal contacts on either side.
        passed = [np.ones(2 * rows), np.ones(2 * rows)]
        return _passage(thinnest, mean, share, passed, [np.ones(2 * rows)] * 2, total)

    # No passage is narrower than its thinnest contour, however few rows cross.
    assert width(2.0, 1.0, 3) == 2.0 and width(2.0, 1.0, 1000) == 2.0
    # A contour that carries half of the current speaks for a passage twice as wide.
    assert width(0.5, 0.9, 1000, share=0.5) == 0.9
    assert width(0.0, 1.0, 5) == 0.0
    # A gap of one half is chance for a few rows and certain for many.
    widths = [width(0.5, 1.0, m) for m in (2, 10, 30, 100, 1000)]
    assert widths[0] > 0.95 and widths[-1] == pytest.approx(0.5) and np.all(np.diff(widths) <= 0.0)
    # The geometric mean under the odds of a Poisson count, term by term.
    m, u = 30, 2.0
    doubt = 1000.0 / (m * u) * np.exp(-m * (u - 1.0 - np.log(u)))
    assert width(0.5, 1.0, m) == pytest.approx(np.exp(np.log(0.5) / (1.0 + doubt)), rel=1e-12)
