"""Verify Law V merge-law moments, one-mode bound, spread distance, and scale invariance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fissure._stats import _Moments, _contrasts, _direction, _one_mode, _spread_distance


def _compiled():
    """The compiled counterpart of the module under test, where the library was built."""
    try:
        from fissure._native import _stats
    except ImportError:
        pytest.skip("needs the compiled library")
    return _stats


def _mk_moments(rows: np.ndarray, idx: int = 0) -> _Moments:
    mean = rows.mean(axis=0)
    diff = rows - mean
    r2 = np.einsum("ij,ij->i", diff, diff)
    return _Moments(len(rows), mean, diff.T @ diff, (idx,), radial=diff.T @ r2)


@pytest.mark.parametrize("k,d", [(2, 1), (3, 7), (9, 2), (9, 9), (22, 7)])
def test_contrasts_are_orthonormal_and_free_of_the_intercept(k, d):
    rng = np.random.default_rng(32703 + k + d)
    counts = rng.integers(7, 40, size=k)
    means = rng.normal(size=(k, d))
    means -= np.average(means, axis=0, weights=counts)
    root_counts, directions, power, axes = _contrasts(counts, means)
    assert root_counts.shape == (k,)
    assert directions.shape[0] == k
    if directions.shape[1] > 0:
        np.testing.assert_allclose(directions.T @ directions, np.eye(directions.shape[1]), atol=1e-12)
        np.testing.assert_allclose(directions.T @ root_counts, 0.0, atol=1e-12)
        np.testing.assert_allclose(axes @ axes.T, np.eye(len(axes)), atol=1e-12)
        table = directions * np.sqrt(power * max(1, k - 1)) @ axes
        np.testing.assert_allclose(table, root_counts[:, None] * means, atol=1e-12)
    assert len(power) == directions.shape[1] == len(axes)


def test_one_mode_bound_exact_properties():
    # Identical or unimodal split is never charged (affinity == 1.0)
    assert _one_mode(200, 100, 0.0, 1.0, 1.0) == 1.0
    assert _one_mode(200, 100, 1.0, 1.0, 1.0) == 1.0
    # Well-separated bimodal pair has strictly lower affinity in (0, 1)
    val = _one_mode(200, 100, 36.0, 0.5, 0.5)
    assert math.isfinite(val) and 0.0 < val < 1.0


def test_spread_distance_symmetry_sign_and_scale_invariance():
    rng = np.random.default_rng(902)
    x_l = rng.standard_normal((150, 5))
    x_r = rng.standard_normal((150, 5))
    x_l[:, 0] += 0.5 * np.sum(x_l[:, 1:] ** 2, axis=1)
    m_l, m_r = _mk_moments(x_l, 0), _mk_moments(x_r, 1)
    av, bv = float(m_l.trace() / m_l.count), float(m_r.trace() / m_r.count)
    length, axis = _direction(m_l.mean - m_r.mean)
    along = (m_l.quad(axis), m_r.quad(axis))
    line_fn = lambda: [x_l @ axis, x_r @ axis]
    val = _spread_distance(m_l, m_r, av, bv, along, length, axis, 5.0, line_fn)
    val_swap = _spread_distance(
        m_r, m_l, bv, av, (along[1], along[0]), length, -axis, 5.0,
        lambda: [x_r @ (-axis), x_l @ (-axis)],
    )
    assert math.isfinite(val) and val >= 0.0
    assert abs(val - val_swap) <= 1e-11
    # Scale invariance across 1e-40 .. 1e40
    for sc in (1e-20, 1e20):
        ml_s = _mk_moments(x_l * sc, 0)
        mr_s = _mk_moments(x_r * sc, 1)
        l_s, ax_s = _direction(ml_s.mean - mr_s.mean)
        al_s = (ml_s.quad(ax_s), mr_s.quad(ax_s))
        v_s = _spread_distance(
            ml_s, mr_s, av * sc * sc, bv * sc * sc, al_s, l_s, ax_s, 5.0,
            lambda sc=sc, ax_s=ax_s: [(x_l * sc) @ ax_s, (x_r * sc) @ ax_s],
        )
        assert abs(v_s - val) <= 1e-10


def _innovation(x, left, right, others, prior, rank):
    """What a displacement adds to the motions ``others``, from dense matrices."""
    d, a, b = x.shape[1], len(left), len(right)
    n, mass = a + b, a * b / (a + b)
    delta = x[left].mean(0) - x[right].mean(0)
    scatter = sum((x[r] - x[r].mean(0)).T @ (x[r] - x[r].mean(0)) for r in (left, right))
    inner = scatter + 2.0 * prior / d * np.eye(d)
    v = inner.trace() / n / rank
    round_share = inner.trace() ** 2 / (d * np.sum(inner**2))
    others = others - np.linalg.eigvalsh(others)[0] * np.eye(d)  # what all directions have alike is no surface
    precision = np.linalg.inv(v * np.eye(d) + (1.0 - round_share) * others)
    kept = v * precision
    axis = delta / np.linalg.norm(delta)
    v_along = float(axis @ inner @ axis) / n
    prec_dir = np.linalg.inv(
        v * np.eye(d) + (1.0 - round_share) * (max(0.0, v_along - v) * np.outer(axis, axis) + others)
    )
    lack = max(0.0, 1.0 - v_along / v + 0.0)
    excess = max(0.0, (mass * delta @ prec_dir @ delta - n * lack) / kept.trace() - 1.0)
    gain = (n + 1) * math.log1p(excess / (n + 1)) - math.log1p(excess)
    return np.logaddexp(0.0, 0.5 * np.trace(kept @ kept) * round_share * gain - math.log(math.comb(n, b))) / mass


def _table(seed, k, d, pieces):
    """Rows of ``k`` groups of ``pieces`` blocks each, whose centres vary between and within the groups."""
    r = np.random.default_rng(seed)
    count = r.integers(max(3, d // 2), 40, size=k * pieces)
    centre = np.repeat(r.normal(size=(k, d)) * r.uniform(1.0, 3.0), pieces, axis=0) + r.normal(size=(k * pieces, d))
    block = np.repeat(np.arange(k * pieces), count)
    x = centre[block] + r.normal(size=(len(block), d)) * r.uniform(0.5, 2.0, k * pieces)[block, None] * np.r_[2.0, np.ones(d - 1)]
    return x - x.mean(0), block.astype(np.int32)


def _reach(contacts, volume, size):
    """Share of every group in the reach of each: the walk goes on for as many steps as rows share its visits."""
    chain, out = contacts / volume[:, None], []
    chain = chain + np.diag(1.0 - chain.sum(1))
    for g in range(len(size)):
        steps, seen = 0.0, float(size[g])
        while seen > steps * (1.0 + 1e-12):
            steps = seen
            # Steps on average over an exponential law: sum over t of chain^t steps^t / (1 + steps)^(t + 1).
            share = np.linalg.inv(np.eye(len(size)) + steps * (np.eye(len(size)) - chain))[g]
            seen = 1.0 / np.sum(share**2 / size)
        out.append(share)
    return np.array(out)


@pytest.mark.parametrize("seed,k,d,pieces", [(0, 6, 8, 1), (1, 9, 12, 1), (2, 5, 16, 3), (3, 1, 10, 4), (4, 7, 6, 2), (5, 14, 5, 1), (6, 20, 4, 2)])
@pytest.mark.parametrize("backend", ["python", "native"])
def test_innovation_and_frame_match_dense_matrices(backend, seed, k, d, pieces):
    """The frame of groups follows from the moments of their pieces, and what a displacement
    adds to it from explicit inverses: for whole groups the motions between all others, for
    two pieces of one group the motions between all groups."""
    from scipy import sparse

    x, block = _table(seed, k, d, pieces)
    m, home = k * pieces, np.repeat(np.arange(k), pieces)
    link = np.random.default_rng(seed + 100).uniform(0.1, 1.0, (m, m))
    link = link + link.T
    volume = link.sum(1)
    owner = np.arange(len(x))
    if backend == "native":
        native = _compiled()
        from fissure._native import _support

        rows = _support.Rows(x, None, False, pages=False)
        owner = owner.astype(np.uint16)
        rows.span()
        unit = rows.source.unit
        parts = rows.moments(owner, block, np.bincount(block).astype(np.int64))
        links = link.copy()
        np.fill_diagonal(links, 0.0)
        blocks = native._Blocks(rows, parts, links, volume)
        meet = lambda f, a, b: f.contact(a, b, 0.0, 0.3, 1.0, 1.0, 1.0)
        join = lambda a, b: native._Meeting(a, b).join(a, b)
    else:
        from fissure import _stats, _support

        rows = _support.Rows(x)
        unit = rows.unit
        blocks = _stats._Blocks(rows, len(rows.span()), block, owner, sparse.csr_matrix(link))
        parts = blocks.parts
        meet = lambda f, a, b: f.contact(a, b, 0.0, 0.3)
        join = lambda a, b: a.join(b)
    x = x / unit
    frame = blocks.frame(home)

    group, share = home[block], np.zeros((k, m))
    share[home, np.arange(m)] = 1.0
    size = np.bincount(group)
    centre = np.stack([x[group == g].mean(0) for g in range(k)])
    within = sum((x[group == g] - centre[g]).T @ (x[group == g] - centre[g]) for g in range(k))
    var = np.array([np.mean(np.sum((x[group == g] - centre[g]) ** 2, axis=1)) for g in range(k)])
    q, v = share @ link @ share.T, share @ volume
    step = np.sum((centre[:, None] - centre[None]) ** 2, axis=2)
    prior = (v @ var + 0.5 * np.sum(q * step)) / v.sum()
    assert frame.variance == pytest.approx(prior, rel=1e-10)
    inner = within + prior / d * np.eye(d)
    rank = inner.trace() ** 2 / np.sum(inner**2)
    assert frame.rank == pytest.approx(rank, rel=1e-10)
    table = np.sqrt(size)[:, None] * centre
    np.testing.assert_allclose(frame.origin, (_reach(q, v, size) @ centre)[home], atol=1e-7)

    if pieces > 1:
        left, right = np.flatnonzero(block == 0), np.flatnonzero(block == 1)
        others = table.T @ table / max(1, k - 1)
        got = meet(frame, parts[0], parts[1])
        assert got.innovation == pytest.approx(_innovation(x, left, right, others, prior, rank), rel=1e-9, abs=1e-14)
    if k > 2:
        left, right = np.flatnonzero(group < 2), np.flatnonzero(group == k - 1)
        a, b, c = (_union(join, [parts[i] for i in np.flatnonzero(home == g)]) for g in (0, 1, k - 1))
        step = np.sqrt(len(left) * len(right) / (len(left) + len(right))) * (x[left].mean(0) - x[right].mean(0))
        others = (table.T @ table - np.outer(step, step)) / (k - 1)
        got = meet(frame, join(a, b), c)
        assert got.innovation == pytest.approx(_innovation(x, left, right, others, prior, rank), rel=1e-9, abs=1e-14)


def _union(join, parts):
    whole = parts[0]
    for part in parts[1:]:
        whole = join(whole, part)
    return whole


def _blocks(backend, x, block, link):
    """The blocks of a table with given contacts between them, and the unit of its lengths."""
    from scipy import sparse

    if backend == "native":
        native = _compiled()
        from fissure._native import _support

        rows = _support.Rows(x, None, False, pages=False)
        rows.span()
        parts = rows.moments(np.arange(len(x)).astype(np.uint16), block, np.bincount(block).astype(np.int64))
        return native._Blocks(rows, parts, link - np.diag(np.diag(link)), link.sum(1)), rows.source.unit
    from fissure import _stats, _support

    rows = _support.Rows(x)
    return _stats._Blocks(rows, len(rows.span()), block, np.arange(len(x)), sparse.csr_matrix(link)), rows.unit


@pytest.mark.parametrize("backend", ["python", "native"])
def test_a_remote_population_is_out_of_reach(backend):
    """The surroundings of a group end at a bridge of a few rows; far from it nothing moves."""
    r = np.random.default_rng(8)
    block = np.repeat(np.arange(4), 250).astype(np.int32)
    link = np.array([[90.0, 10.0, 0.0, 0.0], [10.0, 90.0, 1e-6, 0.0], [0.0, 1e-6, 90.0, 10.0], [0.0, 0.0, 10.0, 90.0]])
    levels = []
    for shift in (10.0, 1000.0):
        x = r.normal(size=(1000, 5)) * 0.1
        x[:, 0] += np.array([0.0, 4.0, shift, shift + 4.0])[block]
        blocks, unit = _blocks(backend, x, block, link)
        # Half the typical distance is that to the only other group in reach.
        levels.append(blocks.level(np.arange(4)) * unit**2)
    for level in levels:
        np.testing.assert_allclose(level, 0.25 * 0.1, atol=0.02 * 4.0)
        assert np.all(level < 1.0)


@pytest.mark.parametrize("backend", ["python", "native"])
def test_reach_ends_at_a_bridge_of_a_quarter_row(backend):
    """A group of m rows beside a large table, linked by c contacts of one row: a walk of m s steps leaves with
    probability c s / (1 + c s), and m (1 + c s)^2 rows share its visits. This equals m s only for c <= 1 / 4."""
    m, rest = 20, 20_000
    block = np.repeat(np.arange(2), [m, rest]).astype(np.int32)
    x = np.random.default_rng(3).normal(size=(m + rest, 3)) + 9.0 * block[:, None]
    for c in (0.05, 0.2, 0.3, 2.0):
        link = np.array([[m - c, c], [c, rest - c]])
        blocks, _ = _blocks(backend, x, block, link)
        away = blocks._groups(np.arange(2))[-1][0, 1]
        if c < 0.25:
            s = (1.0 - 2.0 * c - np.sqrt(1.0 - 4.0 * c)) / (2.0 * c * c)
            assert away == pytest.approx(c * s / (1.0 + c * s), rel=0.02)
        else:
            assert away > 0.95


def test_only_what_one_direction_has_beyond_another_explains():
    """The closed form against eigenvectors."""
    beyond = _compiled()._beyond
    rng = np.random.default_rng(8)
    for k in (1, 2, 5, 40):
        for scale in (0.0, 1e-12, 0.1, 1.0):
            for some in (0.5, 1.0):
                kept, added = rng.uniform(0.05, 1.0, k), rng.normal(size=k) * scale * (rng.uniform(size=k) < some)
                greatest = np.linalg.eigvalsh(np.diag(kept) + np.outer(added, added))[-1]
                kept, added = kept / (2.0 * greatest), added / math.sqrt(2.0 * greatest)
                value, vector = np.linalg.eigh(np.diag(kept) + np.outer(added, added))
                diagonal, line = beyond(kept, added)
                expected = vector / (1.0 / value - 1.0 / value[-1] + 1.0) @ vector.T
                np.testing.assert_allclose(np.diag(diagonal) + np.outer(line, line), expected, atol=1e-12)


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize("seed", [0, 2])
def test_a_small_wide_group_is_found_among_groups_that_lie_apart_in_every_direction(backend, seed):
    """Fifty rows next to four thousand. That twelve other groups fill all six dimensions is no reason to join them."""
    core = _core_of(backend)
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(12, 6))
    centre *= 15.0 / np.linalg.norm(centre, axis=1, keepdims=True)
    step = rng.normal(size=6)
    step *= 6.0 / np.linalg.norm(step)
    large, small = rng.normal(size=(4000, 6)), step + rng.normal(size=(50, 6)) * np.r_[3.0, np.ones(5)]
    x = np.vstack([large, small] + [c + rng.normal(size=(300, 6)) for c in centre]).astype(np.float32)
    found = core("cpu", n_threads=2).fit(x).labels_
    own = np.bincount(found[4000:4050]).argmax()
    assert (found[4000:4050] == own).sum() >= 38 and (found == own).sum() <= 70


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize("apart", [1e2, 1e5, 1e8])
def test_groups_at_any_distance_from_each_other_are_told_apart(backend, apart):
    """More groups than dimensions, so far apart that rounding is all that is left of the noise."""
    core = _core_of(backend)
    rng = np.random.default_rng(3)
    centre = rng.normal(size=(9, 4)) * apart
    truth = np.repeat(np.arange(9), 60)
    found = core("cpu", n_threads=2).fit(centre[truth] + rng.normal(size=(540, 4))).labels_
    assert found.max() == 8 and len(set(zip(truth, found))) == 9


def _core_of(backend):
    if backend == "native":
        _compiled()
        from fissure import Fissure
    else:
        from fissure._core import Fissure
    return Fissure
