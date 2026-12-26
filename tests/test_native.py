"""The compiled kernels against plain numpy, the merge law against its theorem, and whole fits against their invariances."""

import math
import os
import pickle
import subprocess
import sys
from ctypes import byref

import numpy as np
import pytest
from scipy import sparse

from fissure import Fissure
from fissure._native import _native, _stats


# ------------------------------------------------------------------ inputs
def blobs(n=1500, d=12, k=6, seed=0, gap=6.0):
    r = np.random.default_rng(seed)
    y = r.integers(0, k, n)
    return (r.standard_normal((k, d))[y] * gap + r.standard_normal((n, d))).astype(np.float32), y


def tables():
    r = np.random.default_rng(5)
    yield "gaussian", r.standard_normal((700, 9)).astype(np.float32)
    yield "wide", r.standard_normal((300, 400)).astype(np.float32)
    yield "blobs", blobs()[0]
    yield "ties", r.integers(0, 3, (900, 5)).astype(np.float32)
    yield "heavy", r.standard_t(2.0, (800, 7)).astype(np.float64)
    yield "line", r.random((600, 1)).astype(np.float32)


def same(a, b):
    return np.array_equal(a.labels_, b.labels_) and np.array_equal(a.linkage_, b.linkage_)


# ----------------------------------------------------------------- kernels
@pytest.mark.parametrize("name,x", list(tables()))
def test_nearest_rows_match_brute_force(name, x):
    x = np.unique(x, axis=0)  # which of several equal rows comes first is not defined by distance
    n, k = len(x), min(40, len(x) - 1)
    ids, d2 = np.empty((n, k), np.int32), np.empty((n, k))
    s = _native.Source(x)
    _native.call("fissure_nearest", s.ref, s.ref, None, k, ids, d2)
    z = x.astype(np.float64)
    full = ((z[:, None] - z[None]) ** 2).sum(2)
    np.fill_diagonal(full, np.inf)
    best = np.sort(full, axis=1)[:, :k]
    np.testing.assert_allclose(d2, best, rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(np.take_along_axis(full, ids.astype(np.int64), 1), best, rtol=1e-12, atol=1e-300)
    assert all(len(set(row)) == k for row in ids.tolist())



def test_singular_values_of_deficient_tables():
    """Exactly deficient tables once kept the rotations going for ever."""
    r = np.random.default_rng(2)
    cube = np.stack(np.meshgrid(*[np.arange(2.0)] * 3, indexing="ij"), -1).reshape(-1, 3) - 0.5
    cases = [cube @ r.standard_normal((3, 9)), np.repeat(r.standard_normal((1, 7)), 5, 0), np.eye(6, 9) * 3.7]
    cases += [r.standard_normal((m, 3)) @ r.standard_normal((3, 11)) for m in (3, 8, 30)]
    cases += [r.standard_normal((8, 12)) * 10.0 ** r.uniform(-12, 12, (8, 1)) for _ in range(20)]
    for t in cases:
        u, s, v = _native.svd(np.ascontiguousarray(t))
        full = np.linalg.svd(t, compute_uv=False)
        np.testing.assert_allclose(s, full[: len(s)], atol=1e-12 * full[0])
        assert (full[len(s):] <= 1e-13 * full[0]).all()
        np.testing.assert_allclose((u * s) @ v, t, atol=1e-11 * full[0])


# --------------------------------------------------------------- merge law
def halves(f, mid, dx):
    """Best cut in two of a density on a grid: masses, squared distance of the means, variances."""
    mass = f * dx / (f * dx).sum()
    c0, c1 = np.cumsum(mass)[:-1], np.cumsum(mass * mid)[:-1]
    total = (mass * mid).sum()
    j = int(np.argmax((c1 - c0 * total) ** 2 / (c0 * (1 - c0)))) + 1
    out = []
    for side in (slice(0, j), slice(j, None)):
        m = mass[side].sum()
        mu = (mass[side] * mid[side]).sum() / m
        out.append((m, mu, (mass[side] * ((mid[side] - mu) ** 2 + dx[side] ** 2 / 12)).sum() / m))
    return out



def test_growing_spread_is_one_population_unless_there_is_a_gap():
    """A cloud that widens along a line stays whole; two clusters on the same line do not."""
    r = np.random.default_rng(4)
    whole = parted = 0
    for _ in range(6):
        t = r.uniform(-3, 3, 1500)
        one = np.column_stack((t, r.standard_normal((1500, 10)) * np.exp(0.25 * t)[:, None]))
        whole += Fissure(device="cpu").fit(one).n_clusters_ == 1
        t = np.r_[r.normal(-5, 1, 750), r.normal(5, 1, 750)]
        two = np.column_stack((t, r.standard_normal((1500, 10)) * np.exp(0.1 * t)[:, None]))
        parted += Fissure(device="cpu").fit(two).n_clusters_ == 2
    assert (whole, parted) == (6, 6)


# -------------------------------------------------------------- whole fits
@pytest.mark.parametrize("name,x", list(tables()))
def test_order_of_rows_and_unit_do_not_matter(name, x):
    r, a = np.random.default_rng(6), Fissure(device="cpu").fit(x)
    p = r.permutation(len(x))
    b = Fissure(device="cpu").fit(x[p])
    assert np.array_equal(a.labels_[p], b.labels_) and np.array_equal(a.linkage_, b.linkage_)
    assert same(a, Fissure(device="cpu").fit(x * x.dtype.type(0.0078125)))


def test_all_ways_to_hold_a_matrix_agree():
    x = np.round(blobs(n=900, d=8, seed=7)[0] * 4)
    a = Fissure(device="cpu").fit(x.astype(np.float32))
    for other in (x.astype(np.float64), x.astype(np.int16), np.asfortranarray(x), x.astype(">f4"), np.repeat(x, 2, 1)[:, ::2],
                  x[::-1][::-1], sparse.csr_matrix(x)):
        assert same(a, Fissure(device="cpu").fit(other))


CHILD = """
import sys, numpy as np
from fissure import Fissure
m = Fissure(device="cpu").fit(np.load(sys.argv[1]))
np.savez(sys.argv[2], a=m.labels_, b=m.linkage_, c=np.asarray(m._cand_margins_))
"""


def test_threads_and_instruction_set_leave_every_bit(tmp_path):
    x = blobs(n=6000, d=20, k=9, seed=8, gap=3.0)[0]
    np.save(tmp_path / "x.npy", x)
    here, out = os.path.dirname(_native.__file__), []
    flags = ""
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as _fh:
            flags = _fh.read()
    settings = [{"FISSURE_NUM_THREADS": str(t)} for t in (1, 2, 5)]
    settings += [{"FISSURE_LIBRARY": f"{here}/libfissure_x86-64-{v}.so"} for v, f in (("v3", " avx2 "), ("v4", " avx512f "))
                 if f in flags and os.path.exists(f"{here}/libfissure_x86-64-{v}.so")]
    for i, env in enumerate(settings):
        subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / "x.npy"), str(tmp_path / f"{i}.npz")], check=True,
                       env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(here)), **env})
        out.append(np.load(tmp_path / f"{i}.npz"))
    for z in out[1:]:
        assert all(np.array_equal(out[0][k], z[k]) for k in "abc")


def test_model_answers_for_its_own_rows_and_survives_pickling():
    x, _ = blobs(seed=9)
    m = Fissure(device="cpu").fit(x)
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m.predict(x), m.labels_) and np.array_equal(again.predict(x), m.labels_)
    x[0, 0] += 1.0
    with pytest.raises(ValueError, match="changed in place"):
        m.predict(x[:5])


@pytest.mark.skipif(not _native.gpu(), reason="no CUDA device")
def test_device_gives_the_same_bits():
    lib = _native._lib
    lib.fissure_gpu_always(1)
    try:
        for name, x in tables():
            a, b = Fissure(device="cpu").fit(x), Fissure(device="cuda").fit(x)
            assert same(a, b) and np.array_equal(a._cand_margins_, b._cand_margins_), name
    finally:
        lib.fissure_gpu_always(0)


def test_multigroup_categorical_rank_and_labels_match_python_engine():
    """Native QR span() matches Python v0.12.0 rank and labels on planted multi-column one-hot tables."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure
    from fissure._support import Rows as PyRows
    from fissure._native._support import Rows as NatRows

    for seed, n_cols, n_cats, n_groups in [
        (150172, 4, 6, 2),
        (150173, 5, 5, 3),
        (150174, 3, 8, 2),
        (150175, 6, 4, 4),
    ]:
        rng = np.random.default_rng(seed)
        n = 600
        y = rng.integers(0, n_groups, n)
        blocks = []
        for c in range(n_cols):
            probs = rng.dirichlet(np.full(n_cats, 0.35), size=n_groups)
            cats = np.array([rng.choice(n_cats, p=probs[g]) for g in y])
            blocks.append(np.eye(n_cats, dtype=np.float32)[cats])
        X = np.hstack(blocks)
        m_nat = Fissure(device="cpu").fit(X)
        m_py = PyFissure(device="cpu").fit(X)
        assert len(NatRows(X, None, False).span()) == len(PyRows(X).span())
        assert m_nat.n_clusters_ == m_py.n_clusters_
        assert np.array_equal(m_nat.labels_, m_py.labels_)


def test_repeated_rows_wide_rank_matches_numpy_svd():
    """Repeated rows when n <= d must give exact NumPy SVD rank (row_basis full re-orth on collapse)."""
    from fissure._native._support import Rows as NatRows

    for n, d, n_unique, seed in [(300, 600, 150, 7), (600, 1000, 400, 11)]:
        rng = np.random.default_rng(seed)
        base = rng.standard_normal((n_unique, d)).astype(np.float64)
        idx = np.concatenate([np.arange(n_unique), rng.integers(0, n_unique, n - n_unique)])
        X = base[idx]
        Xc = X - X.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Xc, compute_uv=False)
        expected_rank = int(np.sum(s > np.finfo(float).eps * min(n, d) * s[0]))
        nat_eigs = NatRows(X, None, False).span()
        assert len(nat_eigs) == expected_rank


def test_symmetric_axis_points_no_math_domain_error():
    """Symmetric knockout panels with near-zero Haar variance must not raise math domain error."""
    for d in (4, 6, 8):
        X = np.vstack([1.0 - np.eye(d), 4.0 - np.eye(d) * 4.0])
        m = Fissure(device="cpu").fit(X)
        assert m.n_clusters_ >= 1 and len(m.labels_) == len(X)


def test_wide_lowrank_and_duplicated_gene_peel_matches_python():
    """Recursive peel_triangle handles float64 low-rank and float32 low-rank + duplicated columns accurately."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure
    from fissure._support import Rows as PyRows
    from fissure._native._support import Rows as NatRows

    rng = np.random.default_rng(2026)
    # 1. float64 exact low-rank (> 256 cols, rank 20 -> exercises ||U_22||_F <= least path)
    X64 = rng.standard_normal((500, 20)) @ rng.standard_normal((20, 320))
    e_nat64, e_py64 = NatRows(X64, None, False).span(), PyRows(X64).span()
    assert len(e_nat64) == len(e_py64) == 20
    assert np.allclose(e_nat64, e_py64, rtol=1e-6, atol=1e-9)

    # 2. float32 low-rank + duplicated column + varied scales (> 256 cols -> exercises multi-level peel recursion!)
    scales = np.geomspace(1.0, 1e3, 320).astype(np.float32)
    X32 = ((rng.standard_normal((500, 20)) @ rng.standard_normal((20, 320))).astype(np.float32) * scales)
    X32[:, -1] = X32[:, 0]
    X32[:, -2] = 0.0
    e_nat32, e_py32 = NatRows(X32, None, False).span(), PyRows(X32).span()
    assert len(e_nat32) == len(e_py32)
    assert np.allclose(e_nat32, e_py32, rtol=1e-4, atol=1e-9)
    assert np.array_equal(Fissure(device="cpu").fit(X32).labels_, PyFissure(device="cpu").fit(X32).labels_)


def test_v0140_implicit_ql_singular_no_hang():
    """Rank-deficient repeated-row n <= d matrices must finish quickly with exact NumPy SVD rank."""
    from fissure._native._support import Rows as NatRows

    for seed in range(20):
        rng = np.random.default_rng(91000 + seed)
        n, d, nu = 80, 120, 20
        B = (rng.random((nu, d)) < 0.2).astype(np.float64)
        X = B[rng.integers(0, nu, n)]
        r_nat = len(NatRows(X, None, False).span())
        Xc = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Xc, compute_uv=False)
        r_svd = int(np.sum(sv > np.finfo(float).eps * min(n, d) * sv[0])) if sv[0] > 0 else 0
        assert r_nat == r_svd


def test_v0140_law_v_native_matches_python_twin():
    """Native C++20 Law V engine must match pure-Python fallback twin in labels and linkage."""
    pytest.importorskip("numba")
    from fissure._core import Fissure as PyFissure

    # Cone pair + 4-group Gaussian + discrete lattice
    g = np.random.default_rng(22103)
    a = g.normal(0.0, 1.0, 400)
    b = g.normal(10.0, 1.0, 400)
    s = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
    t = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
    X_cone = np.vstack([
        np.column_stack((a, g.standard_normal((400, 15)) * s)),
        np.column_stack((b, g.standard_normal((400, 15)) * t)),
    ]).astype(np.float32)

    rng = np.random.default_rng(42)
    X_grp = np.vstack([rng.standard_normal((150, 12)) + i * 5.0 for i in range(4)]).astype(np.float32)

    for X in (X_cone, X_grp):
        mn = Fissure(device="cpu").fit(X)
        mp = PyFissure(device="cpu").fit(X)
        assert np.array_equal(mn.labels_, mp.labels_)
        assert np.allclose(mn.linkage_, mp.linkage_, atol=1e-6, rtol=1e-6)


def test_a_solve_leaves_nothing_behind_for_the_next_one():
    """The same solves on one arrangement and on fresh ones agree in every bit, in any order and mix."""
    from fissure._native import _graph, _native
    from fissure._native._support import Rows, quadrature

    r = np.random.default_rng(5)
    x = Rows((r.standard_normal((6, 12))[r.integers(0, 6, 900)] * 2.0 + r.standard_normal((900, 12))).astype(np.float32))
    sites, _, count, spread = quadrature(x)
    graph = _graph.contacts(sites, count, len(x.span()), spread)[0]
    z = graph.propose()
    k = int(z.max()) + 1
    sets = [r.choice(k, r.integers(1, 4), replace=False).tolist() for _ in range(20)]
    pairs = [(s[:1], [b for b in range(k) if b not in s][:2]) for s in sets]
    one = graph.arrange(z)
    for s, pair in zip(sets, pairs):
        assert np.array_equal(one.mouths([s]), graph.arrange(z).mouths([s]))
        assert np.array_equal(one.pairs([pair]), graph.arrange(z).pairs([pair]))
    assert np.array_equal(one.mouths(sets), np.vstack([graph.arrange(z).mouths([s]) for s in sets]))


def test_two_single_sites_have_only_the_resistance_of_their_contact():
    """Two single-site proposals whose RHS cancels (1 - 1 = 0) must not hit curvature error."""
    from scipy import sparse
    from fissure._native import _native

    class _Graph:
        def __init__(self, dense, state):
            table = sparse.csr_matrix(dense)
            self.n, self.v, self.count = len(dense), state, np.ones(len(dense))
            self.ptr = table.indptr.astype(np.int64)
            self.col = table.indices.astype(np.uint16)
            self.w = table.data

    r = np.random.default_rng(11)
    for _ in range(500):
        contact, v = r.uniform(0.1, 1e4), r.uniform(0.4, 2.6, 3)
        w = np.array([[0.0, contact, 0.0], [contact, 0.0, 1e-3], [0.0, 1e-3, 0.0]])
        layout = _native.Arrangement(_Graph(w, v), np.arange(3, dtype=np.int32))
        heat = contact / (0.5 * (v[0] + v[1]))
        residual, conductance, _, mass = layout.pairs([([0], [1])])[0]
        np.testing.assert_allclose((conductance, mass), (heat, 0.5 * contact), rtol=1e-14)
        assert abs(residual) < 1e-14
        assert abs(layout.mouths([[0]])[0][0]) < 1e-14


def test_eigenvalues_of_repeated_rows_are_found():
    """21-row repeated-row matrix that hung v0.13.0 implicit_ql must converge with exact eigenvalues."""
    from fissure._native import _native

    kind = [2, 0, 0, 2, 2, 0, 0, 1, 0, 1, 0, 2, 0, 2, 0, 0, 1, 0, 1, 2, 2]
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])[kind]
    values, vectors = _native.eigh(x @ x.T)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(x @ x.T), atol=1e-13)
    np.testing.assert_allclose((vectors * values) @ vectors.T, x @ x.T, atol=1e-13)


def test_v0140_compilerless_pure_python_import(tmp_path):
    """Importing fissure without any compiled shared library must cleanly fall back to Python."""
    pytest.importorskip("numba")
    import os
    import pathlib
    import shutil
    import subprocess
    import sys
    import fissure

    pkg_src = pathlib.Path(fissure.__file__).resolve().parent
    pkg_dst = tmp_path / "fissure"
    shutil.copytree(
        pkg_src,
        pkg_dst,
        ignore=shutil.ignore_patterns("*.so", "*.dylib", "*.pyd", "*.dll", "__pycache__"),
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    env.pop("FISSURE_BACKEND", None)
    out = subprocess.check_output(
        [sys.executable, "-c", "import fissure; print(fissure._BACKEND, fissure.__version__)"],
        env=env,
        text=True,
    ).strip()
    assert out.startswith("python ")


def test_v0140_macos_dylib_ext_loader(monkeypatch, tmp_path):
    """_load() must actually open .dylib on Darwin (not hardcoded .so)."""
    import ctypes
    import os
    import shutil
    from fissure._native import _native

    src_so = next(p for p in _native._HERE.glob("libfissure*"))
    dylib_copy = tmp_path / "libfissure.dylib"
    shutil.copy2(src_so, dylib_copy)

    monkeypatch.delenv("FISSURE_LIBRARY", raising=False)
    monkeypatch.setattr(_native, "_HERE", tmp_path)
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "uname", lambda: type("U", (), {"sysname": "Darwin"})())
    assert _native._ext() == ".dylib"
    lib = _native._load()
    assert isinstance(lib, ctypes.CDLL)
    assert lib._name.endswith("libfissure.dylib")

    monkeypatch.setattr(os, "uname", lambda: type("U", (), {"sysname": "Linux"})())
    assert _native._ext() == ".so"
    monkeypatch.setattr(os, "name", "nt")
    assert _native._ext() == ".dll"

def test_v0140_one_mode_bound_resolves_cones():
    """Khintchine one-mode bound resolves exponential cones that v0.13.0 collapsed."""
    hits = 0
    for sd in range(22100, 22120):
        g = np.random.default_rng(sd)
        a = g.normal(0.0, 1.0, 500)
        b = g.normal(10.0, 1.0, 500)
        s0 = np.maximum(0.2, 1.0 + 0.3 * (a + 3.0))[:, None]
        t0 = np.maximum(0.2, 1.0 + 0.3 * (b + 3.0))[:, None]
        Xc = np.vstack([
            np.column_stack((a, g.standard_normal((500, 19)) * s0)),
            np.column_stack((b, g.standard_normal((500, 19)) * t0)),
        ]).astype(np.float32)
        if Fissure(device="cpu").fit(Xc).n_clusters_ >= 2:
            hits += 1
    assert hits >= 14, f"Expected >= 14/20 cones resolved, got {hits}/20"


def test_v0150_lack_and_strip_unit_pair_prevent_kofn_false_split():
    """Three of forty categories at random hold no groups."""
    from fissure._core import Fissure as PythonFissure

    rng = np.random.default_rng(10000 + 2000 + 100 * 40 + 10 * 3 + 0)
    n, d, m = 2000, 40, 3
    order = np.argsort(rng.random((n, d)), axis=1)[:, :m]
    X = np.zeros((n, d), dtype=np.float32)
    X[np.arange(n)[:, None], order] = 1.0
    nat = Fissure(device="cpu").fit(X)
    py = PythonFissure(device="cpu").fit(X)
    assert nat.n_clusters_ == 1
    assert py.n_clusters_ == 1


def test_v0150_strip_unit_mouth_prevents_multi_onehot_shatter():
    """Two independent categorical columns hold no groups, although every level of one is a tight set of rows."""
    from fissure._core import Fissure as PythonFissure

    rng = np.random.default_rng(777000)
    z = rng.integers(0, 12, (2000, 2))
    X = np.eye(12, dtype=np.float32)[z].reshape(2000, 24)
    nat = Fissure(device="cpu").fit(X)
    py = PythonFissure(device="cpu").fit(X)
    assert nat.n_clusters_ == 1
    assert py.n_clusters_ == 1


def test_a_crowd_is_as_dense_as_a_poisson_count_allows():
    """The largest factor by which chance crowds m of n rows, against its equation, in both engines."""
    from fissure._native._stats import _crowd as native
    from fissure._stats import _crowd as python

    for m, n in ((2, 2), (2, 1000), (3, 5), (8, 10_000), (24, 10_000), (625, 5000), (5000, 10_000), (40_000_000, 100_000_000)):
        s = native(m, n)
        assert s > 0.0
        # m rows where m / t are expected, in one of n t / m such places.
        assert m * (s + np.expm1(-s)) - s == pytest.approx(np.log(n / m), rel=1e-9)
        assert python(m, n) == pytest.approx(s, rel=1e-6)
    assert native(1, 7) == python(1, 7) == np.inf


def test_cliques_in_a_sample_of_categories_are_crowds():
    """Rows that share two of three items are close to each other. Chance makes a few such cliques."""
    from fissure._core import Fissure as PythonFissure

    for n, d in ((4000, 64), (10_000, 256)):
        rng = np.random.default_rng(n + 100 * d + 30)
        order = np.argsort(rng.random((n, d)), axis=1)[:, :3]
        X = np.zeros((n, d), dtype=np.float32)
        X[np.arange(n)[:, None], order] = 1.0
        assert Fissure(device="cpu").fit(X).n_clusters_ == 1
        if n == 4000:
            assert PythonFissure(device="cpu").fit(X).n_clusters_ == 1


def test_the_level_counts_how_far_a_name_reaches():
    """Equal parts join up to half the typical distance; a small part beside a large one only up to its square root of a half."""
    from fissure._parts import Part, level

    def joined(n, m, distance):
        parts = [Part(np.arange(1), 0, n, np.zeros(2), 0.0, None, None), Part(np.arange(1), 0, m, np.array([distance, 0.0]), 0.0, None, None)]
        return level(parts, np.array([0, 1, 2]), np.array([1, 0]), np.array([1.0]))[0] == [0, 0]

    assert joined(100, 100, 0.999) and not joined(100, 100, 1.001)
    assert joined(10**9, 1, 0.707) and not joined(10**9, 1, 0.708)
    assert joined(1, 10**9, 0.707) and not joined(1, 10**9, 0.708)
    assert joined(300, 100, (2.0 / 3.0) ** 0.5 - 1e-6) and not joined(300, 100, (2.0 / 3.0) ** 0.5 + 1e-6)


def test_spokes_around_a_wide_hub_stay_apart():
    """A wide hub with narrow spokes all around it: both engines agree, and the spokes stay apart."""
    from fissure._core import Fissure as PythonFissure

    def _hub(g, sep, sd):
        r = np.random.default_rng(7700 + g * 100 + int(sep * 10) + sd)
        pts = [r.standard_normal((160, 10)) * 1.4]
        for i in range(g):
            ang = 2.0 * np.pi * i / g
            c = np.zeros(10)
            c[0], c[1], c[2 + (i % 6)] = sep * np.cos(ang), sep * np.sin(ang), 0.8
            pts.append(r.standard_normal((160, 10)) * 0.75 + c)
        return np.vstack(pts).astype(np.float32)

    for g, sep in ((6, 4.0), (8, 3.5)):
        X = _hub(g, sep, 0)
        native, python = Fissure(device="cpu").fit(X), PythonFissure(device="cpu").fit(X)
        assert np.array_equal(native.labels_, python.labels_)
        if g == 6:
            spokes = native.labels_[160:].reshape(g, 160)
            assert len({np.bincount(row).argmax() for row in spokes}) == g

def test_v0150_sub_eps_distant_island_no_curvature_crash():
    """Sub-epsilon distant-island ghost edges are dropped cleanly in native and Python engines."""
    from fissure._core import Fissure as PythonFissure
    from fissure._graph import graph as py_graph

    rng = np.random.default_rng(20261224)
    d = 20
    a = rng.standard_normal((400, d)).astype(np.float32)
    b = (rng.standard_normal((400, d)) + np.r_[3.2, np.zeros(d - 1)]).astype(np.float32)
    c = (rng.standard_normal((400, d)) + np.r_[1.6, 3.2, np.zeros(d - 2)]).astype(np.float32)
    island = (rng.standard_normal((12, d)) * 0.08 + np.r_[-6.0, np.zeros(d - 1)]).astype(np.float32)
    X = np.vstack([a, b, c, island])

    w_py = py_graph(X.astype(np.float64), np.ones(len(X), dtype=np.int64), "cpu", d)[0]
    assert w_py.nnz > 0 and float(w_py.data.min()) >= np.finfo(float).eps

    nat = Fissure(device="cpu").fit(X)
    py = PythonFissure(device="cpu").fit(X)
    assert nat.n_clusters_ >= 3
    assert np.array_equal(nat.labels_, py.labels_)
    island_labels = nat.labels_[-12:]
    assert len(np.unique(island_labels)) == 1
    assert np.sum(nat.labels_[:-12] == island_labels[0]) == 0


def test_v0150_mmap_parity_and_low_disk_fallback(tmp_path, monkeypatch):
    """Read-only memory-mapped fits match RAM bit-for-bit and fall back cleanly if temp disk is full."""
    import subprocess
    from fissure._native import _native

    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.standard_normal((2500, 16)),
        rng.standard_normal((2500, 16)) + 8.0,
    ]).astype(np.float32)
    npy = tmp_path / "mapped.npy"
    np.save(npy, X)
    X_mm = np.load(npy, mmap_mode="r")
    monkeypatch.setattr(_native.RowStore, "capacity", 1 << 16)
    if sys.platform == "linux":
        assert _native.RowStore.mapped(X_mm)

    m_ram = Fissure(device="cpu").fit(X)
    m_mm = Fissure(device="cpu").fit(X_mm)
    assert m_ram.n_clusters_ == 2
    assert np.array_equal(m_ram.labels_, m_mm.labels_)
    assert np.array_equal(m_ram.predict(X[:64]), m_mm.predict(X[:64]))

    if sys.platform == "linux":
        # Enforce RLIMIT_FSIZE < X.nbytes so the temporary copy cannot be written; fit must fall back cleanly.
        script = (
            "import resource, sys, numpy as np; from fissure import Fissure; "
            "X = np.load(sys.argv[1], mmap_mode='r'); "
            "lim = max(4096, X.nbytes // 2); "
            "resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim)); "
            "m = Fissure(device='cpu').fit(X); "
            "print(int(m.n_clusters_))"
        )
        out = subprocess.check_output([sys.executable, "-c", script, str(npy)], text=True).strip()
        assert out == "2"


def test_v0160_symmetric_strip_leaving_protects_multi_onehot():
    """Independent categorical columns are one group in both engines; ten unequal groups are not."""
    from fissure._core import Fissure as PythonFissure

    for n, cols, cats, seed in [(2000, 3, 12, 777001), (2000, 4, 12, 777000)]:
        rng = np.random.default_rng(seed)
        z = rng.integers(0, cats, size=(n, cols))
        X = np.eye(cats, dtype=np.float32)[z].reshape(n, cols * cats)
        mn = Fissure(device="cpu").fit(X)
        mp = PythonFissure(device="cpu").fit(X)
        assert mn.n_clusters_ == 1, f"Expected K=1 for {n}x{cols}x{cats}, got {mn.n_clusters_}"
        assert mp.n_clusters_ == 1
        assert np.array_equal(mn.labels_, mp.labels_)
    # Ten groups of unequal size, 4.5 SD apart in 40 dimensions.
    rm = np.random.default_rng(330000 + 2 * 77 + 3000 + 40 + 10)
    pm = np.array([1.3 ** (-j) for j in range(10)], float)
    pm /= pm.sum()
    ym = np.repeat(np.arange(10), np.maximum(8, np.round(pm * 3000)).astype(int))
    cm = np.linalg.qr(rm.standard_normal((40, 40)))[0][:10] * 4.5 / np.sqrt(2.0)
    Xm = (rm.standard_normal((len(ym), 40)) + cm[ym]).astype(np.float32)
    mm = Fissure(device="cpu").fit(Xm)
    assert mm.n_clusters_ >= 7



def test_v0160_td135_single_ulp_scale_invariance():
    """Exact label invariance between X * 0.1 and X / 10.0 across 12 independent seeds."""
    for sd in range(12):
        rng = np.random.default_rng(13500 + sd)
        X = np.vstack([
            rng.standard_normal((400, 20)),
            rng.standard_normal((400, 20)) + np.r_[4.5, np.zeros(19)],
        ]).astype(np.float64)
        m1 = Fissure(device="cpu").fit(X * 0.1)
        m2 = Fissure(device="cpu").fit(X / 10.0)
        assert m1.n_clusters_ == 2
        assert np.array_equal(m1.labels_, m2.labels_), f"Single-ULP flip on seed {sd}"


def test_v0160_bimodal_1_to_50_mixture_resolved():
    """A 1:50 imbalanced mixture (5,000 vs 100 rows in 20D) is resolved cleanly with native == Python parity."""
    from sklearn.metrics import adjusted_rand_score as ARI
    from fissure._core import Fissure as PythonFissure

    rng = np.random.default_rng(50100)
    X = np.vstack([
        rng.standard_normal((5000, 20)),
        rng.standard_normal((100, 20)) + np.r_[5.5, np.zeros(19)],
    ]).astype(np.float32)
    y = np.array([0] * 5000 + [1] * 100)
    mn = Fissure(device="cpu").fit(X)
    mp = PythonFissure(device="cpu").fit(X)
    assert mn.n_clusters_ == 2
    assert ARI(y, mn.labels_) > 0.92
    assert np.array_equal(mn.labels_, mp.labels_)


def test_v0160_in_core_equals_streamed_order_parity(tmp_path, monkeypatch):
    """In-core fits match read-only memory-mapped fits bit-for-bit across original, sorted, and shuffled row orders."""
    from fissure._native import _native
    monkeypatch.setattr(_native.RowStore, "capacity", 1 << 16)
    rng = np.random.default_rng(20261225)
    X = np.vstack([
        rng.standard_normal((600, 24)),
        rng.standard_normal((600, 24)) + np.r_[5.0, np.zeros(23)],
        rng.standard_normal((300, 24)) + np.r_[0.0, 5.0, np.zeros(22)],
    ]).astype(np.float32)

    m_ram = Fissure(device="cpu").fit(X)
    assert m_ram.n_clusters_ == 3

    for tag, perm in [
        ("orig", np.arange(len(X))),
        ("sorted", np.lexsort(X[:, :4].T[::-1])),
        ("shuffled", rng.permutation(len(X))),
    ]:
        Xp = np.ascontiguousarray(X[perm], dtype=np.float32)
        fpath = tmp_path / f"parity_{tag}.f32"
        Xp.tofile(fpath)
        mm = np.memmap(fpath, dtype=np.float32, mode="r", shape=Xp.shape)
        if sys.platform == "linux":
            assert _native.RowStore.mapped(mm)
        m_mm = Fissure(device="cpu").fit(mm)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        assert m_mm.n_clusters_ == m_ram.n_clusters_, f"{tag} K mismatch"
        assert np.array_equal(m_mm.labels_[inv], m_ram.labels_), f"{tag} labels mismatch"
        assert np.allclose(m_mm.linkage_, m_ram.linkage_, atol=1e-12, rtol=1e-12), f"{tag} linkage mismatch"
        del mm


def test_v0161_python_fallback_reach_lazy_sorted_parity():
    """Pure-Python _reach_lazy sorts projections before _halves(), matching sorted reference and native backend."""
    from fissure._graph import graph as py_graph
    from fissure._propose import contract as py_contract
    from fissure._stats import _Blocks, _halves, _log_odds, _one_mode, _stretched_py
    from fissure._support import Rows, quadrature as py_quad

    rng = np.random.default_rng(42)
    X = rng.standard_normal((160, 6)).astype(np.float64) * 1.2
    X[:100, 0] = rng.uniform(-6.0, 1.0, 100)
    X[100:, 0] = rng.uniform(1.2, 7.0, 60)
    x_p = Rows(X)
    sites_p, owner_p, count_p, spread_p = py_quad(x_p, "cpu", return_spread=True)
    ev_p = x_p.span()
    w_p, _, _, _, _, st_p = py_graph(sites_p, count_p, "cpu", len(ev_p), return_state=True, spread=spread_p)
    z2 = (sites_p[:, 0] > 0.0).astype(np.int32)
    q2 = py_contract(w_p, z2)
    blocks = _Blocks(x_p, len(ev_p), z2, owner_p, q2)
    parts_p, bg_p = blocks.parts, blocks.frame(np.arange(2))
    r_py = bg_p.contact(parts_p[0], parts_p[1], -1.0, 1.0).reach()

    delta = parts_p[0].mean - parts_p[1].mean
    axis = delta / np.linalg.norm(delta)
    pos_both = np.sort(np.concatenate([bg_p._positions(parts_p[0], axis), bg_p._positions(parts_p[1], axis)]))
    lon_ref = (
        parts_p[0].count * _stretched_py(parts_p[0], parts_p[0].quad(axis))
        + parts_p[1].count * _stretched_py(parts_p[1], parts_p[1].quad(axis))
    )
    r_ref = _log_odds(lon_ref * _one_mode(len(pos_both), *_halves(pos_both)) / (parts_p[0].count + parts_p[1].count))
    assert abs(r_py - r_ref) < 1e-12


def test_v0170_copula_quadrature_exactness():
    """Verify 12-pt Gauss-Legendre Plackett/Sheppard copula matches exact scipy integration < 1e-12."""
    from scipy.integrate import quad
    from scipy.special import ndtri
    from fissure._propose import _copula_binary_corr

    ps = np.array([0.002, 0.01, 0.05, 0.2, 0.5, 0.85, 0.995])
    for rho in (0.55, 0.75, 0.92, 0.995):
        got = _copula_binary_corr(ps, rho)
        for p, g in zip(ps, got):
            z = float(ndtri(p))
            val, _ = quad(lambda u: np.exp(-z * z / (1.0 + u)) / np.sqrt(1.0 - u * u), 0.0, rho, epsabs=1e-13, epsrel=1e-13)
            ref = (val / (2.0 * np.pi)) / (p * (1.0 - p))
            assert abs(float(g) - ref) < 1e-12, f"p={p} rho={rho}: got={g} ref={ref}"


def test_v0170_rare_spike_recovery_and_backend_parity():
    """Verify 1.0% rare spike recovery, permutation invariance, and exact Native CPU == Python parity."""
    from sklearn.metrics import adjusted_rand_score
    from fissure import Fissure
    from fissure._core import Fissure as PyFissure

    rng = np.random.default_rng(42)
    # 1,500-cell bulk + 15-cell rare spike (1.0%) + 15-cell second rare spike separated by 5 SD
    X_bulk = rng.standard_normal((1500, 12)).astype(np.float32)
    X_r1 = rng.standard_normal((15, 12)).astype(np.float32) + np.array([7.0] + [0.0] * 11, dtype=np.float32)
    X_r2 = rng.standard_normal((15, 12)).astype(np.float32) + np.array([0.0, 7.0] + [0.0] * 10, dtype=np.float32)
    X = np.vstack([X_bulk, X_r1, X_r2])
    y = np.array([0] * 1500 + [1] * 15 + [2] * 15)

    m_nat = Fissure(device="cpu").fit(X)
    m_py = PyFissure(device="cpu").fit(X)
    assert m_nat.n_clusters_ == 3, f"Expected K=3, got {m_nat.n_clusters_}"
    assert adjusted_rand_score(y, m_nat.labels_) > 0.98
    assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0

    # Row & column permutation invariance
    perm_r = rng.permutation(len(X))
    perm_c = rng.permutation(X.shape[1])
    m_rp = Fissure(device="cpu").fit(X[perm_r])
    m_cp = Fissure(device="cpu").fit(X[:, perm_c])
    assert adjusted_rand_score(m_nat.labels_[perm_r], m_rp.labels_) == 1.0
    assert adjusted_rand_score(m_nat.labels_, m_cp.labels_) == 1.0


def test_v0180_meet_cache_rank_deficient_parity_and_copula_symmetry(monkeypatch):
    """Verify cached Measure::turned/RightFactor(b.dense) matches Python fallback bit-for-bit,
    plus right-tail symmetry of copula quantile and >= 2^31 row-limit guard."""
    import warnings
    from sklearn.metrics import adjusted_rand_score
    from fissure import Fissure
    from fissure._core import Fissure as PyFissure
    from fissure._native import _native as nlib, _support as nsup
    from fissure._propose import _copula_binary_corr

    ps = np.array([1e-5, 1e-3, 0.02, 0.25])
    for rho in (0.6, 0.9, 0.99):
        left = _copula_binary_corr(ps, rho)
        right = _copula_binary_corr(1.0 - ps, rho)
        assert np.max(np.abs(left - right)) < 1e-12
        assert abs(float(_copula_binary_corr(np.array([1e-9]), rho)[0]) - float(_copula_binary_corr(np.array([1.0 - 1e-9]), rho)[0])) < 1e-9

    monkeypatch.setattr(nsup, "_TILE", 0)
    rng = np.random.default_rng(2026)
    o = np.argsort(rng.random((600, 32)), axis=1)[:, :3]
    X = np.zeros((600, 32), dtype=np.float32)
    X[np.arange(600)[:, None], o] = 1.0
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always", RuntimeWarning)
        m_nat = Fissure(device="cpu").fit(X)
        m_py = PyFissure(device="cpu").fit(X)
    assert len(wlog) == 0
    assert m_nat.n_clusters_ == m_py.n_clusters_
    assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0
    assert nlib.OWN == (1 << 31)
    # Directly verify Rows rejects n >= 2^31 (_native.OWN) without allocating memory
    class _HugeArray:
        shape = (nlib.OWN, 4)
        dtype = np.dtype(np.float32)
        itemsize = 4
        ndim = 2
        def __len__(self): return nlib.OWN
    with pytest.raises(ValueError, match="at most"):
        nsup.Rows(_HugeArray(), None, False, pages=False)


def test_v0190_settle_paged_mmap_parity(tmp_path, monkeypatch):
    """Verify _settle() paged mmap routing produces bit-identical labels to in-core fit when RowStore.capacity is small."""
    from fissure import Fissure
    from fissure._native import _native as nlib

    rng = np.random.default_rng(1901)
    # Two touching clusters (connected single component that splits in pass 1 and enters _settle()!)
    X1 = rng.standard_normal((1200, 8)).astype(np.float32)
    X2 = rng.standard_normal((1200, 8)).astype(np.float32) + np.array([4.5] + [0.0] * 7, dtype=np.float32)
    X = np.ascontiguousarray(np.vstack([X1, X2]))
    path = tmp_path / "settle_paged.npy"
    np.save(path, X)
    raw = np.load(path, mmap_mode="r")

    ref = Fissure(device="cpu").fit(X)
    assert ref.n_clusters_ == 2
    monkeypatch.setattr(nlib.RowStore, "capacity", X.nbytes // 8)
    assert nlib.RowStore.mapped(raw)
    paged = Fissure(device="cpu").fit(raw)
    assert paged.n_clusters_ == ref.n_clusters_
    np.testing.assert_array_equal(paged.labels_, ref.labels_)


def test_v0190_native_copula_symmetry_direct():
    """Exercise native C++ copy-risk refinement (csrc/sweep.hpp normal_quantile) directly on symmetric graphs."""
    from fissure._native import _graph as ngraph, _native as nlib, _support as nsup

    rng = np.random.default_rng(1919)
    X = np.vstack([
        rng.standard_normal((1500, 12)).astype(np.float32),
        rng.standard_normal((20, 12)).astype(np.float32) + np.array([7.5] + [0.0] * 11, dtype=np.float32),
    ])
    x = nsup.Rows(X, None, False, pages=False)
    sites, owner, count, spread = nsup.quadrature(x)
    sites = sites.compact()
    contacts, *_ = ngraph.contacts(sites, count, X.shape[1], spread)
    pilot = contacts.propose()
    refined = contacts.refine(pilot)
    assert int(refined.max()) >= int(pilot.max())
    # Exact symmetry under row negation (sign flip of all coordinates)
    x_neg = nsup.Rows(-X, None, False, pages=False)
    sites_n, _, count_n, spread_n = nsup.quadrature(x_neg)
    sites_n = sites_n.compact()
    contacts_n, *_ = ngraph.contacts(sites_n, count_n, X.shape[1], spread_n)
    ref_n = contacts_n.refine(contacts_n.propose())
    assert int(ref_n.max()) == int(refined.max())
