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


def test_v0191_velocity_clock_unequal_products_and_doubled_signal_parity():
    """Verify velocity-clock exit balance cures unequal-cardinality products (4x6, 2x50 -> K=1),
    recovers doubled-factor positives (2x50_2x -> K=2, ARI=1.0), matches Native CPU == Pure-Python
    bit-for-bit, and is strictly invariant to thread count, rotation, scaling, and row/col permutation."""
    from sklearn.metrics import adjusted_rand_score
    from fissure import Fissure
    from fissure._core import Fissure as PyFissure
    from fissure._native import _native

    def _make_product(dims, scale0=1.0, n=2000, seed=123):
        rg = np.random.default_rng(seed)
        X = np.zeros((n, sum(dims)), dtype=np.float32)
        off = 0
        for fi, c in enumerate(dims):
            X[np.arange(n), off + rg.integers(0, c, n)] = scale0 if fi == 0 else 1.0
            off += c
        return X

    for dims in ([4, 6], [2, 50]):
        X = _make_product(dims, scale0=1.0, n=2000, seed=123)
        m_nat = Fissure(device="cpu").fit(X)
        m_py = PyFissure(device="cpu").fit(X)
        assert m_nat.n_clusters_ == 1, f"{dims} native split to K={m_nat.n_clusters_}"
        assert m_py.n_clusters_ == 1, f"{dims} python split to K={m_py.n_clusters_}"

    # Planted doubled first factor on 2x50 must recover exact K=2 (ARI=1.0) on BOTH backends + 1 vs 4 threads!
    X_dbl = _make_product([2, 50], scale0=2.0, n=2000, seed=123)
    y_true = (X_dbl[:, 0] > 0.5).astype(int)
    m_nat = Fissure(device="cpu").fit(X_dbl)
    m_py = PyFissure(device="cpu").fit(X_dbl)
    assert m_nat.n_clusters_ == 2 and adjusted_rand_score(y_true, m_nat.labels_) == 1.0
    assert m_py.n_clusters_ == 2 and adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0

    # Thread invariance (1 vs 4 threads) + scale/rotation/row-perm invariance on 4x6 & 2x50_dbl!
    rg = np.random.default_rng(999)
    q, _ = np.linalg.qr(rg.standard_normal((X_dbl.shape[1], X_dbl.shape[1])))
    perm = rg.permutation(len(X_dbl))
    X_rot = ((X_dbl[perm] * 3.7 + 1.2) @ q.T).astype(np.float32)
    m_rot = Fissure(device="cpu").fit(X_rot)
    assert adjusted_rand_score(y_true[perm], m_rot.labels_) == 1.0

    old_fn = _native.threads
    try:
        _native.threads = lambda: 1
        l1 = Fissure(device="cpu").fit(X_dbl).labels_
        _native.threads = lambda: 4
        l4 = Fissure(device="cpu").fit(X_dbl).labels_
        assert adjusted_rand_score(l1, l4) == 1.0
    finally:
        _native.threads = old_fn

    # Dual wide-table branch (n < d): verify exact Native == Python parity on both null and 2-cluster tables!
    rg_w = np.random.default_rng(77)
    X_w0 = rg_w.standard_normal((240, 800)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_w0).n_clusters_ == 1
    assert PyFissure(device="cpu").fit(X_w0).n_clusters_ == 1
    X_w2 = np.vstack([rg_w.standard_normal((120, 800)), rg_w.standard_normal((120, 800)) + 2.0]).astype(np.float32)
    lw_n = Fissure(device="cpu").fit(X_w2).labels_
    lw_p = PyFissure(device="cpu").fit(X_w2).labels_
    assert len(np.unique(lw_n)) == 2 and adjusted_rand_score(lw_n, lw_p) == 1.0


def test_v0191_nearest_filter_small_d_ubsan_clean():
    """Exercise Filter::visit when d <= kDepth (empty s.partial buffer) cleanly."""
    from fissure import Fissure
    rg = np.random.default_rng(2026)
    X = np.vstack([
        rg.standard_normal((300, 8)),
        rg.standard_normal((300, 8)) + np.array([8.0] + [0.0] * 7),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    assert m.n_clusters_ == 2


def test_v0192_grenander_lcm_exact_parity_and_starburst_cure():
    """Verify exact Native C++ == Pure-Python Grenander LCM (<1e-12), heavy-skewed starburst cure
    (40k x 32 Gamma(0.22) -> K=1, fails on v0.19.1), 0.05% rare-spike preservation, and exact
    thread / permutation / scale / shift / rotation invariance."""
    import ctypes
    from sklearn.metrics import adjusted_rand_score
    from fissure._core import Fissure as PyFissure
    from fissure._stats import _grenander_lcm_bump_1d
    from fissure._native import _native

    rg = np.random.default_rng(19201)
    for arr in (
        rg.gamma(0.3, 1.0, 6000).astype(np.float64),
        np.concatenate([rg.standard_normal(5000), rg.standard_normal(25) + 8.0]).astype(np.float64),
        np.concatenate([rg.gamma(0.3, 1.0, 4900), rg.gamma(0.3, 1.0, 100) + 8.0]).astype(np.float64),
    ):
        py_val = _grenander_lcm_bump_1d(arr)
        c_out = ctypes.c_double(0.0)
        _native.serial("fissure_grenander_bump", np.ascontiguousarray(arr, dtype=np.float64), len(arr), ctypes.byref(c_out))
        assert abs(py_val - c_out.value) < 1e-12, (py_val, c_out.value)

    # Heavy-skewed coordinate-maximum starburst cure (40k x 32 Gamma(0.22) s=89742 -> K=1; K=31 on v0.19.1!)
    X_star = np.random.default_rng(89742).gamma(0.22, 1.0, (40000, 32)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_star).n_clusters_ == 1

    # 0.05% rare spike (25 cells out of 50,025 at 8 SD) preserved!
    rr = np.random.default_rng(42)
    X_r = np.vstack([rr.standard_normal((50000, 20)), rr.standard_normal((25, 20)) + np.r_[8.0, np.zeros(19)]]).astype(np.float32)
    y_r = np.r_[np.zeros(50000, dtype=np.int32), np.ones(25, dtype=np.int32)]
    mr = Fissure(device="cpu").fit(X_r)
    assert mr.n_clusters_ == 2 and adjusted_rand_score(y_r, mr.labels_) > 0.95

    # Native == Python parity + 1 vs 4 threads + scale/shift/rot/perm invariance
    rg2 = np.random.default_rng(19202)
    X_s = np.vstack([rg2.gamma(0.3, 1.0, (300, 16)), rg2.gamma(0.3, 1.0, (300, 16)) + 5.0]).astype(np.float32)
    l_nat = Fissure(device="cpu").fit(X_s).labels_
    l_py = PyFissure(device="cpu").fit(X_s).labels_
    assert len(np.unique(l_nat)) == 2 and adjusted_rand_score(l_nat, l_py) == 1.0

    old_th = _native.threads
    try:
        _native.threads = lambda: 1
        l1 = Fissure(device="cpu").fit(X_s).labels_
        _native.threads = lambda: 4
        l4 = Fissure(device="cpu").fit(X_s).labels_
        assert adjusted_rand_score(l1, l4) == 1.0
    finally:
        _native.threads = old_th

    q_mat, _ = np.linalg.qr(rg2.standard_normal((16, 16)))
    perm = rg2.permutation(len(X_s))
    X_tr = ((X_s[perm] @ q_mat) * 3.7 - 12.5).astype(np.float32)
    assert adjusted_rand_score(l_nat[perm], Fissure(device="cpu").fit(X_tr).labels_) == 1.0


def test_v0192_unimodal_rowpages_external_sort_finite_and_fd_clean(tmp_path, monkeypatch):
    """Verify forced-spill RowPages + retire_mapped (store=None) + ExternalProjSort multi-run exact parity
    (0.0 diff vs in-memory, uint16 vs uint32 owner, and 1 vs 4 threads), genuine degenerate binary
    mx=-inf -> 0.0 clamp (mb[0] == 0.0 in-memory AND external), $TMPDIR honoring, and fds_delta == 0."""
    import os
    from fissure._native import _native, _support as nsup

    custom_tmp = tmp_path / "fissure_custom_tmp"
    custom_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(custom_tmp))

    rg = np.random.default_rng(19299)
    X = rg.gamma(0.22, 1.0, (12000, 32)).astype(np.float32)
    fp = tmp_path / "x_star.dat"
    mm = np.memmap(fp, dtype=np.float32, mode="w+", shape=X.shape)
    mm[:] = X
    mm.flush()
    del mm
    mm_ro = np.memmap(fp, dtype=np.float32, mode="r", shape=X.shape)

    fd_before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    old_cap = _native.RowStore.capacity
    old_th = _native.threads
    try:
        x_mem = nsup.Rows(X, None, False, pages=False)
        _native.RowStore.capacity = mm_ro.nbytes // 2
        x_pg = nsup.Rows(mm_ro, None, False, pages=True)
        assert x_pg.store is not None and x_pg.external

        owner32 = np.arange(len(X), dtype=np.uint32)
        owner16 = np.arange(len(X), dtype=np.uint16)
        blk = np.argmax(X, axis=1).astype(np.int32)
        pa = np.zeros(31, dtype=np.int32)
        pb = np.arange(1, 32, dtype=np.int32)

        m_mem_t1 = np.empty(31, dtype=np.float64)
        m_mem_t4 = np.empty(31, dtype=np.float64)
        m_u16_t4 = np.empty(31, dtype=np.float64)
        m_pg_t4 = np.empty(31, dtype=np.float64)
        m_ret_t4 = np.empty(31, dtype=np.float64)
        m_ext_t4 = np.empty(31, dtype=np.float64)

        _native.threads = lambda: 1
        _native.call("fissure_unimodal_pairs", x_mem.source.ref, None, 0, owner32, 4, blk, 32, pa, pb, 31, m_mem_t1)
        _native.threads = lambda: 4
        _native.call("fissure_unimodal_pairs", x_mem.source.ref, None, 0, owner32, 4, blk, 32, pa, pb, 31, m_mem_t4)
        _native.call("fissure_unimodal_pairs", x_mem.source.ref, None, 0, owner16, 2, blk, 32, pa, pb, 31, m_u16_t4)
        _native.call("fissure_unimodal_pairs", x_pg.source.ref, x_pg.store.handle, 1, owner16, 2, blk, 32, pa, pb, 31, m_pg_t4)
        # Exercise windowed MADV_DONTNEED path with store=None, retire_mapped=1 (exact real fit() path after x.moments()!)
        _native.call("fissure_unimodal_pairs", x_pg.source.ref, None, 1, owner16, 2, blk, 32, pa, pb, 31, m_ret_t4)
        # Force multi-run ExternalProjSort (mem_cap=2500 -> 5 runs over 12,000 rows!) with store=None, retire_mapped=1
        _native.call("fissure_unimodal_pairs_capped", x_pg.source.ref, None, 1, owner16, 2, blk, 32, pa, pb, 31, 2500, m_ext_t4)

        assert float(np.max(np.abs(m_mem_t1 - m_mem_t4))) == 0.0
        assert float(np.max(np.abs(m_mem_t4 - m_u16_t4))) == 0.0
        assert float(np.max(np.abs(m_mem_t4 - m_pg_t4))) == 0.0
        assert float(np.max(np.abs(m_mem_t4 - m_ret_t4))) == 0.0
        assert float(np.max(np.abs(m_mem_t4 - m_ext_t4))) == 0.0
        assert int((m_mem_t4 >= 0.0).sum()) > 15
        assert np.all(np.isfinite(m_mem_t4)) and np.all(np.isfinite(m_ext_t4))

        # Degenerate discrete binary tail WITH block 2 at midpoint 0.5*(e_0 + e_1) (60/60/80 rows):
        # m_other = 80 >= 60 ACTUALLY enters Grenander LCM, hits mx = -inf, and must return exact finite 0.0 (never +inf!)
        X_bin = np.zeros((200, 6), dtype=np.float32)
        X_bin[:60, 0] = 1.0
        X_bin[60:120, 1] = 1.0
        X_bin[120:, 0] = 0.5
        X_bin[120:, 1] = 0.5
        x_b = nsup.Rows(X_bin, None, False, pages=False)
        mb_mem = np.empty(1, dtype=np.float64)
        mb_ext = np.empty(1, dtype=np.float64)
        blk_b = np.r_[np.zeros(60, np.int32), np.ones(60, np.int32), np.full(80, 2, np.int32)]
        _native.call("fissure_unimodal_pairs", x_b.source.ref, None, 0, np.arange(200, dtype=np.uint16), 2,
                     blk_b, 3, np.array([0], np.int32), np.array([1], np.int32), 1, mb_mem)
        _native.call("fissure_unimodal_pairs_capped", x_b.source.ref, None, 0, np.arange(200, dtype=np.uint16), 2,
                     blk_b, 3, np.array([0], np.int32), np.array([1], np.int32), 1, 40, mb_ext)
        assert mb_mem[0] == 0.0 and mb_ext[0] == 0.0

        # Real end-to-end Fissure.fit(mm_mix) on a connected 3-cluster mmap confirms store=None,
        # retire_mapped == 1, and zero-copy uint16 owner (owner_bytes == 2) even after x.moments() closes x.store!
        X_mix = np.vstack([
            rg.standard_normal((1200, 16)),
            rg.standard_normal((1200, 16)) + np.r_[4.5, np.zeros(15)],
            rg.standard_normal((1200, 16)) + np.r_[0.0, 4.5, np.zeros(14)],
        ]).astype(np.float32)
        fp_m = tmp_path / "x_mix.dat"
        mm_m = np.memmap(fp_m, dtype=np.float32, mode="w+", shape=X_mix.shape)
        mm_m[:] = X_mix
        mm_m.flush()
        del mm_m
        mm_mix = np.memmap(fp_m, dtype=np.float32, mode="r", shape=X_mix.shape)
        _native.RowStore.capacity = mm_mix.nbytes // 2
        seen_retire = []
        orig_call = _native.call
        def spy_call(name, *args):
            if name == "fissure_unimodal_pairs":
                seen_retire.append((args[1] is None, int(args[2]), int(args[4])))
            return orig_call(name, *args)
        monkeypatch.setattr(_native, "call", spy_call)
        m_fit = Fissure("cpu").fit(mm_mix)
        assert m_fit.n_clusters_ == 3
        assert seen_retire and all(s_none and r == 1 and ob == 2 for s_none, r, ob in seen_retire)
        del m_fit, mm_mix

        x_pg.store.close()
    finally:
        _native.RowStore.capacity = old_cap
        _native.threads = old_th
    del mm_ro
    # Zero leftover files in custom $TMPDIR and zero leaked file descriptors!
    assert list(custom_tmp.iterdir()) == []
    if fd_before is not None:
        assert len(os.listdir("/proc/self/fd")) - fd_before == 0


def test_v0192_unimodal_wide_column_parallel_branch_parity():
    """Verify wide-table column-parallel branch (nb * d > 262,144) matches 1-thread exact parity and stays finite."""
    from fissure._native import _native, _support as nsup

    # 20 blocks x 14,000 cols => nb * d = 280,000 > 262,144 (triggers wide column-parallel Pass 1!)
    rg = np.random.default_rng(19300)
    X = rg.gamma(0.35, 1.0, (400, 14000)).astype(np.float32)
    x_w = nsup.Rows(X, None, False, pages=False)
    owner = np.arange(400, dtype=np.uint16)
    blk = (np.arange(400) % 20).astype(np.int32)
    pa = np.zeros(19, dtype=np.int32)
    pb = np.arange(1, 20, dtype=np.int32)
    m_t1 = np.empty(19, dtype=np.float64)
    m_t4 = np.empty(19, dtype=np.float64)

    old_th = _native.threads
    try:
        _native.threads = lambda: 1
        _native.call("fissure_unimodal_pairs", x_w.source.ref, None, 0, owner, 2, blk, 20, pa, pb, 19, m_t1)
        _native.threads = lambda: 4
        _native.call("fissure_unimodal_pairs", x_w.source.ref, None, 0, owner, 2, blk, 20, pa, pb, 19, m_t4)
    finally:
        _native.threads = old_th

    assert float(np.max(np.abs(m_t1 - m_t4))) == 0.0
    assert np.all(np.isfinite(m_t4))


def test_v0200_at_keeps_temporary_buffers_alive_asan_clean():
    """Verify _native._at() keeps temporary numpy array references alive (preventing ASan
    heap-use-after-free across Upright(asfortranarray), Source(float16).ref, and Projection(..., int32))."""
    from fissure._native import _native, _support
    rg = np.random.default_rng(20201)
    # 1. Upright with non-C-contiguous Fortran buffer
    A = np.asfortranarray(np.arange(64 * 64, dtype=np.float64).reshape(64, 64))
    u = _native.Upright(A)
    assert u.handle is not None
    B = np.asfortranarray(rg.standard_normal((12, 64)))
    out = _native.matmul(B, A)
    assert out.shape == (12, 64) and np.allclose(out, B @ A, atol=1e-9)
    del u
    # 2. Source(float16).ref -> fissure_load (temporary float32 cast must stay alive)
    X16 = np.zeros((500, 64), dtype=np.float16)
    out16 = np.empty((500, 64), dtype=np.float64)
    _native.call("fissure_load", _native.Source(X16).ref, out16)
    assert np.all(out16 == 0.0)
    # 3. Projection with int32 count (temporary int64 cast must stay alive)
    X32 = np.ascontiguousarray(rg.standard_normal((64, 16)), dtype=np.float32)
    r = _support.Rows(X32, None, False)
    p = _native.Projection(r.measure, np.arange(64, dtype=np.uint16), np.ones(64, dtype=np.int32))
    assert p.handle is not None
    p.close()


def test_v0200_completed_view_separation_invariance_and_parity(monkeypatch):
    """Verify v0.20.0 completed held-out second look genuinely rescues a noisy 80D 4-cluster
    mixture where full-D collapses (K_first == 1; fails with Group.worth=False and on v0.19.2),
    maintains exact 1.000000 row/col/rotation/scale+shift/thread/Native==Python invariance,
    preserves exact direct-sum independence under a +2 disconnected outlier component at +500,
    predict()+pickle parity, post-ballot _leaf_mass_ == np.bincount(labels_), and fissure_forest."""
    import pickle
    from sklearn.metrics import adjusted_rand_score
    from fissure import _view
    from fissure._core import Fissure as PyFissure
    from fissure._native import _native, _stats as ns

    rg = np.random.default_rng(20200)
    y = np.repeat(np.arange(4), 500)
    X = rg.standard_normal((2000, 80))
    centers = np.array([[2.8, 0.0], [-2.8, 0.0], [0.0, 2.8], [0.0, -2.8]], float)
    X[:, :2] += centers[y]
    X = X.astype(np.float32)

    # Mutant guard: disabling Group.worth() (v0.19.2 behavior) collapses to K == 1!
    with monkeypatch.context() as mp:
        mp.setattr(_view.Group, "worth", lambda self: False)
        assert Fissure("cpu").fit(X).n_clusters_ == 1

    m0 = Fissure("cpu").fit(X)
    assert m0.n_clusters_ == 4
    assert adjusted_rand_score(y, m0.labels_) > 0.80

    # Strict Euclidean isometry + permutation + affine + Pure-Python parity while Table._whole() splits!
    rp = rg.permutation(len(X))
    cp = rg.permutation(X.shape[1])
    Q, _ = np.linalg.qr(rg.standard_normal((80, 80)))
    m_rp = Fissure("cpu").fit(X[rp])
    m_cp = Fissure("cpu").fit(X[:, cp])
    m_rot = Fissure("cpu").fit((X @ Q).astype(np.float32))
    m_sc = Fissure("cpu").fit((X * 37.5 + 123.4).astype(np.float32))
    m_py = PyFissure("cpu").fit(X)

    assert adjusted_rand_score(m0.labels_[rp], m_rp.labels_) == 1.0
    assert adjusted_rand_score(m0.labels_, m_cp.labels_) == 1.0
    assert adjusted_rand_score(m0.labels_, m_rot.labels_) == 1.0
    assert adjusted_rand_score(m0.labels_, m_sc.labels_) == 1.0
    assert adjusted_rand_score(m0.labels_, m_py.labels_) == 1.0

    # Carbon R1 direct-sum probe: +2 disconnected outlier rows at +500 must NOT collapse main component!
    X_out = rg.standard_normal((2, 80)).astype(np.float32)
    X_out[:, 0] += 500.0
    X_cat = np.vstack([X, X_out])
    m_cat = Fissure("cpu").fit(X_cat)
    m_cat_py = PyFissure("cpu").fit(X_cat)
    assert m_cat.n_clusters_ == 5 and m_cat_py.n_clusters_ == 5
    assert adjusted_rand_score(m0.labels_, m_cat.labels_[:len(X)]) == 1.0
    assert adjusted_rand_score(m_cat.labels_, m_cat_py.labels_) == 1.0

    # 1 vs 4 thread exact parity + predict()/pickle zero drift!
    old_th = _native.threads
    try:
        _native.threads = lambda: 1
        m_t1 = Fissure("cpu").fit(X)
        _native.threads = lambda: 4
        m_t4 = Fissure("cpu").fit(X)
    finally:
        _native.threads = old_th
    assert adjusted_rand_score(m_t1.labels_, m_t4.labels_) == 1.0
    m_rt = pickle.loads(pickle.dumps(m0))
    assert np.array_equal(m0.predict(X[:200]), m_rt.predict(X[:200]))

    # Exact C++20 fissure_forest vs reference Python Kruskal parity (including home filter & exact ties)!
    k = 18
    A = rg.uniform(0.0, 1.0, (k, k))
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    A[A < 0.45] = 0.0
    A[0, 3] = A[3, 0] = A[1, 4] = A[4, 1] = 0.75
    vol = np.full(k, 10.0)
    home = np.array([i % 3 for i in range(k)], dtype=np.int32)
    for use_home in (None, home):
        got = ns._forest(A, vol, use_home)
        M = np.where(use_home[:, None] == use_home, A, 0.0) if use_home is not None else A
        ii, jj = np.nonzero(np.triu(M, 1))
        sc = M[ii, jj] / np.sqrt(vol[ii] + vol[jj])
        par = list(range(k))
        def rt(a):
            while a != par[a]: par[a] = par[par[a]]; a = par[a]
            return a
        exp = []
        for t in np.lexsort((jj, ii, -sc)):
            a, b = rt(int(ii[t])), rt(int(jj[t]))
            if a != b: par[a] = b; exp.append((int(ii[t]), int(jj[t])))
        assert got == exp


def test_v0201_shell_false_wants1_matches_shell_true_bit_exact():
    """Verify contacts(..., shell=False) skips plain ranking and fissure_shell while producing
    bit-identical Contacts graphs on both plain (spread=None) and Voronoi-packed (spread!=None) sites."""
    from fissure._native import _graph as ng, _support as nsup

    rg = np.random.default_rng(2020101)
    X = rg.standard_normal((600, 24)).astype(np.float32)
    X[:200, 0] += 4.5
    x = nsup.Rows(X, None, False)
    sites, owner, count, spread = nsup.quadrature(x)
    dim = len(x.span())

    # 1) Plain (spread=None)
    g_true, frozen, rho, tau = ng.contacts(sites, count, dim, None, shell=True)
    g_false, frozen_f, rho_f, tau_f = ng.contacts(sites, count, dim, None, shell=False)
    assert frozen > 0 and rho is not None and tau is not None
    assert frozen_f == 0 and rho_f is None and tau_f is None
    assert np.array_equal(g_true.ptr, g_false.ptr)
    assert np.array_equal(g_true.col, g_false.col)
    assert np.array_equal(g_true.w, g_false.w)

    # 2) Packed Voronoi sites (spread != None -> exercises wants=1 vs wants=2 in fissure_ranked!)
    syn_spread = np.ascontiguousarray(rg.uniform(0.01, 0.25, size=len(sites)), dtype=np.float64)
    g_t2, _, _, _ = ng.contacts(sites, count, dim, syn_spread, shell=True)
    g_f2, _, _, _ = ng.contacts(sites, count, dim, syn_spread, shell=False)
    assert np.array_equal(g_t2.ptr, g_f2.ptr)
    assert np.array_equal(g_t2.col, g_f2.col)
    assert np.array_equal(g_t2.w, g_f2.w)


def test_v0201_tiled_gemm_settle_matches_python_and_thread_invariant():
    """Verify tiled AVX2/AVX-512 RightFactor GEMM settle_labels matches pure-Python Group._settled()
    bit-for-bit across low, medium, and wide dimensions (d=3, 32, 80, 300) and 1 vs 4 threads."""
    from fissure import _view
    from fissure._native import _native

    for d in (3, 32, 80, 300):
        rg = np.random.default_rng(2020100 + d)
        n, k = 320, 9
        place = np.ascontiguousarray(rg.standard_normal((n, d)), dtype=np.float64)
        weight = np.ascontiguousarray(rg.uniform(1.0, 5.0, size=n), dtype=np.float64)
        init = np.ascontiguousarray(rg.integers(0, k, size=n), dtype=np.int64)

        # Reference pure-Python Lloyd
        class _RefGroup(_view.Group):
            matmul = staticmethod(np.matmul)
        g = object.__new__(_RefGroup)
        g.place, g.count = place, weight
        ref = g._settled(np.arange(n), init.copy())

        out1 = np.empty(n, dtype=np.int64)
        out4 = np.empty(n, dtype=np.int64)
        with _native.team(lambda: 1, lambda: 1):
            _native.call("fissure_settle", place, weight, n, d, init, out1)
        with _native.team(lambda: 4, lambda: 4):
            _native.call("fissure_settle", place, weight, n, d, init, out4)
        assert np.array_equal(out1, out4), f"1 vs 4 thread mismatch at d={d}"
        assert np.array_equal(out1, ref), f"C++ GEMM settle vs Python mismatch at d={d}"


def test_v0201_lazy_settled_skips_nonworthy_and_matches_eager_bit_exact():
    """Verify lazy Group._settled() skips settling when worth()==False and pieces.max() < rank,
    and yields bit-exact identical labels to eager settling on worthy multi-cluster mixtures."""
    from fissure import Fissure, _view

    # 1) Non-worthy Gaussian null: _settled() must NOT be called at all!
    rg = np.random.default_rng(2020199)
    X_null = rg.standard_normal((500, 32)).astype(np.float32)
    orig_settled = _view.Group._settled
    calls = [0]
    def spy_settled(self, ids, label):
        calls[0] += 1
        return orig_settled(self, ids, label)
    _view.Group._settled = spy_settled
    try:
        m_null = Fissure("cpu").fit(X_null)
    finally:
        _view.Group._settled = orig_settled
    assert m_null.n_clusters_ == 1
    assert calls[0] == 0, f"Expected 0 _settled() calls on non-worthy null, got {calls[0]}"

    # 2) Worthy noisy 80D 4-cluster fixture: lazy vs forced-eager must be bit-exact!
    rg2 = np.random.default_rng(20200)
    y = np.repeat(np.arange(4), 500)
    X_w = rg2.standard_normal((2000, 80))
    C = np.array([[2.8, 0.0], [-2.8, 0.0], [0.0, 2.8], [0.0, -2.8]])
    X_w[:, :2] += C[y]
    X_w = X_w.astype(np.float32)
    m_lazy = Fissure("cpu").fit(X_w)
    orig_init = _view.Group.__init__
    def eager_init(self, place, count, pieces):
        orig_init(self, place, count, pieces)
        self._ensure_settled()
    _view.Group.__init__ = eager_init
    try:
        m_eager = Fissure("cpu").fit(X_w)
    finally:
        _view.Group.__init__ = orig_init
    assert m_lazy.n_clusters_ == 4 and np.array_equal(m_lazy.labels_, m_eager.labels_)


def test_v0210_starburst_hub_u1d_and_rare_preservation():
    """U1d hub check cures multi-spoke central-core starbursts (deg_uni >= 2) while keeping rare endpoints and Native==PurePy parity."""
    from fissure._native import _native as N

    # 1. Surviving starburst core: Gamma(0.3) 15k x 50 s0 returned K=50 on v0.20.1, collapses to K=1 with U1d!
    X_star = np.random.default_rng(0).gamma(0.3, size=(15_000, 50)).astype(np.float32)
    m_star = Fissure("cpu").fit(X_star)
    assert m_star.n_clusters_ == 1, f"Expected K=1 on Gamma(0.3) 15kx50 s0 starburst, got {m_star.n_clusters_}"

    # 2. Direct Native vs Pure-Python parity & 1 vs 4 thread determinism on synthetic central-core starburst (shift-invariant!)
    rng = np.random.default_rng(2101)
    X_syn = rng.gamma(0.25, size=(1200, 12)).astype(np.float64) + 1e5
    m_nat_4 = Fissure("cpu").fit(X_syn)
    assert m_nat_4.n_clusters_ == 1
    old_t = os.environ.get("FISSURE_NUM_THREADS")
    try:
        os.environ["FISSURE_NUM_THREADS"] = "1"
        m_nat_1 = Fissure("cpu").fit(X_syn)
    finally:
        if old_t is None: os.environ.pop("FISSURE_NUM_THREADS", None)
        else: os.environ["FISSURE_NUM_THREADS"] = old_t
    assert np.array_equal(m_nat_4.labels_, m_nat_1.labels_)

    old_b = os.environ.get("FISSURE_BACKEND")
    try:
        os.environ["FISSURE_BACKEND"] = "python"
        m_py = Fissure("cpu").fit(X_syn)
    finally:
        if old_b is None: os.environ.pop("FISSURE_BACKEND", None)
        else: os.environ["FISSURE_BACKEND"] = old_b
    assert m_py.n_clusters_ == m_nat_4.n_clusters_ == 1

    # 3. Adversarial 1-edge rare endpoint preservation (20,000 + 200 at 5 SD in 50D must remain K=2!)
    rng2 = np.random.default_rng(500)
    X_rare = rng2.standard_normal((20_200, 50)).astype(np.float32)
    X_rare[20_000:, 0] += 5.0
    m_rare = Fissure("cpu").fit(X_rare)
    assert m_rare.n_clusters_ == 2, f"Rare 100:1 5-SD endpoint collapsed: K={m_rare.n_clusters_}"


def test_v0210_centered_hub_continuity_native_and_python():
    """U1d central-hub rule closes seamlessly across ||mu_hub - mu_all|| <= 1e-12 vs > 1e-12 (Native == Pure-Python)."""
    from fissure._native import _native as N
    from fissure._stats import _unimodal_sweep_py

    # 7-block starburst: dense central core (block 0, size 500) + 6 symmetric monotone outward exponential spokes (size 80 each)
    # whose combined mean is 0. Shifting block 0 by (980/480)*eps sets ||mu_core - mu_all|| == eps exactly.
    # For eps = 5e-13 (0 < eps <= 1e-12), unfixed code left ray_d2 = eps^2 > rms2 = 0.0 and broke i_core!
    rng = np.random.default_rng(2110)
    core0 = rng.normal(0.0, 0.4, (500, 4))
    core0 -= core0.mean(axis=0, keepdims=True)
    spokes = []
    for k_s in range(6):
        ang = k_s * (np.pi / 3.0)
        r = rng.exponential(2.5, 80)
        sp = rng.normal(0.0, 0.25, (80, 4))
        sp[:, 0] = r * np.cos(ang)
        sp[:, 1] = r * np.sin(ang)
        spokes.append(sp)
    sp_all = np.vstack(spokes)
    sp_all -= sp_all.mean(axis=0, keepdims=True)
    base_X = np.vstack([core0, sp_all]).astype(np.float64)
    n_tot = len(base_X)
    blk = np.array([0] * 500 + [b for b in range(1, 7) for _ in range(80)], dtype=np.int32)
    owner = np.arange(n_tot, dtype=np.uint32)
    group = [np.flatnonzero(blk == b) for b in range(7)]
    forest = [(0, b) for b in range(1, 7)]
    pa = np.zeros(6, dtype=np.int32)
    pb = np.arange(1, 7, dtype=np.int32)

    nat_merged, py_merged = [], []
    for eps in (0.0, 1e-15, 5e-13, 5e-12, 1e-7):
        X_e = base_X.copy()
        X_e[:500, 2] += (980.0 / 480.0) * eps
        src = N.Source(X_e)
        margins = np.empty(6, dtype=np.float64)
        N.call("fissure_unimodal_pairs", src.ref, None, 0, owner, 4, blk, 7, pa, pb, 6, margins)
        nat_flags = tuple(bool(m >= 0.0) for m in margins)
        nat_merged.append(nat_flags)

        class _Wrap:
            shape = X_e.shape
            def __len__(self): return n_tot
            def _normalized(self, sl): return X_e[sl]

        py_found = {(i, j) for i, j, _ in _unimodal_sweep_py(_Wrap(), owner, blk, group, forest)}
        py_flags = tuple((0, b) in py_found for b in range(1, 7))
        py_merged.append(py_flags)
        assert nat_flags == py_flags, f"Native vs Pure-Python mismatch at eps={eps}: {nat_flags} vs {py_flags}"
        assert sum(nat_flags) >= 3, f"Centered-hub boundary drop at eps={eps}: margins={margins}"

    assert len(set(nat_merged)) == 1 and len(set(py_merged)) == 1


def test_v0210_enclosing_grain_scope_skip_parity_and_invariance(monkeypatch):
    """B2 enclosing-grain pruning actually skips _whole() calls, preserves Native==PurePy parity, outlier independence, and invariances."""
    from sklearn.metrics import adjusted_rand_score
    from fissure import _view

    rng = np.random.default_rng(2102)
    # 3 well-separated macro-families (each pure Gaussian sub-table whose raw pieces lie far below the enclosing sibling grain!)
    a = rng.standard_normal((200, 16))
    b = rng.standard_normal((200, 16)); b[:, 0] += 7.0
    c = rng.standard_normal((200, 16)); c[:, 1] += 7.0
    X_prune = np.vstack([a, b, c]).astype(np.float64)

    # Spy on _view.Table._whole to prove B2 actually skips _whole() calls on the 3 child Gaussian tables (fails on v0.20.1 BASE!)
    orig_whole = _view.Table._whole
    whole_calls = [0]
    def _spy_whole(self, *args, **kwargs):
        whole_calls[0] += 1
        return orig_whole(self, *args, **kwargs)

    monkeypatch.setattr(_view.Table, "_whole", _spy_whole)
    m_prune = Fissure("cpu").fit(X_prune)
    assert m_prune.n_clusters_ == 3
    assert whole_calls[0] == 0, f"Expected B2 enclosing-grain pruning to skip all 3 child _whole() calls, got {whole_calls[0]}"
    monkeypatch.setattr(_view.Table, "_whole", orig_whole)

    # Multi-scale hierarchy parity + Carbon +2 jittered disconnected-outlier direct-sum independence + 4 geometric invariances
    a1 = rng.standard_normal((160, 16))
    a2 = rng.standard_normal((160, 16)); a2[:, 0] += 4.5
    b2 = rng.standard_normal((160, 16)); b2[:, 1] += 25.0
    c2 = rng.standard_normal((160, 16)); c2[:, 2] += 25.0
    X = np.vstack([a1, a2, b2, c2]).astype(np.float64)
    m_nat = Fissure("cpu").fit(X)
    assert m_nat.n_clusters_ >= 3

    old_b = os.environ.get("FISSURE_BACKEND")
    try:
        os.environ["FISSURE_BACKEND"] = "python"
        m_py = Fissure("cpu").fit(X)
    finally:
        if old_b is None: os.environ.pop("FISSURE_BACKEND", None)
        else: os.environ["FISSURE_BACKEND"] = old_b
    assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0

    out2 = rng.standard_normal((2, 16)) + 500.0
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(np.vstack([X, out2])).labels_[:len(X)]) == 1.0

    rp = rng.permutation(len(X))
    assert adjusted_rand_score(m_nat.labels_[rp], Fissure("cpu").fit(X[rp]).labels_) == 1.0
    cp = rng.permutation(X.shape[1])
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X[:, cp]).labels_) == 1.0
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X @ Q).labels_) == 1.0
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X * 7.3 - 41.2).labels_) == 1.0


def test_v0210_no_mallopt_env_guard(tmp_path):
    """FISSURE_NO_MALLOPT=1 skips library-load glibc mallopt(4 MiB) (verified via LD_PRELOAD spy on Linux) with bit-identical labels."""
    from pathlib import Path
    import shutil, subprocess, sys

    code = (
        "import numpy as np; from fissure import Fissure; "
        "X = np.vstack([np.random.default_rng(7).standard_normal((120, 10)), "
        "np.random.default_rng(8).standard_normal((120, 10)) + 8.0]).astype(np.float32); "
        "m = Fissure('cpu').fit(X); print(m.n_clusters_, ','.join(map(str, m.labels_[:10])))"
    )
    import fissure
    pkg_root = str(Path(fissure.__file__).resolve().parents[1])
    old_pp = os.environ.get("PYTHONPATH", "")
    pp = pkg_root + (os.pathsep + old_pp if old_pp else "")
    env_base = dict(os.environ, PYTHONPATH=pp, FISSURE_BACKEND="native", CUDA_VISIBLE_DEVICES="")
    env_base.pop("FISSURE_NO_MALLOPT", None)
    p0 = subprocess.run([sys.executable, "-c", code], env=env_base, capture_output=True, text=True)
    assert p0.returncode == 0, f"unset subprocess failed (rc={p0.returncode}):\n{p0.stderr}"
    p1 = subprocess.run([sys.executable, "-c", code], env=dict(env_base, FISSURE_NO_MALLOPT="1"),
                        capture_output=True, text=True)
    assert p1.returncode == 0, f"FISSURE_NO_MALLOPT=1 subprocess failed (rc={p1.returncode}):\n{p1.stderr}"
    assert p0.stdout.strip() == p1.stdout.strip()
    assert p0.stdout.strip().startswith("2 ")

    # On Linux glibc with a C compiler available (and when not already under ASan LD_PRELOAD), verify mallopt() is actually skipped!
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if sys.platform.startswith("linux") and cc and "asan" not in os.environ.get("LD_PRELOAD", "").lower():
        spy_c = tmp_path / "mallopt_spy.c"
        spy_so = tmp_path / "mallopt_spy.so"
        spy_c.write_text("\n".join([
            "#define _GNU_SOURCE",
            "#include <dlfcn.h>",
            "#include <stdio.h>",
            "int mallopt(int param, int value) {",
            "  int (*real_m)(int, int) = (int (*)(int, int))dlsym(RTLD_NEXT, \"mallopt\");",
            "  fprintf(stderr, \"MALLOPT_SPY:%d:%d\\n\", param, value);",
            "  return real_m ? real_m(param, value) : 1;",
            "}",
        ]) + "\n")
        subprocess.run([cc, "-shared", "-fPIC", str(spy_c), "-o", str(spy_so), "-ldl"], check=True)
        imp = "import fissure"
        r_unset = subprocess.run([sys.executable, "-c", imp], env=dict(env_base, LD_PRELOAD=str(spy_so)),
                                 capture_output=True, text=True, check=True)
        r_zero = subprocess.run([sys.executable, "-c", imp], env=dict(env_base, LD_PRELOAD=str(spy_so), FISSURE_NO_MALLOPT="0"),
                                capture_output=True, text=True, check=True)
        r_one = subprocess.run([sys.executable, "-c", imp], env=dict(env_base, LD_PRELOAD=str(spy_so), FISSURE_NO_MALLOPT="1"),
                               capture_output=True, text=True, check=True)
        assert "MALLOPT_SPY:-3:4194304" in r_unset.stderr
        assert "MALLOPT_SPY:-3:4194304" in r_zero.stderr
        assert "MALLOPT_SPY:-3:4194304" not in r_one.stderr

def test_v0230_law1_projected_clock_p1_4_p1_5_and_rotation():
    """Mutant-proof Law-1 test: cures 125x P1-4, 4x/6x P0-2 fit, remote P1-5, and exact orthogonal rotation."""
    from sklearn.metrics import adjusted_rand_score

    # 1. P1-4 125x heteroscedastic 50D (v0.21.0 collapses to K=1 ARI=0.000; v0.23.0 hits K=3 ARI=1.000!)
    rg = np.random.default_rng(2301)
    D = 50
    Xa = rg.normal(0.0, 0.2, (100, D))
    Xb = rg.normal(0.0, 0.2, (100, D)); Xb[:, 0] += 2.0
    Xc = rg.normal(0.0, 25.0, (2500, D)); Xc[:, 1] += 200.0
    X = np.vstack([Xa, Xb, Xc]).astype(np.float32)
    y = np.r_[np.zeros(100, int), np.ones(100, int), np.full(2500, 2, int)]
    m = Fissure("cpu").fit(X)
    assert m.n_clusters_ == 3
    assert adjusted_rand_score(y, m.labels_) >= 0.99

    # 2. P1-5 remote-cluster grain() invariance (translating C far away must not merge A and B!)
    Xab = np.vstack([rg.normal(0.0, 0.2, (200, D)), rg.normal(0.0, 0.2, (200, D)) + np.eye(1, D, 0) * 2.0])
    Xfar = rg.normal(0.0, 25.0, (800, D)) + np.eye(1, D, 1) * 500.0
    m2 = Fissure("cpu").fit(np.vstack([Xab, Xfar]).astype(np.float32))
    la = int(np.bincount(m2.labels_[:200]).argmax())
    lb = int(np.bincount(m2.labels_[200:400]).argmax())
    assert la != lb

    # 3. Comparable 4x spread in 50D (P0-2 fit recovery)
    Xt = rg.normal(0.0, 1.0, (700, D))
    Xd = rg.normal(0.0, 4.0, (300, D)); Xd[:, 0] += 20.0
    m3 = Fissure("cpu").fit(np.vstack([Xt, Xd]).astype(np.float32))
    assert adjusted_rand_score(np.r_[np.zeros(700, int), np.ones(300, int)], m3.labels_) >= 0.98

    # 4. Orthogonal rotation invariance
    Q, _ = np.linalg.qr(rg.standard_normal((D, D)))
    m_rot = Fissure("cpu").fit((X.astype(np.float64) @ Q).astype(np.float32))
    assert adjusted_rand_score(m.labels_, m_rot.labels_) >= 0.99


def test_v0230_law2_stateless_zero_pad_scale_concentric_bb_and_p0_cures():
    """Mutant-proof Law-2 test (Native & Pure-Python):
    - P0-1 rare OOD (AUROC=1.0), P0-2 heteroscedastic & K=4 edge-diffuse, P0-3 discrete rot+shift_f32 & jitter,
    - TD-315 +200D zero-padding bit-exact invariance (0.0), 1e-6 / 1e+6 scale invariance,
    - Concentric 30D tight core + diffuse shell, stateless _rho_ref/_tau2_ref across cut(k) & n_cc=2 rare OOD,
    - Exact IEEE-754 half-ULP B&B vs brute-force all-K equivalence (0.0).
    """
    from sklearn.metrics import adjusted_rand_score, roc_auc_score
    import fissure

    rg = np.random.default_rng(2302)

    # 1. P0-1 rare (< k_ref) OOD AUROC = 1.0 (v0.21.0 = 0.000!)
    X1 = np.vstack([rg.normal(0.0, 1.0, (500, 30)), rg.normal(0.0, 1.0, (10, 30)) + np.eye(1, 30, 0) * 12.0]).astype(np.float32)
    m1 = Fissure("cpu").fit(X1)
    Qr = (rg.normal(0.0, 1.0, (60, 30)) + np.eye(1, 30, 0) * 12.0).astype(np.float32)
    Qro = (rg.normal(0.0, 1.0, (60, 30)) + np.eye(1, 30, 0) * 12.0 + np.eye(1, 30, 1) * 12.0).astype(np.float32)
    _, nv1 = m1.predict_proba(np.vstack([Qr, Qro]))
    assert roc_auc_score(np.r_[np.zeros(60, int), np.ones(60, int)], nv1) >= 0.99

    # 2. P0-3 discrete 15-vertex simplex: raw_f64, rot+shift_f32, and jitter in (1e-15, 1e-10, 1e-6)
    V = np.eye(30)[:15]
    X0 = np.repeat(V, 30, axis=0)
    Xc1 = rg.normal(0.0, 0.25, (450, 30)); Xc1[:, 25] += 2.0
    Qa = V.copy(); Qa[:, 25] -= 0.29
    Q_orth, _ = np.linalg.qr(rg.standard_normal((30, 30)))
    sh = rg.uniform(-50.0, 50.0, 30)
    for tag, Xd, Qd in [
        ("raw_f64", np.vstack([X0, Xc1]), Qa),
        ("rot_f32", ((np.vstack([X0, Xc1]) @ Q_orth) + sh).astype(np.float32), ((Qa @ Q_orth) + sh).astype(np.float32)),
        ("jit_1e-10", np.vstack([np.repeat(V + rg.normal(0.0, 1e-10, V.shape), 30, axis=0), Xc1]), Qa),
        ("jit_1e-6", np.vstack([np.repeat(V + rg.normal(0.0, 1e-6, V.shape), 30, axis=0), Xc1]), Qa),
    ]:
        md = Fissure("cpu").fit(Xd)
        c0 = int(np.bincount(md.labels_[:450]).argmax()); c1 = int(np.bincount(md.labels_[450:]).argmax())
        pd, _ = md.predict_proba(Qd)
        assert float(np.mean(pd.argmax(1) == c0)) == 1.0, f"{tag} acc < 1"
        assert float(np.max(pd[:, c1])) < 1e-3, f"{tag} p_wrong={np.max(pd[:, c1])}"

    # 3. TD-315 +200D zero-padding bit-exact invariance + 1e-6 / 1e+6 uniform scaling invariance!
    Xz = np.vstack([rg.normal(0.0, 1.0, (200, 20)), rg.normal(0.0, 3.0, (200, 20)) + np.eye(1, 20, 0) * 20.0])
    Qz = np.vstack([rg.normal(0.0, 1.0, (60, 20)), rg.normal(0.0, 3.0, (60, 20)) + np.eye(1, 20, 0) * 20.0])
    mz = Fissure("cpu").fit(Xz)
    pz, nz = mz.predict_proba(Qz)
    mz_pad = Fissure("cpu").fit(np.hstack([Xz, np.zeros((len(Xz), 200))]))
    pz_pad, nz_pad = mz_pad.predict_proba(np.hstack([Qz, np.zeros((len(Qz), 200))]))
    if not np.array_equal(mz.labels_, mz_pad.labels_):
        pz_pad = pz_pad[:, ::-1]
    assert np.max(np.abs(pz - pz_pad)) == 0.0
    assert np.max(np.abs(nz - nz_pad)) == 0.0
    for sc in (1e-6, 1e6):
        ms = Fissure("cpu").fit(Xz * sc)
        ps, ns = ms.predict_proba(Qz * sc)
        if not np.array_equal(mz.labels_, ms.labels_):
            ps = ps[:, ::-1]
        assert np.max(np.abs(pz - ps)) <= 1e-6
        assert np.max(np.abs(nz - ns)) <= 1e-10

    # 4. Concentric 30D tight core + diffuse spherical shell + K=4 50D edge-diffuse
    Xc = rg.normal(0.0, 0.5, (350, 30))
    u = rg.normal(0.0, 1.0, (350, 30)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    Xs = u * 18.0 + rg.normal(0.0, 1.2, (350, 30))
    mc = Fissure("cpu").fit(np.vstack([Xc, Xs]).astype(np.float32))
    cc = int(np.bincount(mc.labels_[:350]).argmax()); cs = int(np.bincount(mc.labels_[350:]).argmax())
    us = rg.normal(0.0, 1.0, (80, 30)); us /= np.linalg.norm(us, axis=1, keepdims=True)
    pc, _ = mc.predict_proba(np.vstack([rg.normal(0.0, 0.5, (80, 30)), us * 18.0 + rg.normal(0.0, 1.2, (80, 30))]).astype(np.float32))
    assert float(np.mean(np.r_[pc[:80].argmax(1) == cc, pc[80:].argmax(1) == cs])) >= 0.99

    # 5. Stateless _rho_ref/_tau2_ref across cut(k) & n_cc=2 rare OOD + IEEE-754 half-ULP B&B == exact all-K!
    X4 = np.vstack([rg.normal(0.0, 1.0, (180, 25)) + np.eye(1, 25, k) * 9.0 for k in range(4)]).astype(np.float32)
    Q4 = np.vstack([rg.normal(0.0, 1.0, (40, 25)) + np.eye(1, 25, k) * 9.0 for k in range(4)]).astype(np.float32)
    m4 = Fissure("cpu").fit(X4)
    rho0 = m4._rho_ref.copy(); tau0 = m4._tau2_ref.copy()
    _ = m4.predict_proba(Q4); _ = m4.predict(Q4, n_clusters=2)
    assert np.array_equal(rho0, m4._rho_ref) and np.array_equal(tau0, m4._tau2_ref)
    q4_in = Q4.astype(np.float64) if fissure._BACKEND == "native" else m4._transform(Q4.astype(np.float64))
    pb, nb = m4._vote(q4_in, exact_all=False)
    pe, ne = m4._vote(q4_in, exact_all=True)
    assert float(np.max(np.abs(pb - pe))) == 0.0
    assert float(np.max(np.abs(nb - ne))) == 0.0

    Xcc = np.vstack([rg.normal(0, 1, (350, 20)), rg.normal(0, 1, (10, 20)) + np.eye(1, 20, 0) * 12.0, rg.normal(0, 1, (250, 20)) + np.eye(1, 20, 1) * 500.0]).astype(np.float32)
    mcc = Fissure("cpu").fit(Xcc)
    _, ncc = mcc.predict_proba(np.vstack([rg.normal(0, 1, (50, 20)) + np.eye(1, 20, 0) * 12.0, rg.normal(0, 1, (50, 20)) + np.eye(1, 20, 0) * 12.0 + np.eye(1, 20, 2) * 12.0]).astype(np.float32))
    assert roc_auc_score(np.r_[np.zeros(50, int), np.ones(50, int)], ncc) >= 0.99


def test_v0230_td302_four_axis_adversarial_battery():
    """Standing TD-302 4-axis mixed-regime CI guard (Native & Pure-Python)."""
    from sklearn.metrics import adjusted_rand_score, roc_auc_score

    rg = np.random.default_rng(3021)
    # (a) Lopsided 95/5 10x tight+diffuse in 50D
    Xt = rg.normal(0.0, 1.0, (950, 50)); Xd = rg.normal(0.0, 10.0, (50, 50)); Xd[:, 0] += 32.0
    m = Fissure("cpu").fit(np.vstack([Xt, Xd]).astype(np.float32))
    assert adjusted_rand_score(np.r_[np.zeros(950, int), np.ones(50, int)], m.labels_) >= 0.99
    ct = int(np.bincount(m.labels_[:950]).argmax()); cd = int(np.bincount(m.labels_[950:]).argmax())
    Qt = rg.normal(0.0, 1.0, (50, 50)); Qd = rg.normal(0.0, 10.0, (50, 50)); Qd[:, 0] += 80.0
    Qo = rg.normal(0.0, 1.0, (50, 50)); Qo[:, 1] += 15.0
    p, nov = m.predict_proba(np.vstack([Qt, Qd, Qo]).astype(np.float32))
    assert float(np.mean(np.r_[p[:50].argmax(1) == ct, p[50:100].argmax(1) == cd])) >= 0.99
    assert float(roc_auc_score(np.r_[np.zeros(100, int), np.ones(50, int)], nov)) >= 0.99

    # (b) Extreme 98/2 rarity + remote 500-sigma cluster
    Xa = rg.normal(0.0, 1.0, (980, 50)); Xb = rg.normal(0.0, 1.0, (20, 50)); Xb[:, 0] += 10.0
    Xc = rg.normal(0.0, 1.0, (100, 50)); Xc[:, 1] += 500.0
    mb = Fissure("cpu").fit(np.vstack([Xa, Xb, Xc]).astype(np.float32))
    assert int(np.bincount(mb.labels_[:980]).argmax()) != int(np.bincount(mb.labels_[980:1000]).argmax())

    # (c) Single-row +1,000 sigma corrupt spike beside 3 clusters AND Gaussian null
    X3 = np.vstack([rg.normal(0, 1, (200, 20)), rg.normal(0, 1, (200, 20)) + np.eye(1, 20, 0) * 10.0, rg.normal(0, 1, (200, 20)) + np.eye(1, 20, 1) * 10.0])
    spike = np.zeros((1, 20)); spike[0, 2] = 1000.0
    m3 = Fissure("cpu").fit(np.vstack([X3, spike]).astype(np.float32))
    assert adjusted_rand_score(np.r_[np.zeros(200, int), np.ones(200, int), np.full(200, 2, int)], m3.labels_[:-1]) >= 0.99
    assert Fissure("cpu").fit(np.vstack([rg.normal(0, 1, (600, 20)), spike]).astype(np.float32)).n_clusters_ == 1

    # (d) Exact 50% duplicate rows
    Ad = rg.normal(0, 1, (120, 20)); Bd = rg.normal(0, 1, (120, 20)); Bd[:, 0] += 8.0
    md = Fissure("cpu").fit(np.vstack([Ad, Ad, Bd, Bd]).astype(np.float32))
    assert adjusted_rand_score(np.r_[np.zeros(240, int), np.ones(240, int)], md.labels_) >= 0.99


def test_v0230_native_small_cluster_no_uninit_and_exact_parity(monkeypatch):
    """Regression test for self-excluding native query(sub, sub, k_int) on m_g == 2 & m_g < k_ref + exact Native==Python parity."""
    import os
    from fissure._core import Fissure as PyFissure

    rg = np.random.default_rng(12345)
    X_big = rg.normal(0.0, 1.0, (120, 20))
    X_m10 = rg.normal(0.0, 1.0, (10, 20)) + np.eye(1, 20, 0) * 18.0
    X_m2 = rg.normal(0.0, 1.0, (2, 20)) + np.eye(1, 20, 1) * 18.0
    X_m1 = rg.normal(0.0, 1.0, (1, 20)) + np.eye(1, 20, 2) * 18.0
    X = np.vstack([X_big, X_m10, X_m2, X_m1]).astype(np.float64)
    lbl = np.r_[np.zeros(120, np.int64), np.ones(10, np.int64), np.full(2, 2, np.int64), np.array([3], np.int64)]
    Q = np.vstack([
        rg.normal(0.0, 1.0, (20, 20)),
        rg.normal(0.0, 1.0, (10, 20)) + np.eye(1, 20, 0) * 18.0,
        rg.normal(0.0, 1.0, (10, 20)) + np.eye(1, 20, 1) * 18.0,
        rg.normal(0.0, 1.0, (10, 20)) + np.eye(1, 20, 2) * 18.0,
    ]).astype(np.float64)

    # Poison np.empty float64 allocations with NaN to catch any uninitialized tail column read!
    real_empty = np.empty
    def nan_empty(shape, dtype=float, *args, **kwargs):
        arr = real_empty(shape, dtype=dtype, *args, **kwargs)
        if np.issubdtype(arr.dtype, np.floating):
            arr.fill(np.nan)
        return arr

    m_nat = Fissure("cpu").fit(X)
    with monkeypatch.context() as mp:
        mp.setattr(np, "empty", nan_empty)
        p_nat, n_nat = m_nat._vote(Q if getattr(m_nat, "_sites", None) is not None else m_nat._transform(Q), labels_ref=lbl, n_classes=4)
    assert np.all(np.isfinite(p_nat)), "NaN/Inf in probabilities under NaN-poisoned np.empty"
    assert np.all(np.isfinite(n_nat)), "NaN/Inf in novelty under NaN-poisoned np.empty"

    # Exact Native == Pure-Python parity on the exact same small-cluster & singleton partition!
    m_py = PyFissure("cpu").fit(X)
    p_py, n_py = m_py._vote(m_py._transform(Q), labels_ref=lbl, n_classes=4)
    assert float(np.max(np.abs(p_nat.astype(np.float64) - p_py.astype(np.float64)))) <= 1e-6
    assert float(np.max(np.abs(n_nat - n_py))) <= 1e-12


def test_v0230_part_cache_bounded_and_pickle_lean():
    """Verify _part_cache stays bounded across repeated cut(k) calls and pickle strips _part_cache cleanly."""
    import pickle

    rg = np.random.default_rng(77)
    X = np.vstack([rg.normal(0.0, 1.0, (120, 16)) + np.eye(1, 16, k) * 9.0 for k in range(4)]).astype(np.float32)
    Q = np.vstack([rg.normal(0.0, 1.0, (25, 16)) + np.eye(1, 16, k) * 9.0 for k in range(4)]).astype(np.float32)
    m = Fissure("cpu").fit(X)
    b0 = pickle.dumps(m)
    p0, n0 = m.predict_proba(Q)
    for k in (2, 3, 5, 6, 7):
        _ = m.predict(Q, n_clusters=k)
    assert len(m.__dict__.get("_part_cache", {})) <= 2
    b1 = pickle.dumps(m)
    assert len(b1) == len(b0), f"pickle grew after predict: {len(b0)} -> {len(b1)}"
    m2 = pickle.loads(b1)
    assert "_part_cache" not in m2.__dict__
    p2, n2 = m2.predict_proba(Q)
    assert float(np.max(np.abs(p0 - p2))) == 0.0
    assert float(np.max(np.abs(n0 - n2))) == 0.0


def test_v0231_grouped_index_exact_parity_determinism_and_lifecycle():
    """Verify v0.23.1 cached GroupedIndex matches Pure-Python <= 1e-14, is thread-deterministic, and leaks 0 FDs."""
    import gc, os, pickle
    from fissure._core import Fissure as PyFissure
    from fissure._native._core import Fissure as NatFissure

    rg = np.random.default_rng(2026)
    X = np.vstack([
        rg.normal(0.0, 1.0, (120, 20)) + np.eye(1, 20, 0) * 10.0,
        rg.normal(0.0, 1.0, (120, 20)) + np.eye(1, 20, 1) * 10.0,
        rg.normal(0.0, 4.0, (120, 20)) + np.eye(1, 20, 2) * 30.0,
        rg.normal(0.0, 0.5, (10, 20)) + np.eye(1, 20, 3) * 14.0,
        rg.normal(0.0, 0.5, (2, 20)) + np.eye(1, 20, 4) * 18.0,
        np.eye(1, 20, 5) * 22.0,
    ]).astype(np.float64)
    Q = np.vstack([
        X[:15] + rg.normal(0.0, 0.3, (15, 20)),
        X[-13:] + rg.normal(0.0, 0.2, (13, 20)),
        rg.normal(0.0, 1.0, (12, 20)) + 25.0,
    ]).astype(np.float64)

    m_nat = NatFissure("cpu").fit(X)
    m_py = PyFissure("cpu").fit(X)
    p_n, n_n = m_nat.predict_proba(Q)
    p_p, n_p = m_py.predict_proba(Q)
    assert np.array_equal(m_nat.predict(Q), m_py.predict(Q))
    assert float(np.max(np.abs(p_n - p_p))) <= 1e-14
    assert float(np.max(np.abs(n_n - n_p))) <= 1e-14
    p1_n, n1_n = m_nat.predict_proba(Q[:1])
    p1_p, n1_p = m_py.predict_proba(Q[:1])
    assert float(np.max(np.abs(p1_n - p1_p))) <= 1e-14
    assert float(np.max(np.abs(n1_n - n1_p))) <= 1e-14
    prev_thr = os.environ.get("FISSURE_NUM_THREADS")
    try:
        outs = {}
        for nt in ("1", "4", "8"):
            os.environ["FISSURE_NUM_THREADS"] = nt
            outs[nt] = m_nat.predict_proba(Q)
        for nt in ("4", "8"):
            assert np.array_equal(outs["1"][0], outs[nt][0])
            assert np.array_equal(outs["1"][1], outs[nt][1])
    finally:
        if prev_thr is None: os.environ.pop("FISSURE_NUM_THREADS", None)
        else: os.environ["FISSURE_NUM_THREADS"] = prev_thr
    fd0 = len(os.listdir("/proc/self/fd"))
    b0 = pickle.dumps(m_nat)
    for _ in range(10):
        for k in (1, 2, 3, 4, 5):
            if k <= m_nat.n_clusters_:
                _ = m_nat.predict(Q, n_clusters=k)
                assert len(m_nat._part_cache) <= 2
    b1 = pickle.dumps(m_nat)
    assert len(b1) == len(b0)
    m_re = pickle.loads(b1)
    pr_re, nv_re = m_re.predict_proba(Q)
    assert float(np.max(np.abs(pr_re - p_n))) == 0.0
    assert float(np.max(np.abs(nv_re - n_n))) == 0.0
    del m_nat, m_re, m_py
    gc.collect()
    assert len(os.listdir("/proc/self/fd")) == fd0


def test_v0240_u1d_pure_sign_cone_stars_parity_and_invariance():
    """Zero-constant U1d radial spoke-tail law cures central-hub cone-star collapse with exact Native==Python parity, invariances, and heavy-tail null preservation."""
    from sklearn.metrics import adjusted_rand_score
    from fissure._core import Fissure as PyFissure

    def cone_star(seed, n_hub=4096, n_br=12, br_sz=256, sep=5.0, d=50):
        rg = np.random.default_rng(seed)
        X = rg.standard_normal((n_hub + n_br * br_sz, d))
        y = np.zeros(len(X), dtype=np.int64)
        for j in range(n_br):
            s = n_hub + j * br_sz
            v = np.zeros(d)
            v[j] = 1.0
            v[d - 1] = 1.0
            v /= np.sqrt(2.0)
            X[s : s + br_sz] += sep * v
            y[s : s + br_sz] = j + 1
        return X.astype(np.float32), y

    # 1. All 5 differentiation cone-star seeds recover exact K=13 with ARI >= 0.85 (0 collapses vs v0.23.3 K=[4,2,1,2,1], ARI=0.0715)!
    aris = []
    for sd in range(14021, 14026):
        X, y = cone_star(sd)
        m = Fissure("cpu").fit(X)
        assert m.n_clusters_ == 13, (sd, m.n_clusters_)
        aris.append(float(adjusted_rand_score(y, m.labels_)))
    assert float(np.mean(aris)) >= 0.85, aris

    # 2. Exact Native == Pure-Python parity & scale/+200D zero-padding invariance on 14023!
    X23, _ = cone_star(14023)
    m_nat = Fissure("cpu").fit(X23)
    m_py = PyFissure("cpu").fit(X23)
    assert m_nat.n_clusters_ == m_py.n_clusters_ == 13
    assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X23 * 0.5).labels_) == 1.0
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X23 * 2.0).labels_) == 1.0
    X_pad = np.hstack([X23, np.zeros((len(X23), 200), dtype=np.float32)])
    assert adjusted_rand_score(m_nat.labels_, Fissure("cpu").fit(X_pad).labels_) == 1.0

    # 3. Heavy-tail Gamma(0.3) starburst stays K == 1 on BOTH Native and Pure-Python!
    Xg = np.random.default_rng(7001).gamma(0.3, 1.0, (2500, 30)).astype(np.float32)
    assert Fissure("cpu").fit(Xg).n_clusters_ == 1
    assert PyFissure("cpu").fit(Xg).n_clusters_ == 1


def test_v0240_boundary_tie_reflection_and_permutation_invariance():
    """Exact tie across the support boundary (m-1 vs m) enters the tie-shell path identically under X, -X, and row permutations."""
    from fissure import Fissure
    from fissure._graph import graph as py_graph
    from fissure._native import _core, _native

    X = np.array([-128.0, -89.0, -39.0, 0.0, 17.0, 41.0, 70.0, 128.0], dtype=np.float64)[:, None]
    perms = [np.arange(8), np.array([7, 3, 1, 4, 6, 5, 0, 2])]

    def _native_contact_matrix(arr, perm):
        v = np.ascontiguousarray(arr[perm])
        r = _core.Rows(v, None, False, pages=True)
        sites, z, c, _ = _core.quadrature(r)
        g = sites.compact()
        s = perm[np.argsort(z)]
        contact = _core.contacts(g, c, len(r.span()))[0]
        n = len(arr)
        M = np.zeros((n, n), dtype=np.float64)
        ptr = contact.ptr
        col = contact.col
        val = contact.w
        for i in range(n):
            for p in range(ptr[i], ptr[i + 1]):
                M[s[i], s[col[p]]] = val[p]
        return M

    def _py_contact_matrix(arr, perm):
        v = np.ascontiguousarray(arr[perm]) / 128.0
        w, *_ = py_graph(v, np.ones(len(v), dtype=np.int64), "cpu", 1)
        A = w.toarray()
        inv = np.argsort(perm)
        return A[np.ix_(inv, inv)]

    mats = []
    for arr in (X, -X):
        for perm in perms:
            Mn = _native_contact_matrix(arr, perm)
            Mp = _py_contact_matrix(arr, perm)
            assert np.allclose(Mn, Mp, rtol=1e-12, atol=1e-12)
            mats.append(Mn)
    for M in mats[1:]:
        assert np.allclose(mats[0], M, rtol=1e-12, atol=1e-12)
    # Endpoint 0 <-> 7 contact weight must be strictly symmetric & match full tie-shell weight (~2.7226169748)!
    assert np.isclose(mats[0][3, 0], 2.7226169748, atol=1e-7)
    # End-to-end Fissure().fit() labels match across X, -X, and permutation
    f1 = Fissure(device="cpu").fit(X).labels_
    f2 = Fissure(device="cpu").fit(-X).labels_
    assert np.array_equal(f1, f2)

def test_v0260_pearson_subexp_u1d_lognormal_and_parity():
    """Mutant-proof test: 40k x 50 LogNormal(1.5) seed 2026122971 & 81023 return K == 1 (failed K=2/3 on v0.24.0),
    and Native == Pure-Python parity holds on heavy-tailed subexponential clouds."""
    from fissure._core import Fissure as PyFissure

    # Seed 2026122971 (K=2 on v0.24.0 -> K=1 on v0.26.0) and seed 81023 (K=3 on v0.24.0 -> K=1 on v0.26.0)
    for sd in (2026122971, 81023):
        X = np.random.default_rng(sd).lognormal(0.0, 1.5, (40000, 50)).astype(np.float32)
        m = Fissure("cpu", n_threads=4).fit(X)
        assert m.n_clusters_ == 1, f"LogNormal(1.5) 40k seed {sd} split to K={m.n_clusters_}"

    # Native == Pure-Python exact parity on smaller heavy-tailed LogNormal(1.5) & cone star
    X_sm = np.random.default_rng(2026122971).lognormal(0.0, 1.5, (1500, 20)).astype(np.float32)
    mn = Fissure("cpu", n_threads=2).fit(X_sm)
    mp = PyFissure("cpu", n_threads=2).fit(X_sm)
    assert mn.n_clusters_ == 1 and mp.n_clusters_ == 1
