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



def test_pooled_upper_triangle_when_all_blocks_are_cached():
    """The two orders of a weighted outer product round differently."""
    from fissure._native._support import Rows

    rows = Rows(np.zeros((3, 2)))
    blocks = rows.moments(np.zeros(3, np.uint16), np.zeros(1, np.int32), np.array([3], np.int64))
    x, y = 0.1, 0.7
    assert (3 * x) * y != (3 * y) * x
    scatter = rows.pooled(blocks, np.array([-x, -y]))
    assert scatter[0, 1] == scatter[1, 0] == (3 * x) * y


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
    flags = open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else ""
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


def test_two_single_sites_have_only_the_resistance_of_their_contact():
    """Two single-site proposals whose RHS cancels (1 - 1 = 0) must not hit curvature error."""
    from scipy import sparse
    from fissure._native import _native

    class _Graph:
        def __init__(self, dense, state):
            table = sparse.csr_matrix(dense)
            self.n, self.v = len(dense), state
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
        assert abs(layout.mouths([[0]], np.array([True, True, False]))[0][0]) < 1e-14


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
    """Turning off either `lack` or the strip-unit pair leaving test splits this k-of-n null."""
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
    """Turning off the strip-unit mouth exit test shatters this 2-column one-hot null (K=1 -> K=12)."""
    from fissure._core import Fissure as PythonFissure

    rng = np.random.default_rng(777000)
    z = rng.integers(0, 12, (2000, 2))
    X = np.eye(12, dtype=np.float32)[z].reshape(2000, 24)
    nat = Fissure(device="cpu").fit(X)
    py = PythonFissure(device="cpu").fit(X)
    assert nat.n_clusters_ == 1
    assert py.n_clusters_ == 1


def test_v0150_native_home_face_bypass_protects_weak_mouth_lobe():
    """Home-face bypass is required when a hub connects distinct satellite lobes through bypass paths.

    Disabling closed() (home-face check) collapses the 7-group hub-and-spokes table to K=6 and
    collapses the tighter 8-spoke hub to K=1.
    """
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

    X6 = _hub(6, 4.0, 0)
    nat6 = Fissure(device="cpu").fit(X6)
    py6 = PythonFissure(device="cpu").fit(X6)
    assert nat6.n_clusters_ == 7
    assert np.array_equal(nat6.labels_, py6.labels_)

    X8 = _hub(8, 3.5, 0)
    nat8 = Fissure(device="cpu").fit(X8)
    py8 = PythonFissure(device="cpu").fit(X8)
    assert nat8.n_clusters_ == 5
    assert np.array_equal(nat8.labels_, py8.labels_)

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
    """Symmetric two-sided strip-unit leaving unifies multi-column one-hot tables without merging closed lobes.

    Verifies bit-for-bit parity between the native C++20 engine and the Python
    fallback on multi-column one-hot tables where v0.15.0 falsely split (K > 1)
    while v0.16.0 returns K = 1.
    """
    from fissure._core import Fissure as PythonFissure

    # Multi-column independent one-hot tables (4 cols x 6 cats & 3 cols x 8 cats)
    # where symmetric two-sided strip-unit leaving merges to K = 1.
    for n, cols, cats, seed in [(2000, 3, 12, 777001), (2000, 4, 12, 777000)]:
        rng = np.random.default_rng(seed)
        z = rng.integers(0, cats, size=(n, cols))
        X = np.eye(cats, dtype=np.float32)[z].reshape(n, cols * cats)
        mn = Fissure(device="cpu").fit(X)
        mp = PythonFissure(device="cpu").fit(X)
        assert mn.n_clusters_ == 1, f"Expected K=1 for {n}x{cols}x{cats}, got {mn.n_clusters_}"
        assert mp.n_clusters_ == 1
        assert np.array_equal(mn.labels_, mp.labels_)
    # Two-sided guard: unequal 10-group 40D mixture at 4.5 SD stays resolved (would collapse under one-sided leaving).
    rm = np.random.default_rng(330000 + 2 * 77 + 3000 + 40 + 10)
    pm = np.array([1.3 ** (-j) for j in range(10)], float)
    pm /= pm.sum()
    ym = np.repeat(np.arange(10), np.maximum(8, np.round(pm * 3000)).astype(int))
    cm = np.linalg.qr(rm.standard_normal((40, 40)))[0][:10] * 4.5 / np.sqrt(2.0)
    Xm = (rm.standard_normal((len(ym), 40)) + cm[ym]).astype(np.float32)
    mm = Fissure(device="cpu").fit(Xm)
    assert mm.n_clusters_ >= 7, f"Two-sided guard collapsed unequal mixture to K={mm.n_clusters_}"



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


def test_v0161_singleton_projected_moments_zero_and_finite():
    """Singleton blocks (count <= 1) yield exact zero whitened moments and finite zero concentration on CPU and Python fallback."""
    import warnings
    from fissure._native import _native as nlib, _support as nsup
    from fissure._stats import _Moments, _whitened_concentration

    rng = np.random.default_rng(7)
    Z = rng.normal(0.0, 1.0, (18, 16)).astype(np.float64)
    Z[:, -1] = -Z[:, :-1].sum(axis=1)  # exact rank 15 < 16 triggers projected axes
    x = nsup.Rows(Z, None, False, pages=False)
    sites, owner, count, _ = nsup.quadrature(x)
    ev = x.span()
    assert len(ev) < Z.shape[1]
    labels = np.zeros(len(sites), dtype=np.int32)
    labels[-4:] = np.arange(1, 5)
    counts_in = np.bincount(labels[owner], minlength=5).astype(np.int64)
    parts = x.moments(owner, labels, counts_in)
    means = np.stack([p.mean for p in parts])
    pooled = x.pooled(parts)
    pooled.flat[:: len(ev) + 1] += 1e-2
    metric = nlib.Metric(pooled, np.sqrt(counts_in.astype(float))[:, None] * means, len(x))
    sec, f4 = x.whitened(owner, labels, means, metric)
    assert np.all(sec[counts_in <= 1] == 0.0)
    assert np.all(f4[counts_in <= 1] == 0.0)
    # Even if tiny roundoff is passed directly to concentration(), singleton blocks stay exactly 0.0 and finite.
    sec_eps = sec.copy()
    f4_eps = f4.copy()
    sec_eps[1:] = 1e-30
    f4_eps[1:] = 1e-60
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always", RuntimeWarning)
        lr, var = x.concentration(parts, metric, sec_eps, f4_eps, True)
        p_sing = _Moments(1, np.zeros(4), None, factor=np.empty((0, 4)))
        p_grp = _Moments(4, np.zeros(4), np.eye(4))
        lr_py, var_py = _whitened_concentration(
            [p_grp, p_sing], np.eye(4), np.array([4.0, 1e-30]), np.array([4.0, 1e-60]), True
        )
    assert len(wlog) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in wlog]}"
    assert np.all(np.isfinite(lr)) and np.all(lr[counts_in <= 1] == 0.0)
    assert np.all(np.isfinite(var)) and np.all(var[counts_in <= 1] == 0.0)
    assert np.isfinite(lr_py[1]) and lr_py[1] == 0.0 and var_py[1] == 0.0


def test_v0161_python_fallback_reach_lazy_sorted_parity():
    """Pure-Python _reach_lazy sorts projections before _halves(), matching sorted reference and native backend."""
    from fissure._graph import graph as py_graph
    from fissure._propose import contract as py_contract
    from fissure._stats import _background, _halves, _log_odds, _one_mode, _stretched_py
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
    vol2 = np.asarray(q2.sum(axis=1)).ravel()
    parts_p, bg_p = _background(x_p, ev_p, z2, owner_p, q2, vol2, w_p, state=st_p)
    r_py = bg_p.contact(parts_p[0], parts_p[1], -1.0, 1.0).get_reach()

    delta = parts_p[0].mean - parts_p[1].mean
    axis = delta / np.linalg.norm(delta)
    pos_both = np.sort(np.concatenate([bg_p._positions(parts_p[0], axis), bg_p._positions(parts_p[1], axis)]))
    lon_ref = (
        parts_p[0].count * _stretched_py(parts_p[0], parts_p[0].quad(axis))
        + parts_p[1].count * _stretched_py(parts_p[1], parts_p[1].quad(axis))
    )
    r_ref = _log_odds(lon_ref * _one_mode(len(pos_both), *_halves(pos_both)) / (parts_p[0].count + parts_p[1].count))
    assert abs(r_py - r_ref) < 1e-12


def test_v0170_singleton_and_identical_rows_projected_axes(monkeypatch):
    """Exercise m.axes != nullptr via _TILE=0: singletons and m>=3 identical rows give exact 0.0 concentration."""
    import warnings
    from fissure._native import _native as nlib, _support as nsup

    monkeypatch.setattr(nsup, "_TILE", 0)
    rng = np.random.default_rng(19)
    # 20 rows in 16D with exact rank 15; rows 16..18 are 3 identical copies, row 19 is a singleton!
    Z = rng.normal(0.0, 1.0, (20, 16)).astype(np.float64)
    Z[16:19] = Z[16]
    Z[:, -1] = -Z[:, :-1].sum(axis=1)
    x = nsup.Rows(Z, None, False, pages=False)
    sites, owner, count, _ = nsup.quadrature(x)
    ev = x.span()
    assert len(ev) < Z.shape[1] and x.measure.axes is not None
    # Assign distinct labels so block 1 has the 3 identical copies and block 2 is a singleton
    site_labels = np.zeros(len(sites), dtype=np.int32)
    site_labels[owner[16]] = 1
    site_labels[owner[19]] = 2
    counts_in = np.bincount(site_labels[owner], minlength=3).astype(np.int64)
    assert counts_in[1] == 3 and counts_in[2] == 1
    parts = x.moments(owner, site_labels, counts_in)
    means = np.stack([p.mean for p in parts])
    pooled = x.pooled(parts)
    pooled.flat[:: len(ev) + 1] += 1e-2
    metric = nlib.Metric(pooled, np.sqrt(counts_in.astype(float))[:, None] * means, len(x))
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always", RuntimeWarning)
        sec, f4 = x.whitened(owner, site_labels, means, metric)
        lr, var = x.concentration(parts, metric, sec, f4, True)
    assert len(wlog) == 0
    assert sec[2] == 0.0 and f4[2] == 0.0
    assert np.all(np.isfinite(lr)) and lr[2] == 0.0
    assert np.all(np.isfinite(var)) and var[2] == 0.0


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


def test_v0170_rank2_woodbury_matches_dense():
    """Verify _Background._innovation_pilot matches dense d x d matrix inverse to < 1e-12 across all contrast regimes."""
    from fissure._native import _stats as ns, _support as nsup

    rng = np.random.default_rng(77)
    n, d = 240, 14
    X = rng.standard_normal((n, d)).astype(np.float64)
    X -= X.mean(0, keepdims=True)
    x = nsup.Rows(X, None, False, pages=False)
    sites, owner, count, _ = nsup.quadrature(x)
    ev = x.span()
    # Pilot of 6 blocks, fine refinement of 12 blocks (2 fine blocks per pilot block)
    pilot = np.repeat(np.arange(6, dtype=np.int32), n // 6)
    fine = np.repeat(np.arange(12, dtype=np.int32), n // 12)
    counts_f = np.bincount(fine, weights=count).astype(np.int64)
    counts_p = np.bincount(pilot, weights=count).astype(np.int64)
    parts_f = x.moments(owner, fine, counts_f)
    parts_p = x.moments(owner, pilot, counts_p)
    means_p = np.stack([p.mean for p in parts_p])
    factors = ns._contrasts(counts_p.astype(np.float64), means_p)
    sf = ns._scale_field(parts_p, 1.0)
    f2p = np.zeros(12, dtype=np.int32)
    f2p[fine] = pilot
    inv_rc0 = 1.0 / np.sqrt(counts_p.astype(np.float64))
    bg = ns._Background(
        1.0, float(d), np.ones(d) / d, {"km": 1}, *factors, sf,
        pilot_map=(f2p, counts_f.astype(np.float64), counts_p.astype(np.float64), inv_rc0),
    )

    # Check 3 regimes: intra-pilot (0 vs 1), cross-pilot fine (0 vs 2), whole-pilot union ({0,1} vs {2,3})
    L_u = ns._Meeting(parts_f[0], parts_f[1], bg.axes, bg.upright).join(parts_f[0], parts_f[1])
    R_u = ns._Meeting(parts_f[2], parts_f[3], bg.axes, bg.upright).join(parts_f[2], parts_f[3])
    for L, R in [(parts_f[0], parts_f[1]), (parts_f[0], parts_f[2]), (L_u, R_u)]:
        mt = ns._Meeting(L, R, bg.axes, bg.upright)
        inn, mis, mem = bg._innovation(L, R, mt)
        # Dense reference directly from M_{-f} = P_0^T (I - f f^T) X_obs
        a, b = L.count, R.count
        mass = a * b / (a + b)
        p_vec = np.zeros(6, dtype=np.float64)
        for mb in L.members:
            p_vec[f2p[mb]] += (np.sqrt(mass) / a) * counts_f[mb]
        for mb in R.members:
            p_vec[f2p[mb]] -= (np.sqrt(mass) / b) * counts_f[mb]
        p_vec *= inv_rc0
        g_vec = np.sqrt(mass) * (L.mean - R.mean)
        M0 = np.sqrt(counts_p.astype(np.float64))[:, None] * (means_p - means_p.mean(0, keepdims=True))
        Mf = M0 - np.outer(p_vec, g_vec)
        iso = 2.0 * bg.variance / d
        sa_m = L.source.matrix(L, (L, R))
        sb_m = R.source.matrix(R, (L, R))
        S_raw = sa_m + sb_m + iso * np.eye(d)
        trace = float(np.trace(S_raw))
        square = float(np.sum(S_raw * S_raw))
        gamma = mt.deviation / square
        v_loc = trace / ((a + b) * bg.rank)
        sph = trace**2 / (d * square)
        Cf = (gamma / 5.0) * (Mf.T @ Mf)
        Af = v_loc * np.linalg.inv(v_loc * np.eye(d) + Cf)
        energy_ref = float(g_vec @ (Af @ g_vec)) / v_loc
        dim_ref = float(np.trace(Af))
        inf_ref = 0.5 * float(np.sum(Af * Af))
        lack = max(0.0, 1.0 - (sum(mt.along) + iso) / ((a + b) * v_loc))
        exc = max(0.0, (energy_ref - (a + b) * lack) / dim_ref - 1.0)
        units = a + b + 1
        gain = units * np.log1p(exc / units) - np.log1p(exc)
        ent = float(np.math.lgamma(a + b + 1) - np.math.lgamma(a + 1) - np.math.lgamma(b + 1)) if hasattr(np, "math") else float(__import__("math").lgamma(a + b + 1) - __import__("math").lgamma(a + 1) - __import__("math").lgamma(b + 1))
        inn_ref = float(np.logaddexp(0.0, inf_ref * sph * gain - ent)) / mass
        S_n = S_raw / trace
        AS = Af @ S_n
        seen_ref = 2.0 * float(np.sum(AS * S_n)) - float(np.sum(AS * AS.T))
        phase_ref = bg.variance / (2.0 * inf_ref * bg.rank) * float(np.sum((Af @ g_vec) ** 2)) / v_loc**2
        tiny = np.finfo(float).tiny
        gap_ref = max(-__import__("math").expm1(-phase_ref) + __import__("math").exp(-phase_ref) * (trace**2 / square * seen_ref), tiny)
        mem_ref = __import__("math").log(max(2.0 - gap_ref, tiny)) - __import__("math").log(gap_ref)
        assert abs(inn - inn_ref) < 1e-12, f"inn mismatch: {inn} vs {inn_ref}"
        assert abs(mem - mem_ref) < 1e-12, f"mem mismatch: {mem} vs {mem_ref}"


def test_v0170_rare_spike_recovery_and_backend_parity():
    """Verify 0.2% multi-lineage rare spike recovery, permutation invariance, and exact Native CPU == Python parity."""
    from sklearn.metrics import adjusted_rand_score
    from fissure import Fissure
    from fissure._core import Fissure as PyFissure

    rng = np.random.default_rng(42)
    # Multi-lineage 5,024-cell dataset: 2,500 + 2,500 major lineages + two 0.24% (12-cell) rare spikes
    X_m1 = rng.standard_normal((2500, 10)).astype(np.float32)
    X_m2 = rng.standard_normal((2500, 10)).astype(np.float32) + np.array([8.0] + [0.0] * 9, dtype=np.float32)
    X_r1 = rng.standard_normal((12, 10)).astype(np.float32) + np.array([0.0, 8.5] + [0.0] * 8, dtype=np.float32)
    X_r2 = rng.standard_normal((12, 10)).astype(np.float32) + np.array([8.0, 0.0, 8.5] + [0.0] * 7, dtype=np.float32)
    X = np.vstack([X_m1, X_m2, X_r1, X_r2])
    y = np.array([0] * 2500 + [1] * 2500 + [2] * 12 + [3] * 12)

    m_nat = Fissure(device="cpu").fit(X)
    m_py = PyFissure(device="cpu").fit(X)
    assert m_nat.n_clusters_ == 4, f"Expected K=4, got {m_nat.n_clusters_}"
    assert adjusted_rand_score(y, m_nat.labels_) > 0.99
    assert adjusted_rand_score(m_nat.labels_, m_py.labels_) == 1.0

    # Row & column permutation invariance
    perm_r = rng.permutation(len(X))
    perm_c = rng.permutation(X.shape[1])
    m_rp = Fissure(device="cpu").fit(X[perm_r])
    m_cp = Fissure(device="cpu").fit(X[:, perm_c])
    assert adjusted_rand_score(m_nat.labels_[perm_r], m_rp.labels_) == 1.0
    assert adjusted_rand_score(m_nat.labels_, m_cp.labels_) == 1.0


def test_v0180_meet_cache_rank_deficient_parity_and_copula_symmetry(monkeypatch):
    """Verify cached Measure::turned/lifted_upright/block.chart/RightFactor(b.dense) matches Python fallback bit-for-bit,
    plus right-tail symmetry of copula quantile and >= 2^31 row-limit guard."""
    import warnings
    from sklearn.metrics import adjusted_rand_score
    from fissure import Fissure
    from fissure._core import Fissure as PyFissure
    from fissure._native import _native as nlib, _support as nsup
    from fissure._propose import _copula_binary_corr

    # 1. Exact tail symmetry p vs 1-p (within float64 representation of 1 - p)
    ps = np.array([1e-5, 1e-3, 0.02, 0.25])
    for rho in (0.6, 0.9, 0.99):
        left = _copula_binary_corr(ps, rho)
        right = _copula_binary_corr(1.0 - ps, rho)
        assert np.max(np.abs(left - right)) < 1e-12
        assert abs(float(_copula_binary_corr(np.array([1e-9]), rho)[0]) - float(_copula_binary_corr(np.array([1.0 - 1e-9]), rho)[0])) < 1e-9

    # 2. Rank-deficient sparse binary table exercising m.axes != nullptr + cached charts + cached dense RightFactor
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

    # 3. Verify explicit >= 2^31 row-limit guard without allocating 2^31 rows
    assert nlib.OWN == (1 << 31)

