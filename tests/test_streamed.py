"""Windowed rows and hardware-specific search geometry against the CPU operations."""

import math
import pickle
import sys

import numpy as np
import pytest

import fissure

if fissure._BACKEND != "native":
    pytest.skip("compiled operations only", allow_module_level=True)

from fissure import Fissure
from fissure._native import _native as native
from fissure._native._support import CAPACITY, Rows


@pytest.mark.skipif(sys.platform != "linux", reason="read-only file windows require Linux")
def test_file_gather_uses_physical_width(tmp_path, monkeypatch):
    n, d = 170_000, 50
    path = tmp_path / "rows.npy"
    m = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(n, d))
    m[:] = np.arange(n, dtype=np.float32)[:, None] + np.arange(d, dtype=np.float32)
    m.flush()
    del m
    raw = np.load(path, mmap_mode="r")
    assert native.RowStore.mapped(raw)
    # Catch a too-short output before passing it to native code.
    serial = native.serial
    sizes = []

    def checked(name, *args):
        if name == "fissure_gather_sites":
            source, rows, count, packed = args
            sizes.append(packed.nbytes)
            assert packed.nbytes >= count * source._obj.row_stride
        serial(name, *args)

    monkeypatch.setattr(native, "serial", checked)
    rows = np.array([n - 1, 17, 0, n // 2], np.uint32)
    cols = np.array([0, 1, d - 2])
    x = native.Source(raw).select(rows).restrict(cols)
    expected = raw[rows][:, cols].astype(np.float64)
    np.testing.assert_array_equal(x.load(), expected)
    assert x.digest() == native.Source(np.ascontiguousarray(expected)).digest()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(x)).load(), expected)
    assert sizes
    # A flag on a view alone cannot justify evicting private writes.
    private = np.load(path, mmap_mode="c")
    private[0, 0] = -1
    private.flags.writeable = False
    assert not native.RowStore.mapped(private)
    assert private[0, 0] == -1 and raw[0, 0] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="read-only file windows require Linux")
def test_file_order_preserves_repeated_atoms_and_query_state(tmp_path, monkeypatch):
    # Force the same external block layout on an inexpensive input.
    monkeypatch.setattr(native.RowStore, "capacity", 1 << 16)
    rng = np.random.default_rng(571)
    x = rng.integers(-2, 3, size=(8000, 5)).astype(np.float64)
    x = np.column_stack([x, x, np.zeros(len(x))])
    np.save(tmp_path / "x.npy", x)
    raw = np.load(tmp_path / "x.npy", mmap_mode="r")
    assert native.RowStore.mapped(raw)
    a = Fissure(device="cpu").fit(x)
    b = Fissure(device="cpu").fit(raw)
    q = rng.normal(size=(23, x.shape[1]))
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.linkage_, b.linkage_)
    np.testing.assert_array_equal(a._cand_margins_, b._cand_margins_)
    for x0, x1 in zip(a.predict_proba(q), pickle.loads(pickle.dumps(b)).predict_proba(q)):
        np.testing.assert_array_equal(x0, x1)
    with pytest.raises(ValueError):
        b.fit(np.array([[np.nan]]))
    for x0, x1 in zip(a.predict_proba(q), b.predict_proba(q)):
        np.testing.assert_array_equal(x0, x1)
    changed = np.load(tmp_path / "x.npy", mmap_mode="r+")
    changed[:, 0] += 1
    changed.flush()
    with pytest.raises(ValueError, match="changed in place"):
        b.predict(q)


@pytest.fixture
def gpu_search():
    if not native.gpu():
        pytest.skip("no CUDA device")
    native._lib.fissure_gpu_always(1)
    try:
        yield
    finally:
        native._lib.fissure_gpu_always(0)


def test_landmarks_across_y_grid(gpu_search):
    n = 65535 * 32 + 1
    x = np.arange(n, dtype=np.float32)[:, None] * np.float32(2.0**-23)
    order = np.arange(n, dtype=np.uint32)

    def search(device):
        chosen = np.empty(CAPACITY, np.int64)
        points = native.Source(x, device=device)
        native.call("fissure_landmarks", points.ref, order, n, math.isqrt(CAPACITY), CAPACITY, chosen)
        assert np.all(np.diff(chosen) > 0)
        return chosen

    np.testing.assert_array_equal(search(True), search(False))


@pytest.mark.parametrize("n,m,k", [(65535 * 64 + 1, 17, 1), (64, 4096, 1376), (64, 4096, 2048)])
def test_candidates_fit_device_limits(n, m, k, gpu_search):
    def search(device):
        ref = native.Source(np.linspace(-1.0, 1.0, m)[:, None], device=device)
        query = native.Source(np.linspace(-0.75, 0.75, n)[:, None], device=device)
        ids = np.full((n, k), -1, np.int32)
        dists = np.empty((n, k))
        native.call("fissure_nearest", ref.ref, query.ref, None, k, ids, dists)
        assert ids.min() >= 0 and ids.max() < m
        return ids, dists

    for a, b in zip(search(True), search(False)):
        np.testing.assert_array_equal(a, b)


def test_odd_number_of_row_pieces(gpu_search):
    # 256 + 257 row pieces. The input before the paired output can end
    # eight bytes short of a vector-store boundary.
    n = 2**17 + 1
    raw = np.random.default_rng(741).standard_normal((n, 8), dtype=np.float32)
    rows = Rows(raw, device=True)
    owner = (np.arange(n) >= n // 2).astype(np.uint16)
    labels = np.array([0, 1], np.int32)
    count = np.bincount(owner).astype(np.int64)
    blocks = rows.moments(owner, labels, count)
    assert rows.projection.handle
    axis = blocks[0].mean - blocks[1].mean
    along = [b.forms(axis[None])[0] for b in blocks]
    device = rows.line(*blocks, axis, along)
    rows.projection.close()
    host = rows.line(*blocks, axis, along)
    for a, b in zip(device, host):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(sys.platform != "linux", reason="read-only file windows require Linux")
def test_device_keeps_one_physical_row_table(gpu_search, tmp_path, monkeypatch):
    """Cross a real page boundary and check every ordered reduction."""
    import os

    d = 17
    width = native.call_int("fissure_window")
    monkeypatch.setattr(native.RowStore, "capacity", width)
    # Include scalar tails in the eight-lane dot and residual rows in the
    # page, moment and form pieces. Use more than one warp group.
    n = width // (8 * d) + 177
    path = tmp_path / "points.npy"
    x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(n, d))
    rng = np.random.default_rng(250)
    for first in range(0, n, 16384):
        slab = x[first:first + 16384]
        slab[:] = rng.standard_normal(slab.shape)
    x.flush()
    del x
    raw = np.load(path, mmap_mode="r")
    owner = (np.arange(n) % 3).astype(np.uint16)
    labels = np.array([2, 0, 1], np.int32)
    count = np.bincount(labels[owner]).astype(np.int64)
    directions = rng.standard_normal((9, d))

    def inspect(rows):
        blocks = rows.moments(owner, labels, count)
        means = np.stack([b.mean for b in blocks])
        out = [means, np.stack([b.radial for b in blocks]), np.array([b.trace for b in blocks])]
        for b in blocks:
            out.extend([b.rows, rows.matrix(b), b.forms(directions)])
        out.append(rows.pooled(blocks))
        return out

    expected = inspect(Rows(raw, pages=False))
    rows = Rows(raw, device=True)
    assert rows.external
    actual = inspect(rows)
    assert len(expected) == len(actual)
    for a, b in zip(expected, actual):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if not rows.projection.handle:
        pytest.skip("device too small to hold all rows")
    assert os.fstat(rows.blocks.file.fileno()).st_size == 0, "second row table"
