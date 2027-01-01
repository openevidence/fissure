"""Bindings to the compiled kernels. Every array crosses by pointer; none is copied."""

from __future__ import annotations

import ctypes
import errno
import functools
import math
import os
import sys
import mmap
import tempfile
import threading
from contextlib import contextmanager
from ctypes import POINTER, byref, c_double, c_int, c_int32, c_int64, c_void_p
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ERRORS = {
    1: MemoryError("Not enough memory for a native kernel."),
    3: ArithmeticError("The connected diffusion operator lost positive curvature."),
    4: ArithmeticError("Lost a quadrature interval to roundoff."),
}
OWN = (1 << 32) - (1 << 16)  # the first index of a table row; all below name rows of the matrix
_DTYPES = {np.dtype(t): i for i, t in enumerate("f4 f8 i1 u1 i2 u2 i4 u4 i8 u8".split())}


def _ext():
    if os.name == "nt":
        return ".dll"
    return ".dylib" if os.uname().sysname == "Darwin" else ".so"


def _apple_flag(name):
    """Whether macOS reports that the processor has the feature."""
    value, size = c_int(0), ctypes.c_size_t(ctypes.sizeof(c_int))
    try:
        failed = ctypes.CDLL(None).sysctlbyname(f"hw.optional.{name}".encode(), byref(value), byref(size), None, ctypes.c_size_t(0))
    except (AttributeError, OSError):
        return False
    return not failed and value.value != 0


def _cpu_flags():
    """The vector instructions of this processor, by their names on Linux."""
    if sys.platform == "darwin":
        names = {"avx2": "avx2_0", "avx512f": "avx512f", "avx512bw": "avx512bw", "avx512vl": "avx512vl", "avx512dq": "avx512dq", "avx512cd": "avx512cd", "fma": "fma", "bmi2": "bmi2"}
        return {flag for flag, name in names.items() if _apple_flag(name)}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def _load():
    names, flags = ["libfissure"], _cpu_flags()
    if {"avx2", "fma", "bmi2"} <= flags:
        names.insert(0, "libfissure_x86-64-v3")
    if {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd"} <= flags:
        names.insert(0, "libfissure_x86-64-v4")
    wanted = os.environ.get("FISSURE_LIBRARY")
    for path in ([Path(wanted)] if wanted else [_HERE / f"{n}{_ext()}" for n in names]):
        if path.exists():
            return ctypes.CDLL(str(path))
    raise ImportError(f"No compiled fissure kernels next to {_HERE}.")


_lib = _load()


class _Source(ctypes.Structure):
    _fields_ = [
        ("data", c_void_p), ("n", c_int64), ("d", c_int64), ("row_stride", c_int64), ("col_stride", c_int64),
        ("ptr", c_void_p), ("col", c_void_p), ("index", c_void_p), ("table", c_void_p), ("origin", c_void_p), ("mean", c_void_p), ("unit", c_double),
        ("dtype", c_int32), ("device", c_int32), ("columns", c_void_p),
    ]


class Measure(ctypes.Structure):
    """The rows of a source in canonical order, optionally on some axes."""

    _fields_ = [("source", c_void_p), ("order", c_void_p), ("n", c_int64), ("axes", c_void_p), ("rank", c_int64), ("pages", c_void_p), ("turned", c_void_p)]

    def __init__(self, source, order=None, axes=None):
        turned = Upright(axes) if axes is not None else None
        super().__init__(ctypes.addressof(source._c), _at(order), len(source), _at(axes), 0 if axes is None else axes.shape[1], None, None if turned is None else turned.handle)
        self._keep = source, order, axes, turned


class Block(ctypes.Structure):
    """Rows of a measure by position, their mean and, when at hand, their scatter matrix."""

    _fields_ = [("rows", c_void_p), ("count", c_int64), ("mean", c_void_p), ("dense", c_void_p), ("dense_factor", c_void_p)]


def _quota():
    """Processors a container may use at once, or infinity. Threads beyond it only stall each other."""
    root = Path("/sys/fs/cgroup")
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            quota, period = " ".join((root / f).read_text() for f in files).split()
            if quota.isdigit():
                return max(1, int(quota) // int(period))
        except (OSError, ValueError):
            continue
    return math.inf


@functools.cache
def _processors():
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(count, _quota())


_worker = threading.local()


@contextmanager
def team(slots, crew):
    """Kernels of this thread run on slots() processors, and at most crew() of its jobs side by side."""
    previously = getattr(_worker, "slots", None), getattr(_worker, "crew", None)
    _worker.slots, _worker.crew = slots, crew
    try:
        yield
    finally:
        _worker.slots, _worker.crew = previously


def crew():
    """Jobs that this thread may run side by side."""
    limit = getattr(_worker, "crew", None)
    return threads() if limit is None else limit()


def validate_n_threads(n_threads):
    """Validate optional positive integer thread count."""
    if n_threads is None:
        return None
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)):
        raise ValueError(f"n_threads must be a positive integer or None, got {n_threads!r}.")
    n = int(n_threads)
    if n < 1:
        raise ValueError(f"n_threads must be >= 1, got {n}.")
    return n


@contextmanager
def thread_scope(n_threads):
    """Scope thread-local native worker count cleanly for one call without mutating global env vars."""
    n = validate_n_threads(n_threads)
    if n is None:
        yield
        return
    prev_slots = getattr(_worker, "slots", None)
    prev_crew = getattr(_worker, "crew", None)
    _worker.slots = lambda: n
    _worker.crew = lambda: n
    try:
        yield
    finally:
        if prev_slots is None:
            try:
                delattr(_worker, "slots")
            except AttributeError:
                pass
        else:
            _worker.slots = prev_slots
        if prev_crew is None:
            try:
                delattr(_worker, "crew")
            except AttributeError:
                pass
        else:
            _worker.crew = prev_crew


def threads():
    """Threads for the kernels: an explicit request, or every processor at hand."""
    slots = getattr(_worker, "slots", None)
    if slots is not None:
        return slots()
    for name in ("FISSURE_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return _processors()


def _at(a):
    """Address of an array, keeping a ctypes back-reference so temporary arrays cannot be freed mid-call."""
    return None if a is None else a.ctypes.data_as(c_void_p)


def _check(status):
    if status == 5:
        raise OSError(errno.ENOSPC, "Not enough space for temporary row storage.")
    if status:
        raise _ERRORS.get(status, RuntimeError("A native kernel failed."))


def _convert(args):
    """The arguments as the kernels take them. The caller's ``args`` keep every array alive during the call."""
    out = []
    for a in args:
        kind = type(a)
        if kind is np.ndarray:
            a = c_void_p(a.ctypes.data)
        elif kind is int:
            a = c_int64(a)
        elif kind is float:
            a = c_double(a)
        elif isinstance(a, np.ndarray):
            a = _at(a)
        elif isinstance(a, (int, np.integer)):
            a = c_int64(int(a))
        elif isinstance(a, float):
            a = c_double(a)
        out.append(a)
    return out


class Source:
    """Rows of a matrix with a location and a unit, read where the caller keeps them.

    ``index`` lists the rows; ``None`` takes all of them. Entries from ``OWN``
    on count rows of ``table``, in binary64. With ``device`` large neighbour
    searches among the rows may run on a CUDA device.
    """

    def __init__(self, raw, index=None, origin=None, unit=1.0, mean=None, table=None, device=False):
        self.raw, self.table, (n, self.d) = raw, table, raw.shape
        ptr = col = None
        strides = (0, 0)
        data = raw if isinstance(raw, np.ndarray) else raw.data
        if data.dtype == bool:
            data = data.view(np.uint8)
        if data.dtype not in _DTYPES or not data.dtype.isnative or not data.flags.aligned:
            data = data.astype(np.float32 if self.narrow else np.float64)
        if isinstance(raw, np.ndarray):
            strides = data.strides
        else:
            ptr, col = np.ascontiguousarray(raw.indptr, np.int64), np.ascontiguousarray(raw.indices, np.int32)
        self._keep = data, ptr, col
        self._c = _Source(_at(data), n, self.d, *strides, _at(ptr), _at(col), None, _at(table), None, None, 1.0,
                          _DTYPES[data.dtype], device)
        self._c._refs = (data, ptr, col, table)
        self._c._index_ref = None
        self._c._loc_ref = None
        self._c._col_ref = None
        self._take(index)
        self.relocate(np.zeros(self.d) if origin is None else origin, unit, np.zeros(self.d) if mean is None else mean)

    def _take(self, index):
        self.index = index
        self.n = self._c.n = self.raw.shape[0] if index is None else len(index)
        self._c.index = None if index is None else index.ctypes.data
        self._c._index_ref = index

    @property
    def narrow(self):
        """Whether binary32 holds every value of this type."""
        kind = self.raw.dtype
        return kind.kind in "fiub" and np.can_cast(kind, np.float32)

    def relocate(self, origin, unit, mean):
        self.origin, self.unit, self.mean = origin, unit, mean
        self._c.origin, self._c.unit, self._c.mean = origin.ctypes.data, unit, mean.ctypes.data
        self._c._loc_ref = (origin, mean)

    def _view(self):
        # Not copy.copy: that goes through __reduce__, which gathers the rows.
        other = object.__new__(Source)
        other.__dict__.update(self.__dict__)
        other._c = type(self._c).from_buffer_copy(self._c)
        other._c._refs = self._c._refs
        other._c._index_ref = self._c._index_ref
        other._c._loc_ref = self._c._loc_ref
        other._c._col_ref = self._c._col_ref
        return other

    def select(self, rows):
        """The same matrix, location and unit, for some of the rows."""
        other = self._view()
        other._take(np.ascontiguousarray(rows if self.index is None else self.index[rows], dtype=np.uint32))
        return other

    def restrict(self, columns):
        """The same rows, location and unit, in some of the columns of the matrix."""
        other = self._view()
        other._columns = np.ascontiguousarray(columns, dtype=np.uint32)
        other.d = other._c.d = len(columns)
        other._c.columns = other._columns.ctypes.data
        other._c._col_ref = other._columns
        other.relocate(self.origin[columns], self.unit, self.mean[columns])
        return other

    def __len__(self):
        return self.n

    def __reduce__(self):
        self = self.compact()
        rows = self.raw
        if self.table is not None:
            own = self.index >= OWN
            rows = rows[np.where(own, 0, self.index)].astype(np.float64)
            rows[own] = self.table[self.index[own] - OWN]
        elif self.index is not None:
            rows = rows[self.index]
        return Source, (rows, None, self.origin, self.unit, self.mean)

    def compact(self):
        """Gather scattered sites in file order, preserving mixed-precision storage.

        This is a temporary view for one calculation. The model still holds
        original row ids, which are always read again for its mutation check.
        """
        if self.index is None or not RowStore.mapped(self.raw):
            return self
        take = self.index < OWN
        index = self.index.copy()
        count = int(np.count_nonzero(take))
        # A row of zeros, when there are no borrowed sites, is only the
        # placeholder for owned positions during serialization.
        # The native gather copies whole physical rows, even if this
        # source subsequently reads only the varying columns.
        packed = np.zeros((max(1, count), self.raw.shape[1]), dtype=self.raw.dtype)
        if count:
            serial("fissure_gather_sites", Source(self.raw).ref, self.index[take], count, packed)
            index[take] = np.arange(count, dtype=np.uint32)
        if self._c.columns:
            packed = np.ascontiguousarray(packed[:, self._columns])
        return Source(packed, index, self.origin, self.unit, self.mean, self.table, self._c.device)

    def digest(self):
        """A number that changes when any value of the rows does."""
        out = np.empty(1, np.uint64)
        sites = self.compact()
        call("fissure_digest", sites.ref, out)
        return int(out[0])

    def load(self):
        """All rows, normalized, as a new array."""
        out = np.empty((self.n, self.d))
        sites = self.compact()
        call("fissure_load", sites.ref, out)
        return out

    @property
    def ref(self):
        return byref(self._c)


def call(name, *args):
    """Run a parallel kernel on arrays (by pointer), integers and floats."""
    _check(getattr(_lib, name)(*_convert(args), c_int(threads())))


def serial(name, *args):
    """Run a kernel that takes no thread count."""
    _check(getattr(_lib, name)(*_convert(args)))


def driver():
    """Whether the machine has a driver for CUDA devices."""
    return bool(_lib.fissure_driver())


def gpu():
    """Whether a CUDA device can be used; opens it."""
    return bool(_lib.fissure_gpu())


def call_int(name):
    """A constant of the kernels."""
    f = getattr(_lib, name)
    f.restype = c_int64
    return f()


def pointers(arrays):
    """Addresses of a list of arrays, null for None."""
    return (c_void_p * len(arrays))(*(None if a is None else a.ctypes.data for a in arrays))


# Matrix algebra runs in the kernels: numpy's own is not safe to call from
# several threads at once and keeps buffers for every processor.
def matmul(a, b):
    """Matrix product; a one-dimensional operand is a row on the left, a column on the right."""
    left = a[None, :] if a.ndim == 1 else a
    right = b[:, None] if b.ndim == 1 else b
    (m, d), p = left.shape, right.shape[1]
    out = np.zeros((m, p))
    if d and out.size:
        call("fissure_product", np.ascontiguousarray(left), m, d, np.ascontiguousarray(right), p, out)
    return out.reshape(a.shape[:-1] + b.shape[1:])


def eigh(a):
    """Ascending eigenvalues of a symmetric matrix and the eigenvectors as columns."""
    values, rows = np.empty(len(a)), np.empty(a.shape)
    call("fissure_eigen", np.ascontiguousarray(a), len(a), values, rows)
    return values, rows.T


def svd(a):
    """Thin singular decomposition u, s, v without the directions that vanish."""
    m, n = a.shape
    room = min(m, n)
    u, s, v = np.empty(m * room), np.empty(room), np.empty(n * room)
    rank = count("fissure_svd", np.ascontiguousarray(a), m, n, u, s, v)
    return u[: m * rank].reshape(m, rank), s[:rank], v[: n * rank].reshape(rank, n)


def count(name, *args):
    """Run a kernel that returns how many results it wrote."""
    f = getattr(_lib, name)
    f.restype = c_int64
    found = f(*_convert(args), c_int(threads()))
    if found < 0:
        raise MemoryError("Not enough memory for a native kernel.")
    return found


class RowStore:
    """Temporary page-order permutation of an immutable contiguous file."""

    capacity = 2 * call_int("fissure_window")

    @staticmethod
    def mapped(raw):
        # Do not even advise the OS to drop a page unless the *mapping* is
        # read-only. A read-only ndarray view can still have a dirty parent.
        if not (sys.platform == "linux" and isinstance(raw, np.ndarray) and raw.nbytes > RowStore.capacity // 16 and raw.flags.c_contiguous
                and raw.flags.aligned and not raw.flags.writeable and raw.dtype in (np.float32, np.float64)
                and raw.strides == (raw.shape[1] * raw.itemsize, raw.itemsize)):
            return False
        base = raw
        while isinstance(base, np.ndarray):
            base = base.base
        return isinstance(base, mmap.mmap) and memoryview(base).readonly

    def __init__(self, source):
        self.file = tempfile.TemporaryFile()
        make = _lib.fissure_pages
        make.restype = c_void_p
        self.handle = c_void_p(make(source.ref, c_int64(self.file.fileno())))
        if not self.handle:
            self.file.close()
            raise MemoryError("Could not open the canonical row store.")

    def close(self):
        if getattr(self, "handle", None):
            _lib.fissure_pages_free.restype = None
            _lib.fissure_pages_free(self.handle)
            self.handle = None
            self.file.close()

    def __del__(self):
        self.close()


def frozen(vector):
    """Publish a read-only temporary view only after writing every byte."""
    with tempfile.TemporaryFile() as file:
        serial("fissure_save", file.fileno(), 0, vector.nbytes, vector)
        if os.fstat(file.fileno()).st_size != vector.nbytes:
            raise RuntimeError("Incomplete permutation store.")
        return np.memmap(file, dtype=vector.dtype, mode="r", shape=vector.shape)


def retire_index(vector):
    """Release a processed portion of a fit-private, read-only index."""
    if not (isinstance(vector, np.memmap) and vector.mode == "r" and vector.flags.c_contiguous):
        raise ValueError("Expected a read-only file index.")
    serial("fissure_retire_index", vector, vector.nbytes)


class BlockStore:
    """Temporary proposal-contiguous ranges of normalized rows."""

    def __init__(self, store, projected):
        self.file = tempfile.TemporaryFile()
        make = _lib.fissure_block_pages
        make.restype = c_void_p
        self.handle = c_void_p(make(store.handle, c_int64(self.file.fileno()), c_int64(int(projected))))
        if not self.handle:
            self.file.close()
            raise MemoryError("Could not open the member row store.")

    def close(self):
        if getattr(self, "handle", None):
            _lib.fissure_block_pages_free.restype = None
            _lib.fissure_block_pages_free(self.handle)
            self.handle = None
            self.file.close()

    def __del__(self):
        self.close()


class Projection:
    """The rows of a fit held for its repeated projections, if they fit."""

    def __init__(self, measure, item, count):
        make = _lib.fissure_projection
        make.restype = c_void_p
        self.handle = c_void_p(make(byref(measure), _at(item), _at(np.ascontiguousarray(count, np.int64)),
                                    c_int64(len(count)), c_int(threads())))

    def close(self):
        handle, self.handle = getattr(self, "handle", None), None
        if handle:
            _lib.fissure_projection_free(handle)

    def __del__(self):
        self.close()


class Upright:
    """A right factor packed once for many products."""

    def __init__(self, table):
        make = _lib.fissure_upright
        make.restype = c_void_p
        self.handle = c_void_p(make(_at(np.ascontiguousarray(table)), *map(c_int64, table.shape), c_int(threads())))
        if not self.handle:
            raise MemoryError("Not enough memory for a native kernel.")

    def __del__(self):
        handle, self.handle = getattr(self, "handle", None), None
        if handle:
            _lib.fissure_upright_free(handle)


class Contacts:
    """The reversible contact measure, owned by the kernels and viewed as arrays."""

    def __init__(self, sites, spread, count, idx, columns, width, population, inverse, state, saved=None, tau=None):
        self.device = bool(sites._c.device)
        make = _lib.fissure_connections_clock
        make.restype = c_void_p
        n = len(sites)
        self._own(make(sites.ref, _at(spread), _at(count), _at(idx), c_int64(idx.shape[1]), c_int64(columns), _at(width),
                       _at(population), _at(inverse), _at(state), _at(saved), _at(tau), c_int(threads())), n, count, state, spread)

    known = None  # ranked neighbours, and the row of each site there

    def _own(self, handle, n, count, state, spread):
        self._handle = handle
        if not handle:
            raise MemoryError("Not enough memory for the contact graph.")
        nnz, clock = c_int64(), c_double()
        ptr, col, w, v = (c_void_p() for _ in range(4))
        _lib.fissure_contacts_view(c_void_p(self._handle), byref(nnz), byref(ptr), byref(col), byref(w), byref(v), byref(clock))
        self.n, self.nnz, self.clock, self.count, self.state, self.spread = n, nnz.value, clock.value, count, state, spread

        def view(p, kind, size):
            return np.ctypeslib.as_array(ctypes.cast(p, POINTER(kind)), (size,)) if size else np.empty(0, kind)

        self.ptr = view(ptr, c_int64, n + 1)
        self.col = view(col, ctypes.c_uint16, self.nnz)
        self.w = view(w, c_double, self.nnz)
        self.v = view(v, c_double, n)

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self.ptr = self.col = self.w = self.v = None
            _lib.fissure_contacts_free(c_void_p(handle))

    def among(self, sites, scale):
        """The contacts among some sites, listed in ascending order, with squared lengths times ``scale``."""
        make = _lib.fissure_restrict
        make.restype = c_void_p
        part = object.__new__(Contacts)
        part.device = self.device
        handle = make(c_void_p(self._handle), c_int64(len(sites)), _at(sites), c_double(scale), c_int(threads()))
        spread = None if self.spread is None else self.spread[sites] * scale
        part._own(handle, len(sites), self.count[sites], np.unique(self.state[sites], return_inverse=True)[1], spread)
        if self.known is not None:
            part.known = self.known[0], self.known[1][sites]
        return part

    def components(self):
        labels = np.empty(self.n, np.int32)
        f = _lib.fissure_components
        f.restype = c_int64
        return f(c_int64(self.n), _at(self.ptr), _at(self.col), _at(labels), c_int(threads())), labels

    def propose(self):
        labels = np.empty(self.n, np.int32)
        state = self.state
        call("fissure_device_propose" if self.device else "fissure_propose", self.n, self.ptr, self.col, self.w, state, labels)
        return labels

    def refine(self, pilot):
        labels = np.empty(self.n, np.int32)
        pilot_arr = np.ascontiguousarray(pilot, dtype=np.int32)
        call("fissure_device_refine" if self.device else "fissure_refine", self.n, self.ptr, self.col, self.w, pilot_arr, labels)
        return labels

    def quotient(self, labels):
        """Contacts between groups as (ptr, col, weight) rows."""
        k = int(labels.max()) + 1
        f = _lib.fissure_contract
        f.restype = c_int64
        room = min(self.nnz, k * k)
        labels = np.ascontiguousarray(labels, dtype=np.int32)
        ptr, col, w = np.empty(k + 1, np.int64), np.empty(room, np.int32), np.empty(room)
        size = f(c_int64(self.n), _at(self.ptr), _at(self.col), _at(self.w), _at(labels), c_int32(k), c_int64(room),
                 _at(ptr), _at(col), _at(w), c_int(threads()))
        if not 0 <= size <= room:
            raise MemoryError("Not enough memory to contract the contact graph.")
        return ptr, col[:size].copy(), w[:size].copy()

    def surroundings(self, place):
        """Mean place of the contacts of every site and their weight, itself left out, and the squared error of that mean."""
        mean, mass, noise = np.empty_like(place), np.empty(self.n), np.empty(self.n)
        call("fissure_surroundings", self.n, self.ptr, self.col, self.w, place, place.shape[1], mean, mass, noise)
        return mean, mass, noise

    def strides(self, place, mean, mass, labels):
        """Sums over the contacts between every two labels."""
        k = int(labels.max()) + 1
        sums = np.empty((4, k, k))
        call("fissure_strides", self.n, self.ptr, self.col, self.w, place, place.shape[1], mean, mass,
             np.ascontiguousarray(labels, dtype=np.int32), k, sums)
        return sums

    def leads(self, labels, k=None):
        """Sums over the contacts between every two labels of cross-label shares."""
        k = int(labels.max()) + 1 if k is None else k
        sums = np.empty((2, k, k))
        call("fissure_leads", self.n, self.ptr, self.col, self.w, np.ascontiguousarray(labels, dtype=np.int32), k, sums)
        return sums

    def ballot(self, sites, rows, near, width, k, label, owner):
        """Give every row the site that speaks for it."""
        call("fissure_ballot", self.n, self.ptr, self.col, sites.ref, rows.ref, self.count, near, width, k, np.ascontiguousarray(label, dtype=np.int32), owner)

    def arrange(self, labels, sites=None):
        """A layout with one contiguous range of sites per label."""
        return Arrangement(self, np.ascontiguousarray(labels, dtype=np.int32), sites=sites)


class Arrangement:
    """Contacts of labelled sites, arranged for solving pairs of label sets."""

    def __init__(self, contacts, labels, sites=None):
        make = _lib.fissure_arrange_device if getattr(contacts, "device", False) else _lib.fissure_arrange
        make.restype = c_void_p
        if sites is not None:
            pts = np.ascontiguousarray(sites, dtype=np.float64)
            pts_ptr, dim = _at(pts), int(pts.shape[1]) if pts.ndim == 2 else 0
        else:
            pts, pts_ptr, dim = None, c_void_p(0), 0
        self._handle = make(c_int64(contacts.n), _at(contacts.ptr), _at(contacts.col), _at(contacts.w), _at(contacts.v),
                            _at(contacts.count), _at(labels), c_int64(int(labels.max()) + 1), pts_ptr, c_int64(dim), c_int(threads()))
        if not self._handle:
            raise MemoryError("Not enough memory to arrange the contact graph.")
        self.k = int(labels.max()) + 1

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            _lib.fissure_arrange_free(c_void_p(handle))

    def pairs(self, pairs):
        """Residual, conductance, perimeter and mass of pairs of label sets."""
        out = np.empty((len(pairs), 4))
        call("fissure_pairs", c_void_p(self._handle), len(pairs), *self._lists([labels for pair in pairs for labels in pair]), out)
        return out

    def mouths(self, sets):
        """The same of single label sets against all other labels as one conductor without end."""
        out = np.empty((len(sets), 4))
        call("fissure_mouths", c_void_p(self._handle), len(sets), *self._lists(sets), np.ones(self.k, np.uint8), out)
        return out

    def mouth_exits(self, sets):
        """Exit geometry, stationary variance var_pi, and sparse outgoing proposal-flux CSR."""
        count = len(sets)
        start, flat = self._lists(sets)
        if not count:
            return np.empty((0, 5)), np.zeros(1, np.int64), np.empty(0, np.int32), np.empty(0)
        room_buf = np.empty(1, np.int64)
        serial("fissure_arrange_flux_room", c_void_p(self._handle), count, start, flat, room_buf)
        room = int(room_buf[0])
        out = np.empty((count, 5))
        flux_ptr = np.empty(count + 1, np.int64)
        flux_col = np.empty(max(1, room), np.int32)
        flux_val = np.empty(max(1, room))
        written = np.empty(1, np.int64)
        call("fissure_mouth_exits", c_void_p(self._handle), count, start, flat, np.ones(self.k, np.uint8),
             out, room, flux_ptr, flux_col, flux_val, written)
        size = int(written[0])
        return out, flux_ptr, flux_col[:size], flux_val[:size]

    @staticmethod
    def _lists(sets):
        """Starts and members of some label sets, end to end."""
        start = np.zeros(len(sets) + 1, np.int64)
        np.cumsum([len(s) for s in sets], out=start[1:])
        return start, np.array([b for s in sets for b in s], np.int32)


def settle(place, weight, label):
    """Exact weighted Ward/Lloyd refinement in C++20 with O(k*d) memory."""
    out = np.empty(len(label), dtype=np.int64)
    call("fissure_settle", np.ascontiguousarray(place, dtype=np.float64),
         np.ascontiguousarray(weight, dtype=np.float64), len(label), place.shape[1],
         np.ascontiguousarray(label, dtype=np.int64), out)
    return out


def row_hash(x):
    """Fast C++20 parallel 192-bit row-multiset hash (returns per-row uint64 hashes and 3-word aggregate)."""
    arr = np.ascontiguousarray(x)
    if arr.dtype == np.float32:
        code = 0
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        code = 1
    n, d = int(arr.shape[0]), int(arr.shape[1]) if arr.ndim == 2 else 0
    row_h = np.empty(n, dtype=np.uint64)
    agg = np.zeros(3, dtype=np.uint64)
    if n > 0:
        call("fissure_row_hash", arr, n, d, code, row_h, agg)
    return row_h, agg


class GroupedIndex:
    """Persistent cached per-cluster packed binary32 panel index with exact zero-approximation per-subball pruning."""
    def __init__(self, ref, labels, K, counts_ref, rho_in, seff_in, ref_e, c_g):
        self._K = int(K)
        fn = _lib.fissure_grouped_create
        fn.restype = c_void_p
        given = (  # held until the kernel has copied them
            byref(ref._c), np.ascontiguousarray(labels, dtype=np.int32), int(K),
            np.ascontiguousarray(counts_ref, dtype=np.float64),
            np.ascontiguousarray(rho_in, dtype=np.float64),
            np.ascontiguousarray(seff_in, dtype=np.float64),
            np.ascontiguousarray(ref_e, dtype=np.float64),
            np.ascontiguousarray(c_g, dtype=np.float64),
        )
        self._handle = fn(*_convert(given), c_int(threads()))
        if not self._handle:
            raise RuntimeError("fissure_grouped_create failed.")

    def vote(self, ref, query, k_ref, ids_glob, dist_glob, rho_q, width_q, need_proba=True, need_novelty=True):
        n_q = int(query.n)
        probs = np.empty((n_q, self._K), dtype=np.float64)
        nov = np.empty(n_q, dtype=np.float64) if need_novelty else None
        call(
            "fissure_grouped_vote",
            c_void_p(self._handle), byref(ref._c), byref(query._c), int(k_ref),
            np.ascontiguousarray(ids_glob, dtype=np.int32),
            np.ascontiguousarray(dist_glob, dtype=np.float64),
            np.ascontiguousarray(rho_q, dtype=np.float64),
            np.ascontiguousarray(width_q, dtype=np.float64),
            int(need_proba), 1 if need_novelty else 0, probs, nov,
        )
        return probs.astype(np.float32), nov

    def __del__(self):
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            try: _lib.fissure_grouped_free(c_void_p(h))
            except Exception: pass
