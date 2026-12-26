"""An indexed empirical measure over the caller's own matrix."""

from __future__ import annotations

import math
from ctypes import byref

import numpy as np

from . import _native

# Packed site ids address the whole quadrature mesh.
INDEX_TYPE = np.uint16
CAPACITY = int(np.iinfo(INDEX_TYPE).max) + 1
_TILE = 32 * 1024**2
_HELD = 2 * _TILE  # scatter matrices kept at once


def tiles(n, d, budget=_TILE):
    width = max(1, budget // (8 * d))
    for start in range(0, n, width):
        yield slice(start, min(n, start + width))


def _exact_mean(digits, n):
    """Column means from sums of signed digits of weight 2^-30, 2^-60, ...; rounded once."""
    last = digits.shape[1] - 1
    return np.array([sum(v << 30 * (last - q) for q, v in enumerate(row)) / (n << 30 * (last + 1)) for row in digits.tolist()])


class Rows:
    """Location, unit and canonical order shared by all reductions.

    The matrix stays where the caller keeps it; ``index`` selects the rows of
    one component. Every kernel normalizes the rows it reads as it reads them.
    """

    def __init__(self, raw, index=None, device=False, *, pages=True):
        if np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError("Expected a real-valued matrix.")
        self.source = source = _native.Source(raw, index, device=device)
        self.shape = n, d = source.n, source.d
        self.store = _native.RowStore(source) if pages and index is None and _native.RowStore.mapped(raw) else None
        self.external = self.store is not None and raw.nbytes > _native.RowStore.capacity
        self.blocks = None
        self._turn = False
        low, high, finite = np.empty(d), np.empty(d), np.zeros(1, np.int32)
        self._row_kernel("extent", source.ref, low, high, finite)
        if not finite[0]:
            raise ValueError("X contains NaN or infinite values.")
        self._varying = np.flatnonzero(low < high)
        origin = 0.5 * low + 0.5 * high
        unit = float(np.maximum(origin - low, high - origin).max()) or 1.0
        source.relocate(origin, unit, np.zeros(d))
        digits = np.empty((d, 4), np.int64)
        self._row_kernel("totals", source.ref, digits)
        source.relocate(origin, unit, _exact_mean(digits, n))
        if n >= _native.OWN:
            raise ValueError(f"FISSURE native storage supports up to {_native.OWN - 1:,} rows (got {n:,}).")
        self.order = np.empty(n, np.uint32)
        repeated = np.empty(n, np.uint8)
        if self.store is not None and self.order.nbytes > _native.RowStore.capacity:
            _native.call("fissure_spilled_order", source.ref, self.order, repeated, self.store.handle)
            self.order = _native.frozen(self.order)
            _native.retire_index(self.order)
            _native.call("fissure_spilled_arrange", source.ref, self.order, self.store.handle)
        else:
            self._row_kernel("order", source.ref, self.order, repeated)
            if self.store is not None:
                self._row_kernel("arrange", source.ref, self.order)
        self.atoms = n - int(np.count_nonzero(repeated))
        self.starts = None
        if self.atoms != n:
            if self.store is None:
                self.starts = np.flatnonzero(repeated == 0)
            else:
                self._row_kernel("runs", repeated, n, self.atoms)
        self.measure = _native.Measure(source, self.order)
        self.dimension = d
        self._held = {}
        self._charts = {}
        self.projection = None

    def _row_kernel(self, name, *args):
        op = _native.count if name == "span" else _native.call
        if self.store is None:
            return op("fissure_" + name, *args)
        return op("fissure_paged_" + name, *args, self.store.handle)

    def __len__(self):
        return self.shape[0]

    def span(self):
        """Squared singular values of all non-null directions, ascending."""
        n, source = len(self), self.source
        if len(self._varying) < source.d:
            # Constant columns carry nothing: the statistics leave them out.
            source = source.restrict(self._varying)
            self.measure = _native.Measure(source, self.order)
        self.dimension = d = source.d
        if not d:
            return np.empty(0)
        room = min(n, d)
        values, axes = np.empty(room), np.empty(d * room)
        rank = self._row_kernel("span", source.ref, self.order, n, values, axes)
        if rank < d:
            # Go on in the directions that vary. Their table is kept when it is
            # small beside the rows themselves; otherwise rows are turned as read.
            self.dimension = rank
            self.measure = _native.Measure(source, self.order, axes[: d * rank].reshape(d, rank).copy())
            if 8 * n * rank <= max(_TILE, n * self.shape[1] * (2 if source.narrow else 4)):
                if self.external:
                    # Materialize the same table during the block transpose.
                    self._turn = True
                else:
                    table = np.empty((n, rank))
                    self._call("fissure_read", table)
                    self.measure = _native.Measure(_native.Source(table))
        return values[:rank]

    def _call(self, name, *args):
        """A kernel over the rows in canonical order, on the measured directions."""
        _native.call(name, byref(self.measure), *args)

    def _blocks(self, blocks):
        """Blocks as the kernels take them, with the scatter matrices at hand."""
        table = (_native.Block * len(blocks))()
        for entry, block in zip(table, blocks):
            held = self._held.get(id(block))
            entry.rows, entry.count, entry.mean = block.rows.ctypes.data, block.count, block.mean.ctypes.data
            if held is None:
                entry.dense = entry.dense_factor = None
            else:
                entry.dense = held[1].ctypes.data
                if held[2] is None:
                    held[2] = _native.Upright(held[1])
                entry.dense_factor = held[2].handle
        return table

    def moments(self, owner, labels, count):
        """All blocks of a partition, with the scatter matrices of the largest."""
        k, d = len(count), self.dimension
        room = _HELD // (8 * d * d)
        dense = [b for b in np.argsort(-count, kind="stable")[:room].tolist() if 2 * count[b] >= d]
        scatter = [None] * k
        for b in dense:
            scatter[b] = np.empty((d, d))
        item, mean, radial, trace = np.empty(len(self), np.uint32), np.empty((k, d)), np.empty((k, d)), np.empty(k)
        if self.external:
            self.blocks = _native.BlockStore(self.store, self._turn)
            self.measure.pages = self.blocks.handle
        self._call("fissure_moments", self.order, owner, labels, k, item, mean, radial, trace, _native.pointers(scatter))
        if self.external:
            self.store.close()
            self.store = None
        if self.source._c.device:
            self.projection = _native.Projection(self.measure, item, count)
        rows = np.split(item, np.cumsum(count)[:-1])
        blocks = [Block(self, rows[b], mean[b], float(trace[b]), radial[b], (b,)) for b in range(k)]
        self._held = {id(blocks[b]): [blocks[b], scatter[b], None] for b in dense}
        return blocks

    def hold(self, block, matrix, busy=()):
        """Keep a scatter matrix; let go of the cheapest to form again when room is short."""
        self._held[id(block)] = [block, matrix, None]
        while len(self._held) > 2 and 8 * self.dimension**2 * len(self._held) > _HELD:
            idle = [entry[0] for entry in self._held.values() if entry[0] is not block and not any(entry[0] is other for other in busy)]
            del self._held[id(min(idle, key=lambda b: b.count))]

    def matrix(self, block, busy=()):
        """The scatter matrix of a block."""
        held = self._held.get(id(block))
        if held is None:
            out = np.empty((self.dimension, self.dimension))
            self._call("fissure_scatter", self._blocks([block]), out)
            self.hold(block, out, busy)
            return out
        return held[1]

    def unite(self, left, right, union, weight, change):
        """Carry the scatter matrices of two blocks over to their union: A + B + weight c c'."""
        if 2 * union.count >= self.dimension:
            a, b = self.matrix(left, (left, right)), self.matrix(right, (left, right))
            _native.call("fissure_join", a, b, weight, change, self.dimension, a)
            del self._held[id(left)], self._held[id(right)]
            self.hold(union, a)
        else:
            self._held.pop(id(left), None)
            self._held.pop(id(right), None)

    def chart(self, block, axes, upright, lifted_upright=None):
        """Cached r x r projected scatter V_0 A_b V_0^T, computed once per block."""
        if block.chart is not None:
            return block.chart
        r = len(axes)
        out = np.empty((r, r))
        if r:
            self._call("fissure_block_chart", self.ready(block), axes, upright.handle,
                       None if lifted_upright is None else lifted_upright.handle, r, out)
        # Bound total cached chart memory by _HELD, evicting smallest-count blocks first.
        if 8 * r * r * (len(self._charts) + 1) <= _HELD:
            block.chart = out
            self._charts[id(block)] = block
        return out

    def drop_chart(self, *blocks):
        for block in blocks:
            block.chart = None
            self._charts.pop(id(block), None)

    def ready(self, *blocks):
        """The same blocks for a product; from half as many rows as dimensions on, matrices are cheaper."""
        for block in blocks:
            if 2 * block.count >= self.dimension:
                self.matrix(block, blocks)
        return self._blocks(blocks)

    def line(self, left, right, axis, along):
        """The rows of two blocks along a direction, in which their scatter is ``along``.

        First their best cut in two, where the variance within both parts is
        least: rows below it (none when all are one point), squared distance of
        the two means, variance of either part. Then, for each block, the sum of
        the cubed deviations from its mean.
        """
        out = np.empty(6)
        a, b = self._blocks((left, right))
        room = sum(max(0.0, v) for v in along) + np.finfo(float).eps * self.dimension * (left.trace + right.trace)
        if self.projection is not None and self.projection.handle:
            members = np.asarray(left.members + right.members, dtype=np.int32)
            self._call("fissure_cached_line", byref(a), byref(b), axis, room, out, self.projection.handle, members, len(members))
        else:
            self._call("fissure_line", byref(a), byref(b), axis, room, out)
        return (int(out[0]), *out[1:4].tolist()), out[4:].tolist()

    def whitened(self, owner, labels, mean, metric):
        """Sums of the squared radius in a metric, and of its square, over every block."""
        second, fourth = np.empty(len(mean)), np.empty(len(mean))
        cached = self.projection.handle if self.projection is not None else None
        self._call("fissure_projected_moments", self.order, owner, labels, len(mean), mean, metric.handle,
                   second, fourth, cached)
        return second, fourth

    def pooled(self, blocks, mean=None):
        """Sum of the scatter matrices of some blocks, about their own means or a common one."""
        out = np.empty((self.dimension, self.dimension))
        self._call("fissure_pooled", self._blocks(blocks), len(blocks), mean, out)
        return out

    def concentration(self, blocks, metric, second, fourth, need_var=False):
        """Log radial excess of every block over a Gaussian one and, on request, its variance."""
        ratio = np.empty(len(blocks))
        variance = np.empty(len(blocks)) if need_var else None
        self._call("fissure_concentration", self._blocks(blocks), len(blocks), metric.handle, second, fourth, ratio, variance)
        return (ratio, variance) if need_var else ratio

    def union_concentration(self, block, parts, metric, second, fourth):
        """The log radial excess of a union of blocks, from their scatter matrices."""
        ratio, table = np.empty(1), self._blocks([block])
        if block.count >= self.dimension:
            scatter = self.pooled(parts, block.mean)
            table[0].dense = scatter.ctypes.data
        self._call("fissure_concentration", table, 1, metric.handle, second, fourth, ratio, None)
        return float(ratio[0])


class Block:
    """Rows of the measure about their mean, with their third radial moment."""

    __slots__ = ("source", "rows", "count", "mean", "trace", "radial", "members", "square", "longest", "chart")

    def __init__(self, source, rows, mean, trace, radial, members):
        self.source, self.rows, self.count, self.mean = source, rows, len(rows), mean
        self.trace = trace
        self.radial = radial
        # A weighted contrast of these rows of the proposal table has exactly
        # the mean displacement of this block relative to another one.
        self.members = members
        self.square = None  # squared norm of the scatter matrix, measured when first needed
        self.longest = None
        self.chart = None

    def forms(self, vectors):
        """Quadratic form of the scatter matrix for every vector."""
        out = np.empty(len(vectors))
        self.source._call("fissure_forms", self.source._blocks([self]), np.ascontiguousarray(vectors), len(vectors), out)
        return out


def quadrature(x):
    """All distinct sites, or a packed Voronoi quadrature of their support.

    Returns the sites (rows of the caller's matrix or, for a site that stands
    for several, their mean), the site of every row, the site masses and, when
    packed, the mean squared radius of the rows of each site.
    """
    n, d = x.shape
    starts, source = x.starts, x.source
    atoms = x.atoms
    owner = np.empty(n, INDEX_TYPE)
    if atoms <= CAPACITY:
        if atoms != n and x.store is not None:
            rows, mass = np.empty(atoms, np.uint32), np.empty(atoms, np.int64)
            x._row_kernel("sites", x.order, n, atoms, rows, mass, owner)
            return source.select(rows), owner, mass, None
        if starts is None:
            owner[x.order] = np.arange(n, dtype=INDEX_TYPE)
            # The fitted site list must not retain a temporary permutation
            # file. This index has at most one entry per graph site.
            return source.select(np.array(x.order, copy=True)), owner, np.ones(n, np.int64), None
        mass = np.diff(np.r_[starts, n]).astype(np.int64)
        owner[x.order] = np.repeat(np.arange(atoms, dtype=INDEX_TYPE), mass)
        return source.select(x.order[starts]), owner, mass, None
    first = None if x.store is not None else (x.order if starts is None else x.order[starts])
    # Cells of one row stay where they are; the means of the others go to a table.
    # Matrices of other types or layouts are replaced by the table altogether.
    raw = source.raw
    whole = not (isinstance(raw, np.ndarray) and raw.dtype in (np.float32, np.float64) and raw.dtype.isnative and raw.flags.aligned)
    table = np.empty((CAPACITY, d))
    place, mass, spread = np.empty(CAPACITY, np.uint32), np.empty(CAPACITY, np.int64), np.empty(CAPACITY)
    stream = x.store.handle if x.store is not None else None
    _native.call("fissure_support", source.ref, x.order, first, starts, atoms, n, math.isqrt(CAPACITY), CAPACITY, whole,
                 table, place, mass, spread, owner, stream)
    if x.store is not None:
        # The native support packs all stored means before any unused rows.
        table.resize((np.count_nonzero(place >= _native.OWN), d))
    if whole:
        place, raw = place - np.uint32(_native.OWN), table
    sites = _native.Source(raw, place, source.origin, source.unit, source.mean, None if whole else table, source._c.device)
    return sites, owner, mass, spread
