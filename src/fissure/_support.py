"""An indexed empirical measure. No dense N-by-D work copy for large fits."""

from __future__ import annotations

import math

import numpy as np
from ._jit import njit
from scipy import sparse

from ._knn import CAPACITY, INDEX_TYPE, compute_knn, query_knn, voronoi


# Only scratch-space bounds. Every pass uses every observation.
_TILE = 32 * 1024**2
_QR_TILE = 2 * 1024**2


def tiles(n, d, budget=_TILE):
    width = max(1, budget // (8 * d))
    for start in range(0, n, width):
        yield slice(start, min(n, start + width))


def _read(a, rows):
    if np.issubdtype(a.dtype, np.complexfloating):
        raise ValueError("Expected a real-valued matrix.")
    b = a[rows]
    if sparse.issparse(b):
        b = b.toarray()
    return np.ascontiguousarray(b, dtype=np.float64)


@njit(cache=True, nogil=True)
def _center(raw, rows, origin, unit, mean):
    """Gather a dense block once, casting before centering as in _read."""
    out = np.empty((len(rows), raw.shape[1]))
    for i in range(len(rows)):
        j = rows[i]
        for k in range(raw.shape[1]):
            out[i, k] = (np.float64(raw[j, k]) - origin[k]) / unit - mean[k]
    return out


def canonical_row_order(x):
    """Primary key squared radius, then the full row, then original index."""
    radius = np.einsum("ij,ij->i", x, x)
    order = np.argsort(radius, kind="stable")
    values = radius[order]
    tied = values[1:] == values[:-1]
    if np.any(tied):
        # Stable radix order within ties, one coordinate at a time.
        positions = np.flatnonzero(np.r_[tied, False] | np.r_[False, tied])
        ids = order[positions]
        for col in range(x.shape[1] - 1, -1, -1):
            ids = ids[np.argsort(x[ids, col], kind="stable")]
        order[positions] = ids[np.argsort(radius[ids], kind="stable")]
    return order


@njit(cache=True, nogil=True)
def _accumulate(bits, bins):
    """Exact column sums of binary64 values in [-1,1].

    A value has magnitude m * 2**(e-1075) in terms of the biased exponent
    e (one on subnormals). Share one bin among eight successive exponents:
    this takes at most 53 + 7 = 60 mantissa bits. The two 30-bit fragments
    then fit in signed int64 sums for at least 2**33 rows at a time.
    """
    for i in range(len(bits)):
        for j in range(bits.shape[1]):
            value = bits[i, j]
            e = (value >> 52) & 0x7ff
            mantissa = value & ((1 << 52) - 1)
            if e:
                mantissa |= 1 << 52
            else:
                e = 1
            mantissa <<= e % 8
            lo, hi = mantissa & ((1 << 30) - 1), mantissa >> 30
            bins[j, e // 8, 0] += -lo if value < 0 else lo
            bins[j, e // 8, 1] += -hi if value < 0 else hi


def _total(bins):
    """Finish in Python integers; round once, when dividing by the size."""
    for row in bins:
        acc = 0
        for e in np.flatnonzero(row.any(axis=1)):
            term = int(row[e, 0]) + (int(row[e, 1]) << 30)
            acc += term << (8 * int(e))
        yield acc


@njit(cache=True, nogil=True)
def _pack(keys, radii, bits, start, scale):
    """Encode an order-preserving prefix and the entire input row number."""
    for j in range(len(radii)):
        key = np.uint64(radii[j] * scale)
        keys[j] = (key << np.uint64(bits)) | np.uint64(start + j)


@njit(cache=True, nogil=True)
def _append_digit(keys, words, bits, skip):
    """Next radix digit of a finite IEEE-754 value, ordered as a real."""
    low = (np.uint64(1) << np.uint64(bits)) - np.uint64(1)
    sign = np.uint64(1) << np.uint64(63)
    for i in range(len(keys)):
        w = words[i]
        if w == sign:  # signed zero
            w = np.uint64(0)
        ordered = ~w if w & sign else w ^ sign
        keys[i] = ((ordered << np.uint64(skip)) & ~low) | (keys[i] & low)


@njit(cache=True, nogil=True)
def _compact(keys, bits, ids, repeated, starts):
    # Forward iteration consumes each key before its low bits overwrite
    # that key, or one already read, as a row ID.
    mask = (np.uint64(1) << np.uint64(bits)) - np.uint64(1)
    pos = 0
    for j in range(len(keys)):
        ids[j] = keys[j] & mask
        if len(starts) and not repeated[j]:
            starts[pos] = j
            pos += 1


@njit(cache=True, nogil=True)
def _distinct(x, ids):
    same = np.zeros(len(ids), dtype=np.bool_)
    for i in range(1, len(ids)):
        a, b = ids[i - 1], ids[i]
        for j in range(x.shape[1]):
            if x[a, j] != x[b, j]:
                break
        else:
            same[i] = True
    return same


@njit(cache=True, nogil=True)
def _add(x, ids, means, mass, spread, counts):
    """Accumulate atoms in canonical order with exact Chan-Welford within-site spread."""
    for i in range(len(ids)):
        index = ids[i]
        weight = counts[i]
        prev = mass[index]
        total = prev + weight
        mass[index] = total
        if prev == 0:
            for j in range(x.shape[1]):
                means[index, j] = x[i, j]
        else:
            scale = weight / total
            d2 = 0.0
            for j in range(x.shape[1]):
                delta = x[i, j] - means[index, j]
                means[index, j] += delta * scale
                d2 += delta * (x[i, j] - means[index, j])
            spread[index] += weight * d2


class Rows:
    """Fixed location, unit and order shared by all reductions."""

    def __init__(self, raw):
        self.raw = raw
        self.axes = None
        self.shape = raw.shape
        n, d = self.shape
        low, high = np.full(d, np.inf), np.full(d, -np.inf)
        for chunk in tiles(n, d):
            x = _read(raw, chunk)
            low = np.minimum(low, x.min(axis=0))
            high = np.maximum(high, x.max(axis=0))
        del x
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("X contains NaN or infinite values.")
        self.origin = 0.5 * low + 0.5 * high
        self.unit = float(np.maximum(self.origin - low, high - self.origin).max()) or 1.0
        self.mean = np.zeros(d)
        self.mean = self._mean()
        self.order, self.starts = self._order()

    def _mean(self):
        n, d = self.shape
        total = [0] * d
        bins = np.empty((d, 128, 2), np.int64)
        # Flush before a 30-bit fragment can overflow its signed 64-bit bin.
        packet = 1 << 33
        for start in range(0, n, packet):
            bins.fill(0)
            for s in tiles(min(packet, n - start), d):
                x = self._normalized(slice(start + s.start, start + s.stop))
                _accumulate(x.view(np.int64), bins)
            total = [a + b for a, b in zip(total, _total(bins))]
        return np.array([a / (n << 1075) for a in total])

    def _refine(self, keys, bits):
        """Resolve every collision, even if the entire input is one bin.

        Sort ordinary tiles directly. A bin wider than one tile needs a
        further digit of (radius, x[0], ..., x[d-1]); reuse the same word
        per row until it fits, or all coordinates are exactly identical.
        """
        n, d = self.shape
        mask = np.uint64((1 << bits) - 1)
        size = max(1, _TILE // (8 * d))
        repeated = np.zeros(n, dtype=bool)
        work = [(0, n, None, 0)]
        while work:
            begin, end, col, skip = work.pop()
            if col == d:
                repeated[begin + 1:end] = True
                continue
            if col is None:  # initial packed prefixes already supplied
                col = -1
            else:
                for tile in tiles(end - begin, d):
                    words = keys[begin + tile.start:begin + tile.stop]
                    ids = words & mask
                    if col < 0:
                        x = self._normalized(ids)
                        values = np.einsum("ij,ij->i", x, x)
                    else:
                        column = self.raw[ids, col]
                        if sparse.issparse(column):
                            column = column.toarray().ravel()
                        values = np.asarray(column, np.float64) - self.origin[col]
                        values = values / self.unit - self.mean[col]
                    _append_digit(words, values.view(np.uint64), bits, skip)
                skip += 64 - bits
                if skip >= 64:
                    col += 1
                    skip = 0
            keys[begin:end].sort()
            while begin < end:
                stop = min(begin + size, end)
                if stop < end and (keys[stop - 1] | mask) == (keys[stop] | mask):
                    # Back up to the start of the last (incomplete) bin.
                    low = keys[stop] & ~mask
                    stop = begin + int(np.searchsorted(keys[begin:stop], low))
                    if stop == begin:
                        high = low | mask
                        stop += int(np.searchsorted(keys[begin:end], high, side="right"))
                        work.append((begin, stop, col, skip))
                        begin = stop
                        continue
                block = keys[begin:stop]
                prefix = block >> np.uint64(bits)
                same = prefix[1:] == prefix[:-1]
                pos = np.flatnonzero(np.r_[same, False] | np.r_[False, same])
                if len(pos):
                    ids = block[pos] & mask
                    x = self._normalized(ids)
                    order = canonical_row_order(x)
                    block[pos] = ids[order]
                    repeated[begin + pos] = _distinct(x, order)
                begin = stop
        return repeated

    def _order(self):
        """Order by squared radius then the full row, without rounding.

        Coordinates lie in [-2,2]. First pack a scaled prefix of squared
        radius alongside the original row ID. Only exact refinement decides
        order within a bin. The two arrays are narrowed after sorting.
        """
        n, d = self.shape
        bits = max(1, (n - 1).bit_length())
        scale = 2.0 ** (64 - bits - (4 * d).bit_length())
        keys = np.empty(n, np.uint64)
        for slot in tiles(n, d):
            x = self._normalized(slot)
            r = np.einsum("ij,ij->i", x, x)
            _pack(keys[slot], r, bits, slot.start, scale)
        del x, r
        repeated = self._refine(keys, bits)
        size = n - np.count_nonzero(repeated)
        dtype = np.min_scalar_type(n)
        first = np.empty(size if size < n else 0, dtype=dtype)
        _compact(keys, bits, keys.view(dtype), repeated, first)
        keys.resize((n * dtype.itemsize + 7) // 8, refcheck=False)
        return keys.view(dtype)[:n], first if len(first) else None

    def _normalized(self, rows):
        # Fuse the gather, cast and normalization for native floating-point
        # arrays. Sparse blocks and other dtypes use the same operations
        # through NumPy, without materializing the whole matrix.
        if (
            isinstance(self.raw, np.ndarray)
            and self.raw.flags.aligned
            and self.raw.dtype in (np.float32, np.float64)
        ):
            if isinstance(rows, slice):
                rows = np.arange(*rows.indices(len(self)))
            return _center(self.raw, rows, self.origin, self.unit, self.mean)
        x = _read(self.raw, rows) - self.origin
        x /= self.unit
        x -= self.mean
        return x

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        x = self._normalized(self.order[rows])
        return x if self.axes is None else x @ self.axes

    def blocks(self, rows=None, budget=_TILE):
        n = len(self) if rows is None else len(rows)
        for slot in tiles(n, self.raw.shape[1], budget):
            yield self[slot if rows is None else rows[slot]]

    def span(self):
        """All non-null directions; never square the condition number.

        Stacking a block below the previous triangular factor preserves its
        scatter. Perform an SVD only on the final reduced factor. Never form a
        d-by-d covariance for short, wide inputs.
        """
        n, d = self.shape
        # A wide input already has fewer rows than a reduced d-by-d
        # factor. Use its rectangular SVD directly.
        if n <= d:
            r = self[:]
        else:
            r = np.empty((0, d))
            for block in self.blocks(budget=_QR_TILE):
                r = np.linalg.qr(np.vstack((r, block)), mode="r")
        _, singular, vt = np.linalg.svd(r, full_matrices=False)
        keep = singular > np.finfo(float).eps * min(n, d) * singular[0]
        if not keep.all() or n < d:
            self.axes = vt[keep].T
            self.shape = n, self.axes.shape[1]
        return singular[keep][::-1] ** 2


@njit(cache=True, nogil=True)
def _leverages(chart, value, h):
    """Diagonal of the chart and residual-energy projectors.

    The first projector fits one intercept per chart. Its diagonal entries
    are reciprocal chart sizes. The second fits the *remaining* variation
    in squared distance to the pilot, orthogonal to all these intercepts.
    Divide each projector by its rank to give each parameter family unit
    total influence. Negative entries are the pilots already in the mesh.
    """
    count = np.zeros(h, np.int64)
    mean = np.zeros(h)
    scatter = 0.0
    for i in range(len(chart)):
        if value[i] >= 0.0:
            a = chart[i]
            x = np.float64(value[i]) ** 2
            delta = x - mean[a]
            count[a] += 1
            mean[a] += delta / count[a]
            scatter += delta * (x - mean[a])
    rank = np.count_nonzero(count)
    for i in range(len(chart)):
        if value[i] < 0.0:
            value[i] = 0.0
        else:
            a = chart[i]
            delta = np.float64(value[i]) ** 2 - mean[a]
            weight = 1.0 / (rank * count[a])
            if scatter > 0:
                weight += delta * delta / scatter
            value[i] = weight


@njit(cache=True, nogil=True)
def _systematic(weights, seats):
    """Calibrate finite-population odds and integrate by mid-quantiles.

    Inclusion p/(1-p) = t * weight. The expected size is increasing and
    concave in t, so Newton iteration from below cannot skip the root.
    Each observation occupies at most one seat. Pilots have zero weight.
    """
    total = 0.0
    for w in weights:
        total += w
    factor = seats / total
    while True:
        mass = derivative = 0.0
        for w in weights:
            odds = factor * w
            inv = 1.0 / (1.0 + odds)
            p = odds * inv
            mass += p
            derivative += p * inv
        if seats - mass <= np.sqrt(np.finfo(np.float64).eps) * seats:
            break
        factor += factor * ((seats - mass) / derivative)
    chosen = np.empty(seats, np.int64)
    cdf = 0.0
    j = 0
    for i in range(len(weights)):
        odds = factor * weights[i]
        cdf += odds / (1.0 + odds)
        if cdf >= j + 0.5:
            chosen[j] = i
            j += 1
            if j == seats:
                break
    if j != seats:
        raise ArithmeticError("Lost a quadrature interval to roundoff.")
    return chosen


def _landmarks(x, starts, atoms, device):
    """A balanced two-level Voronoi rule for a packed address space."""
    h = math.isqrt(CAPACITY)
    pilot = (2 * np.arange(h) + 1) * atoms // (2 * h)
    seeds = x[pilot if starts is None else starts[pilot]]
    chart = np.empty(atoms, dtype=np.min_scalar_type(h - 1))
    # Only these approximate quadrature weights have single precision.
    # All rankings, coordinates, means and graph geometry use binary64.
    radius = np.empty(atoms, np.float64)
    for slot in tiles(atoms, x.shape[1]):
        points = x[slot if starts is None else starts[slot]]
        ids, dist = query_knn(seeds, points, k=1, device=device)
        chart[slot] = ids[:, 0]
        radius[slot] = dist[:, 0]
    radius[pilot] = -1.0
    _leverages(chart, radius, h)
    added = _systematic(radius, CAPACITY - h)
    return np.sort(np.concatenate((pilot, added)))




def _landmark_clock_py(radii):
    """Pure-Python mirror of csrc/clock.hpp::landmark_clock() using exact interval order statistics."""
    from ._scope import _interval_weights_py, _project_interval_py
    m, pilot = radii.shape
    if m < 4 or pilot < 1:
        return None
    r_hi = radii[:, pilot - 1].astype(np.float64, copy=False)
    order = np.argsort(r_hi, kind="stable")
    s_hi = r_hi[order]
    s_lo = np.sort(radii[:, 0].astype(np.float64, copy=False))
    w, _ = _interval_weights_py(s_lo, s_hi)
    if not np.any(w > 0.0):
        return None
    vals = _project_interval_py(s_hi * s_hi, w)
    tau = np.empty(m, dtype=np.float64)
    tau[order] = vals
    return tau if float(tau.max()) > float(tau.min()) else None
def _allocation(sites, device):
    """Nearest landmarks minimizing unknown Brownian row time (O(1) scratch)."""
    n = len(sites)
    pilot = min(n - 1, math.ceil(2.0 * math.log(n)))
    _, steps = compute_knn(sites, pilot, device)
    time = _landmark_clock_py(steps)
    if time is None:
        return voronoi(sites, device)
    order = np.argsort(time, kind="stable")
    groups = np.split(order, 1 + np.flatnonzero(np.diff(time[order])))

    def nearest(points):
        lower = np.full(len(points), np.inf)
        best = np.full(len(points), np.inf)
        label = np.full(len(points), n, np.int32)
        for group in groups:
            index, distance = query_knn(sites[group], points, 1, device)
            landmark = group[index[:, 0]]
            square = distance[:, 0] ** 2
            take = square < lower
            np.minimum(lower, square, out=lower)
            cost = square + np.maximum(0.0, lower - time[group[0]])
            take |= (cost < best) | ((cost == best) & (landmark < label))
            label[take], best[take] = landmark[take], cost[take]
        return label

    return nearest


def quadrature(x, device, return_spread=False):
    """All distinct sites, or a packed Voronoi quadrature of their support.

    The owner index is always in input order; each site stores its true
    population, not its inclusion probability or its number of neighbours.
    With return_spread=True, also returns each packed site within-cell
    mean squared radius E[||X - mu_i||^2 | S_i] (None when unpacked).
    """
    starts = x.starts
    n, d = x.shape
    atoms = n if starts is None else len(starts)
    if atoms <= CAPACITY:
        owner = np.empty(n, dtype=INDEX_TYPE)
        if starts is None:
            owner[x.order] = np.arange(n, dtype=INDEX_TYPE)
            sites_u, masses_u = x[:], np.ones(n, np.int64)
        else:
            masses_u = np.diff(np.r_[starts, n]).astype(np.int64)
            owner[x.order] = np.repeat(np.arange(atoms, dtype=INDEX_TYPE), masses_u)
            sites_u = x[starts]
        return (sites_u, owner, masses_u, None) if return_spread else (sites_u, owner, masses_u)

    ranks = _landmarks(x, starts, atoms, device)
    sites = x[ranks if starts is None else starts[ranks]]
    owner = np.empty(n, dtype=INDEX_TYPE)
    masses = np.zeros(CAPACITY, dtype=np.int64)
    means = np.zeros((CAPACITY, d))
    spread = np.zeros(CAPACITY)
    nearest = _allocation(sites, device)
    for slot in tiles(atoms, d):
        if starts is None:
            points = x[slot]
            counts = np.ones(len(points), dtype=np.int64)
            target = slot
        else:
            rows = starts[slot]
            points = x[rows]
            end = n if slot.stop == atoms else starts[slot.stop]
            counts = np.diff(np.r_[rows, end]).astype(np.int64)
            target = slice(rows[0], end)
        ids = nearest(points)
        _add(points, ids, means, masses, spread, counts)
        owner[x.order[target]] = ids if starts is None else np.repeat(ids, counts)
    spread /= masses
    order = canonical_row_order(means)
    rank = np.argsort(order).astype(INDEX_TYPE)
    for slot in tiles(n, 1):
        owner[slot] = rank[owner[slot]]
    if return_spread:
        return means[order], owner, masses[order], spread[order]
    return means[order], owner, masses[order]
