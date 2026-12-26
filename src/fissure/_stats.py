"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numba import njit
from scipy.special import lambertw

from ._propose import _groups, contract
from ._support import tiles


@dataclass
class _Moments:
    count: int
    mean: np.ndarray
    scatter: np.ndarray | None
    # A weighted contrast of these rows of the proposal table has exactly
    # the mean displacement of this block relative to another one.
    members: tuple = ()
    # Direct constructions with only second moments represent symmetric
    # residuals. Every observed block supplies its measured third moment.
    radial: np.ndarray | None = None
    # Low-rank factor Z (r x d, r < d) with S = Z.T @ Z so total scatter
    # storage across any partition stays strictly O(N * d), never O(k_0 * d^2).
    factor: np.ndarray | None = None

    def __post_init__(self):
        if self.radial is None:
            self.radial = np.zeros_like(self.mean)
        if self.factor is not None:
            self._trace = float(np.sum(self.factor * self.factor)) if len(self.factor) else 0.0
        else:
            self._trace = float(np.trace(self.scatter))

    def trace(self):
        return self._trace

    def to_dense(self):
        if self.factor is None:
            return self.scatter
        if len(self.factor):
            return self.factor.T @ self.factor
        d = self.mean.size
        return np.zeros((d, d), dtype=np.float64)

    def matvec(self, vector):
        if self.factor is None:
            return self.scatter @ vector
        if not len(self.factor):
            return np.zeros_like(vector)
        return self.factor.T @ (self.factor @ vector)

    def quad(self, vector):
        if self.factor is None:
            return float(vector @ (self.scatter @ vector))
        if not len(self.factor):
            return 0.0
        proj = self.factor @ vector
        return float(proj @ proj)

    def inner(self, other):
        if self.factor is None and other.factor is None:
            return float(np.sum(self.scatter * other.scatter))
        if self.factor is not None and other.factor is not None:
            if not len(self.factor) or not len(other.factor):
                return 0.0
            gram = self.factor @ other.factor.T
            return float(np.sum(gram * gram))
        fact, dense = (self.factor, other.scatter) if self.factor is not None else (other.factor, self.scatter)
        if not len(fact):
            return 0.0
        return float(np.sum((fact @ dense) * fact))

    def _shift_radial(self, center):
        delta = self.mean - center
        offset = self._trace + self.count * (delta @ delta)
        return self.radial + 2.0 * self.matvec(delta) + offset * delta

    def join(self, other):
        n = self.count + other.count
        weight = other.count / n
        change = other.mean - self.mean
        mean = self.mean + weight * change
        radial = self._shift_radial(mean) + other._shift_radial(mean)
        d = self.mean.size
        if (
            self.factor is not None
            and other.factor is not None
            and len(self.factor) + len(other.factor) + 1 < d
        ):
            bridge = math.sqrt(self.count * weight) * change
            pieces = [p for p in (self.factor, other.factor) if len(p)]
            pieces.append(bridge[None, :])
            return _Moments(
                n,
                mean,
                None,
                self.members + other.members,
                radial,
                factor=np.vstack(pieces),
            )
        dense = self.scatter.copy() if self.factor is None else self.to_dense()
        if other.factor is None:
            dense += other.scatter
        elif len(other.factor):
            dense += other.factor.T @ other.factor
        dense += (self.count * weight) * np.outer(change, change)
        return _Moments(
            n,
            mean,
            dense,
            self.members + other.members,
            radial,
        )


def _direction(vector):
    """Length and unit direction of a vector; a zero or unrepresentable one has none."""
    step = float(np.max(np.abs(vector), initial=0.0))
    if not 0.0 < step < math.inf:
        return 0.0, np.zeros_like(vector)
    scaled = vector / step
    norm = float(np.linalg.norm(scaled))
    return step * norm, scaled / norm


def _halves(t):
    """Cut sorted positions in two where the variance within both parts is least.

    Returns the number of rows below the cut, the squared distance of the two
    means and the variance of either part; no rows below if all are one point.
    """
    t = t - t.mean()
    below = np.arange(1, len(t))
    gain = np.cumsum(t)[:-1] ** 2 / (below * (len(t) - below))
    gain[t[1:] == t[:-1]] = -1.0
    if not len(gain) or gain.max() < 0.0:
        return 0, 0.0, 0.0, 0.0
    cut = int(np.argmax(gain)) + 1
    low, high = t[:cut], t[cut:]
    return cut, float(high.mean() - low.mean()) ** 2, float(low.var()), float(high.var())


def _one_mode(n, below, gap2, low, high):
    """Affinity of what separates the two halves beyond the reach of one mode.

    The cut has the least variance within the halves, so both means lie
    r = sqrt(gap2) / 2 from it. If the rows have one mode, the density falls
    away from the cut on the side without it. That half is a mixture of uniform
    laws from the cut on: its variance is at least r^2 / 3 (Khintchine), and its
    density at the cut at least its mass over 2 r. The other half keeps that
    density up to the mode, and has the least variance with an atom there. With
    rho the lighter over the heavier mass and s = sqrt(1 - rho) this gives
        v_light >= r^2 / 3,   v_heavy >= r^2 rho (1 + 3 s) / (3 (1 + s)^3),
    and nothing sharper: both are attained.
    """
    if not below:
        return 1.0
    light, heavy = (low, high) if 2 * below <= n else (high, low)
    rho = min(below, n - below) / max(below, n - below)
    s = math.sqrt(1.0 - rho)
    excess = gap2 - 12.0 * min(light, heavy * (1.0 + s) ** 3 / (rho * (1.0 + 3.0 * s)))
    if excess <= 0.0:
        return 1.0
    return math.exp(-0.25 * excess / (low + high)) if low + high > 0.0 else 0.0


def _spread_distance(left, right, av, bv, along, length, axis, rank, line):
    """Negative log overlap of the spreads of two blocks.

    Either each block has a spread of its own, or both belong to one population
    whose spread changes along the line of their centres. In that case
    - the rows on the line have one mode. Two parts of it may differ in their
      variance along the line as they like,
    - across the line, the mean slope of the log variance between the centres
      lies between the slopes inside the two blocks,
    - the gradient of the spread inside the blocks runs along the line; count
      the share of it that does.
    """
    if not (0.0 < av < math.inf and 0.0 < bv < math.inf) or not left.mean.size:
        return 0.0
    apart = _scale_distance(av, bv, left.count, right.count, rank)
    if not apart > 0.0 or length <= 0.0:
        return max(0.0, apart)
    rows = line()
    halves, cubes = _halves(np.sort(np.concatenate(rows))), [float(np.sum((t - t.mean()) ** 3)) for t in rows]
    across, slopes = [], []
    for block, variance, form, cube in zip((left, right), (av, bv), along, cubes):
        rest = variance - form / block.count
        moment = float(block.radial @ axis) - cube
        across.append(rest)
        slopes.append(length * moment / (form * rest) if form * rest > 0.0 else 0.0)
    ratio = math.log(across[0]) - math.log(across[1]) if min(across) > 0.0 else 0.0
    half = 0.5 * (ratio - min(max(ratio, min(slopes)), max(slopes)))
    if abs(2.0 * half) >= abs(math.log(av) - math.log(bv)):
        return apart  # the trend explains nothing
    joint = min(apart, _scale_distance(math.exp(half), math.exp(-half), left.count, right.count, rank))
    share = float(_direction(left.radial / av + right.radial / bv)[1] @ axis) ** 2
    share *= _one_mode(left.count + right.count, *halves)
    if share <= 0.0:
        return apart
    rest = math.log1p(-share) if share < 1.0 else -math.inf
    return float(-np.logaddexp(math.log(share) - joint, rest - apart))


def _blocks(x, labels, owner):
    """Visit all observations of each block, in a bounded work buffer."""
    for slot in tiles(len(x), x.raw.shape[1]):
        groups = labels[owner[x.order[slot]]]
        rank = np.argsort(groups, kind="stable")
        y = groups[rank]
        values = x[slot.start + rank]
        starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
        for a, b in zip(starts, starts[1:]):
            yield y[a], values[a:b]


def _log_odds(p):
    """Log odds of a probability, bounded one rounding unit away from certainty."""
    p = min(p, 1.0 - np.finfo(float).eps)
    return math.log(p) - math.log1p(-p) if p > 0.0 else -math.inf


def _contrasts(counts, means):
    """Thin SVD on the constant-free row space of weighted centres.

    The intercept is orthogonal to every mean difference. Reflect it onto
    the first coordinate, omit that coordinate from the decomposition and
    undo the reflection. A null singular value for the intercept could
    otherwise dominate an almost noiseless contrast through roundoff.
    """
    root = np.sqrt(counts)
    normal = root.copy()
    normal[0] += np.linalg.norm(root)
    normal /= np.linalg.norm(normal)
    table = root[:, None] * means
    table -= np.outer(normal, 2.0 * (normal @ table))
    u, singular, axes = np.linalg.svd(table[1:], full_matrices=False)
    directions = np.vstack((np.zeros(len(singular)), u))
    directions -= np.outer(normal, 2.0 * (normal @ directions))
    return root, directions, singular**2 / max(1, len(root) - 1), axes


def _scale_distance(av, bv, a, b, rank):
    """Gaussian affinity profiled over uncertainty in the two scales.

    For latent variances u,v, pay the negative log affinity plus each
    side's residual likelihood loss. Up to a common factor rank / 2,
    minimize log cosh(log(u/v) / 2) + a f(av/u) + b f(bv/v), where
    f(t) = t - 1 - log t. The objective is convex in log u, log v.
    Its derivatives require av/u = 1 + t/(2a), bv/v = 1 - t/(2b),
    t = (u-v)/(u+v). The root in (-1, 1) is the rationalized one.
    """
    # Normalize before forming the quadratic. The input unit cancels.
    total = av + bv
    x = av / total
    y = bv / total
    p = x / (2.0 * b)
    q = y / (2.0 * a)
    linear = 1.0 + p + q
    gap = (av - bv) / total
    t = 2.0 * gap / (linear + math.sqrt(linear**2 - 4.0 * (p - q) * gap))
    first, second = t / (2.0 * a), -t / (2.0 * b)
    la, lb = math.log1p(first), math.log1p(second)
    shift = (math.log(av) - math.log(bv)) - (la - lb)
    affinity = math.log1p(2.0 * math.sinh(0.25 * shift)**2)
    return 0.5 * rank * (affinity + a * (first - la) + b * (second - lb))


def _longest_eig_py(block):
    """Largest eigenvalue of a block's scatter matrix, cached on the block."""
    cached = getattr(block, "_longest_cache", None)
    if cached is not None:
        return cached
    if block.factor is not None and len(block.factor) < len(block.mean):
        if len(block.factor) == 0:
            val = 0.0
        else:
            val = float(np.linalg.eigvalsh(block.factor @ block.factor.T)[-1])
    else:
        val = float(np.linalg.eigvalsh(block.to_dense())[-1])
    block._longest_cache = max(0.0, val)
    return block._longest_cache


def _stretched_py(block, along):
    """Probability that a direction is the longest axis of a block, given the scatter along it."""
    trace = block.trace()
    if not trace > 0.0:
        return 0.0
    free = block.count - 1.0
    if not free > 0.0:
        return 0.0
    square = block.inner(block)
    share = square / trace**2
    typical = trace * max(0.0, share - (1.0 - share) * (1.0 + 2.0 * share) / free)
    if along <= typical * (1.0 + 2.0**-33):
        return 0.0
    longest = _longest_eig_py(block)
    rest = trace - longest
    other = max(0.0, square - longest**2) / rest if rest > 2.0**-33 * longest else 0.0
    if longest <= other * (1.0 + 2.0**-33):
        return 0.0
    longest *= 1.0 - rest / (free * (longest - other))
    span = longest - typical
    return min(1.0, (along - typical) * span / (span**2 + 2.0 * longest**2 / free)) if span > 0.0 else 0.0


@dataclass
class _Contact:
    """The terms of a merge test that depend on the two blocks alone."""

    base: float
    residual: float
    spread: float
    innovation: float
    resolved: float
    reach: object  # evaluated only when nothing else joins the two

    def overlap(self):
        chart = 0.0
        if math.isfinite(self.residual):
            unseen = math.log(self.residual) if self.residual > 0.0 else -math.inf
            chart = np.logaddexp(unseen, -self.spread) - math.log1p(self.residual)
        chart -= math.log1p(self.innovation / (1.0 + self.residual))
        return float(max(self.resolved, chart))

    @cached_property
    def margin(self):
        margin = self.base + self.overlap()
        return margin if margin >= 0.0 else max(margin, min(self.base, 0.0) + self.reach())


def _crowd(m, n):
    """Log of the largest factor t by which chance crowds m of n rows.

    A region where m / t rows are expected holds m of them at a price of
    m (log t - 1 + 1 / t) nats, and the table has n t / m such regions. One
    row is a crowd of any size.
    """
    if m <= 1:
        return math.inf
    s = (m + math.log(n / m)) / (m - 1.0)
    return s + float(lambertw(-m / (m - 1.0) * math.exp(-s)).real)


@dataclass
class _Frame:
    """The frame of all merge tests between groups of blocks."""

    variance: float
    rank: float
    home: np.ndarray  # the group of every block
    volume: np.ndarray  # of every block
    origin: np.ndarray  # of every block: the mean place of the rows that its group reaches
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray
    rows: tuple  # the measure, its rows block after block, and where each block starts

    def _positions(self, block, axis):
        """Rows of a block along a direction."""
        x, order, start = self.rows
        return np.concatenate([tile @ axis for b in block.members for tile in x.blocks(order[start[b]:start[b + 1]])])

    def contact(self, left, right, base, residual):
        a, b, d = left.count, right.count, left.mean.size
        mass = a * b / (a + b)
        av, bv = (left.trace() + self.variance) / a, (right.trace() + self.variance) / b
        delta = left.mean - right.mean
        length, axis = _direction(delta)
        along = left.quad(axis), right.quad(axis)
        spread = _spread_distance(
            left, right, av, bv, along, length, axis, self.rank,
            lambda: [self._positions(block, axis) for block in (left, right)],
        )

        # Two centres drawn around that of the rows in reach, in as many
        # directions as the rows of a block take, against one.
        both = list(left.members + right.members)
        origin = np.average(self.origin[both], axis=0, weights=self.volume[both])
        scale = float(np.sum((left.mean - origin) ** 2) + np.sum((right.mean - origin) ** 2)) / (av + bv)
        prior = 0.25 * self.rank * math.log1p(scale)
        information = 0.5 * self.rank * (scale / (1.0 + scale)) ** 2
        precision = math.log(information) - math.log1p(information) if information else -math.inf
        distance = 0.25 * self.rank * float(delta @ delta) / (av + bv)

        # The displacement against the motions of all other contrasts.
        iso = 2.0 * self.variance / d
        scatter = left.to_dense() + right.to_dense()
        scatter.flat[:: d + 1] += iso
        trace, square = scatter.trace(), float(np.sum(scatter * scatter))
        level = scatter.copy()
        level.flat[:: d + 1] -= trace / d
        directional = float(np.sum(level * level)) / square
        variance = trace / ((a + b) * self.rank)
        spherical = trace**2 / (d * square)
        kept = variance / (variance + directional * self.power)
        own, other = self.home[list(left.members)], self.home[list(right.members)]
        increment = second = 0.0
        if own[0] == other[0]:
            # Pieces of one group: orthogonal to all motions between groups.
            along_axes = self.axes @ delta
            energy = mass * float(kept @ along_axes**2 + max(0.0, delta @ delta - along_axes @ along_axes)) / variance
        else:
            contrast = np.zeros_like(self.root_counts)
            contrast[own] = math.sqrt(mass) / a
            contrast[other] = -math.sqrt(mass) / b
            contrast *= self.root_counts
            projection = self.directions.T @ contrast
            unexplained = 0.0
            if len(projection) < len(contrast) - 1:
                remainder = contrast - self.directions @ projection
                unexplained = remainder @ remainder
            ratio = self.power / (variance + directional * self.power)
            loss, weights = directional * ratio, projection**2
            denominator = unexplained + weights @ kept
            energy = (len(contrast) - 1) * (weights @ ratio) / denominator
            increment = (weights @ (kept * loss)) / denominator
            second = (weights @ (kept**2 * loss)) / denominator
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        fisher = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)
        # The displacement first makes up for the variance missing along its line.
        lack = max(0.0, 1.0 - (sum(along) + iso) / ((a + b) * variance))
        excess = max(0.0, (energy - (a + b) * lack) / dimension - 1.0)
        units = a + b + 1
        gain = units * math.log1p(excess / units) - math.log1p(excess)
        entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
        innovation = float(np.logaddexp(0.0, fisher * spherical * gain - entropy)) / mass

        resolved = precision + prior - distance - spread - innovation

        def reach():
            longest = left.count * _stretched_py(left, along[0]) + right.count * _stretched_py(right, along[1])
            if longest > 0.0:
                rows = np.sort(np.concatenate([self._positions(block, axis) for block in (left, right)]))
                longest *= _one_mode(len(rows), *_halves(rows)) / (left.count + right.count)
            return _log_odds(longest)

        return _Contact(base, residual, spread, innovation, resolved, reach)


def _sum_scatter(parts, d):
    """Accumulate sum of block scatter matrices using O(d^2) scratch via chunked BLAS."""
    total = np.zeros((d, d), dtype=np.float64)
    buf = []
    rows = 0
    for part in parts:
        if part.factor is None:
            total += part.scatter
        elif len(part.factor):
            buf.append(part.factor)
            rows += len(part.factor)
            if rows >= d:
                mat = np.vstack(buf)
                total += mat.T @ mat
                buf.clear()
                rows = 0
    if buf:
        mat = np.vstack(buf)
        total += mat.T @ mat
    return total


def _moments(x, labels, owner, k, d):
    """Moments of all blocks of a partition."""
    parts = [None] * k
    for i, block in _blocks(x, labels, owner):
        mean = block.mean(axis=0)
        delta = block - mean
        radius2 = np.einsum("ij,ij->i", delta, delta)
        radial = delta.T @ (radius2 - radius2.mean())
        if len(block) < d:
            factor = delta if len(block) > 1 else np.empty((0, d), dtype=np.float64)
            part = _Moments(len(block), mean, None, radial=radial, factor=factor)
        else:
            part = _Moments(len(block), mean, delta.T @ delta, radial=radial)
        parts[i] = part if parts[i] is None else parts[i].join(part)
    for i, part in enumerate(parts):
        part.members = (i,)
    return parts


class _Blocks:
    """The proposed blocks of a table, and what any grouping of them says about all others."""

    def __init__(self, x, dimension, labels, owner, quotient):
        self.quotient, self.volume = quotient, np.asarray(quotient.sum(axis=1)).ravel()
        self.parts = _moments(x, labels, owner, len(self.volume), dimension)
        block = labels[owner[x.order]]
        self.rows = x, np.argsort(block, kind="stable"), np.r_[0, np.cumsum(np.bincount(block, minlength=len(self.parts)))]
        self.counts = np.array([part.count for part in self.parts], dtype=np.float64)
        self.means = np.stack([part.mean for part in self.parts])
        self.traces = np.array([part.trace() for part in self.parts])
        self.scatter = _sum_scatter(self.parts, dimension)

    def _groups(self, home):
        """Count, mean, variance, volume and contacts of every group, and the share of every group in its reach.

        In reach of a group are the rows that a walk from it visits in as many
        steps as there are rows where it goes, on average over an exponential
        law: the least such number of steps, from the rows of the group on. A
        population that shares less than a quarter of the contacts of one row
        with all others is on its own, however many rows lie elsewhere.
        """
        member = np.equal.outer(np.arange(home.max() + 1), home).astype(float)
        count, volume = member @ self.counts, member @ self.volume
        mean = member @ (self.counts[:, None] * self.means) / count[:, None]
        variance = member @ (self.traces + self.counts * np.sum((self.means - mean[home]) ** 2, axis=1)) / count
        links = member @ (self.quotient @ member.T)
        np.fill_diagonal(links, 0.0)
        leaving = np.diag(links.sum(axis=1)) - links
        steps, seen = np.zeros(len(count)), count
        while np.any(seen > steps * (1.0 + math.sqrt(np.finfo(float).eps))):
            steps = np.maximum(steps, seen)
            share = np.stack([np.linalg.solve(np.diag(volume) + t * leaving, start) for t, start in zip(steps, np.eye(len(count)))]) * volume
            seen = share.sum(axis=1) ** 2 / (share**2 / count).sum(axis=1)  # rows that share the visits
        return count, mean, variance, volume, links, share

    def frame(self, home):
        """The frame of all merge tests between groups, or inside of them."""
        count, mean, variance, volume, links, share = self._groups(home)
        # One prior observation from the stationary walk. Conditional on a
        # step between groups, draw one observation at each endpoint. Half
        # their expected squared distance equals within-group variance plus
        # between-group displacement energy. A remote population cannot
        # inflate a local scale just by translating away from all its neighbours.
        i, j = np.nonzero(links)
        prior, d = (volume @ variance + 0.5 * links[i, j] @ np.sum((mean[i] - mean[j]) ** 2, axis=1)) / volume.sum(), mean.shape[1]
        gap = self.means - mean[home]
        within = self.scatter + (self.counts[:, None] * gap).T @ gap
        within.flat[:: d + 1] += prior / d
        rank = within.trace() ** 2 / np.sum(within * within)
        return _Frame(prior, rank, home, self.volume, (share @ mean)[home], *_contrasts(count, mean), self.rows)

    def level(self, home):
        """Squared distance up to which two parts of a group are one: half the typical distance of two rows.

        First, for every group, the median of the mean squares between its
        rows and those in its reach; then the median of these medians over the
        rows in reach. A group at the rim is far from all others, but they are
        not far from each other.
        """
        _, mean, variance, _, _, share = self._groups(home)
        apart = np.sum((mean[:, None] - mean[None]) ** 2, axis=2) + variance[:, None] + variance[None]

        def median(values, weights):
            order = np.argsort(values, kind="stable")
            below = np.cumsum(weights[order])
            return values[order[np.argmax(below >= 0.5 * below[-1])]]

        typical = np.array([median(row, weight) for row, weight in zip(apart, share)])
        return np.array([0.25 * median(typical, weight) for weight in share])


def _dot(x, y):
    return np.einsum("i,i->", x, y)


def _voltage(energy, injection, n):
    """Solve the pair's unit-current problem without subtracting near equals.

    If c is the indicator of the left block, a=Lc and C=c'Lc, eliminating
    the voltage jump along c gives the two-null-mode problem

        (L - aa'/C) z = g - a/C,     C R = 1 + C (g - a/C)' z.

    Thus even a cut C far below machine precision relative to vertex degree
    is represented explicitly. C is never added to, then subtracted from, a
    within-block sum. In scaled coordinates the remaining null directions
    are the two degree-weighted block constants.
    """
    crossing = energy[:n, n:]
    conductance = float(crossing.sum())
    left = np.asarray(crossing.sum(axis=1)).ravel() / conductance
    right = np.asarray(crossing.sum(axis=0)).ravel() / conductance
    boundary = np.concatenate((left, -right))
    degree = np.asarray(energy.sum(axis=1)).ravel()
    inv = 1.0 / np.sqrt(degree)
    column = (boundary * math.sqrt(conductance)) * inv
    first = np.sqrt(degree[:n] / degree[:n].sum())
    second = np.sqrt(degree[n:] / degree[n:].sum())

    def project(x):
        x[:n] -= first * _dot(first, x[:n])
        x[n:] -= second * _dot(second, x[n:])
        return x

    in_term = inv * injection
    out_term = inv * boundary
    size = _dot(in_term, in_term) + _dot(out_term, out_term)
    r = project(in_term - out_term)
    direction = r.copy()
    solution = np.zeros_like(r)
    rr = _dot(r, r)
    eps = np.finfo(float).eps
    tolerance = eps * max(rr, eps * size)
    value = 0.0
    while rr > tolerance:
        product = direction - inv * (energy @ (inv * direction))
        product -= column * _dot(column, direction)
        project(product)
        curvature = _dot(direction, product)
        if not curvature > 0.0:
            raise ArithmeticError("The connected diffusion operator lost positive curvature.")
        step = rr / curvature
        value += conductance * step * rr
        solution += step * direction
        r -= step * product
        project(r)
        update = _dot(r, r)
        direction *= update / rr
        direction += r
        rr = update
    # Voltage multiplied by C; subtracting a single global constant is free.
    voltage = solution * inv * conductance
    voltage[:n] += 1.0 - _dot(boundary, voltage)
    return voltage, value, conductance


@njit(cache=True, nogil=True)
def _contour_areas(ip, js, weights, order):
    """All prefix cut areas in voltage order, using only positive sums.

    An edge at ranks i < j contributes to the interval [i, j). Decompose
    each interval into disjoint nodes of a segment tree and propagate the
    weights to its leaves. No subtraction of two large sums can erase a
    weak link. Leaves 0..n-2 are the n-1 possible boundaries.
    """
    n = len(order)
    rank = np.empty(n, np.int64)
    for i, vertex in enumerate(order):
        rank[vertex] = i
    tree = np.zeros(2 * n)
    for i in range(n):
        v = order[i]
        for p in range(ip[v], ip[v + 1]):
            j = rank[js[p]]
            if j <= i:
                continue
            lo, hi = n + i, n + j
            while lo < hi:
                # Odd endpoints contribute a boundary node. Deposit zero
                # for aligned endpoints to avoid two branches per level.
                tree[lo] += (lo & 1) * weights[p]
                tree[hi - 1] += (hi & 1) * weights[p]
                lo = (lo + 1) >> 1
                hi >>= 1
    for i in range(1, n):
        tree[2 * i] += tree[i]
        tree[2 * i + 1] += tree[i]
    return tree[n:-1]


def _interface(variation, voltage, current, volumes, mass, resistance, cut):
    """Return two readings of the width of a passage: its thinnest contour and its mean one.

    The unit injection gives the contrast F across each voltage level. Its
    correlation squared with the original indicator is F² mass / level_mass.
    The two-way alignment (F * correlation)² discounts a spurious small
    contour, with no lower bound on either population's size. Include the
    input boundary in the same minimization; there both factors are one. The
    mean weighs every contour by the energy that the current spends there. The
    third result is the mean share of the current that all contours carry.
    """
    order = np.argsort(voltage, kind="stable")
    width = np.diff(voltage[order])
    flow = -np.cumsum(current[order])[:-1]
    degree = volumes[order]
    prefix = np.cumsum(degree)[:-1]
    suffix = np.cumsum(degree[::-1])[-2::-1]
    level_mass = prefix * suffix / (prefix + suffix)
    area = _contour_areas(variation.indptr, variation.indices, variation.data, order)
    spent = np.abs(flow) * width
    thinnest = _thinnest(area, flow**4 * mass / level_mass, width, cut)
    return thinnest, _dot(area, spent) / spent.sum(), _dot(flow * flow, width) / resistance


def _thinnest(area, alignment, width, cut):
    # Only distinct voltage levels define an indicator. A level of zero
    # contrast has infinite cost, by continuity.
    use = (width > 0) & (alignment > 0)
    return np.min(area[use] / alignment[use], initial=cut)


def _passage(thinnest, mean, share, passed, count, total):
    """Width of a passage from two readings and the rows that cross it.

    It is as wide as its mean contour, unless the rows that cross it support
    that it is as narrow as its thinnest one, over the mean ``share`` of the
    current that all contours carry. ``passed`` holds the contacts of every
    site with the other side; m = (sum f)² / sum f² rows set the passage, to
    first order in each of them. They would be m u, with u = mean / thin, under
    the first reading. A Poisson count tells the two apart by m (u - 1 - log u)
    nats, against the n / (m u) places at which a gap can appear by chance:
    regions that should hold as many rows. The log width is the mean under
    these odds.

    No passage is narrower than its thinnest contour. Where the mean one is,
    the sides themselves thin out, as the arms of a heavy-tailed cloud do.
    """
    if not thinnest < mean:
        return thinnest
    thin = thinnest / share
    if not thin < mean:
        return mean
    if not thin > 0.0:
        return thin
    crossing = passed[0].sum() ** 2 / sum(float(f @ (f / n)) for f, n in zip(passed, count))
    gap = math.log(mean) - math.log(thin)
    places = max(1.0, total / crossing * math.exp(-gap))
    doubt = places * math.exp(max(-745.0, crossing * (gap - math.expm1(min(gap, 700.0)))))
    return thin * math.exp(gap * (doubt / (1.0 + doubt)))


def _mouth(w, energy, own, others):
    """Resistance of one block to all others, taken together as one conductor without end.

    The current enters over the volume of the block and leaves through its
    contacts e with the others, which lie at zero. As for a pair, the jump at
    the boundary is eliminated: with C = sum(e) and L the Laplacian inside,
        (L + diag(e) - e e'/C) z = q - e/C,   C R = 1 + C (q - e/C)' z.
    """
    inside = energy[own][:, own]
    out = np.asarray(energy[own][:, others].sum(axis=1)).ravel()
    volume = np.asarray(w[own].sum(axis=1)).ravel()
    conductance, mass = float(out.sum()), float(volume.sum())
    current, boundary = volume / mass, out / conductance
    degree = np.asarray(inside.sum(axis=1)).ravel() + out
    inv, null = 1.0 / np.sqrt(degree), np.sqrt(degree / degree.sum())
    column = boundary * math.sqrt(conductance) * inv
    r = inv * (current - boundary)
    r -= null * _dot(null, r)
    direction, rr, value = r.copy(), _dot(r, r), 0.0
    tolerance = np.finfo(float).eps * rr
    while rr > tolerance:
        product = direction - inv * (inside @ (inv * direction)) - column * _dot(column, direction)
        product -= null * _dot(null, product)
        curvature = _dot(direction, product)
        if not curvature > 0.0:
            raise ArithmeticError("The connected diffusion operator lost positive curvature.")
        step = rr / curvature
        value += conductance * step * rr
        r -= step * product
        r -= null * _dot(null, r)
        update = _dot(r, r)
        direction = r + direction * (update / rr)
        rr = update
    return (1.0 + value) / conductance, mass


def _stretch(clock, residual, conductance, perimeter, mass):
    """Log time of the walk between two sides, relative to the same mass in one uniform strip."""
    return math.log1p(residual) - math.log(conductance) + clock - math.log(mass / 3.0) + 2.0 * math.log(perimeter)


def _pair(w, energy, variation, left, right, count):
    """Geometry of one adjacent pair: residual, conductance, width of the passage, harmonic volume."""
    rows, n = np.concatenate((left, right)), len(left)
    volume = np.asarray(w[rows][:, rows].sum(axis=1)).ravel()
    area = variation[rows][:, rows]
    va, vb = volume[:n].sum(), volume[n:].sum()
    mass = va * vb / (va + vb)
    current = volume.copy()
    current[:n] /= va
    current[n:] /= -vb
    voltage, residual, conductance = _voltage(energy[rows][:, rows], current, n)
    readings = _interface(area, voltage, current, volume, mass, 1.0 + residual, area[:n, n:].sum())
    across = w[left][:, right]
    passed = [np.asarray(across.sum(axis=side)).ravel() for side in (1, 0)]
    return residual, conductance, _passage(*readings, passed, [count[left], count[right]], count[rows].sum()), mass


def _frontier(links, volume, home):
    """The maximum-contact spanning forest of the blocks of every home in decreasing score order (Kruskal)."""
    parent = list(range(len(links)))

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    edges = [
        (-cut / math.sqrt(volume[i] + volume[j]), i, j)
        for i, row in enumerate(links) for j, cut in row.items()
        if i < j and home[i] == home[j]
    ]
    for _, i, j in sorted(edges):
        a, b = root(i), root(j)
        if a != b:
            parent[a] = b
            yield i, j


def coarsen(x, dimension, owner, coarse, z, w, energy, variation, clock, spread=None):
    """Merge the strongest contact without an interface until every contact shows one.

    Pieces ``z`` of one group of ``coarse`` meet first, in the frame of these
    groups. What is left of them makes the frame in which all others meet.
    Returns the labels, the number of pairs tested, the merges in order and
    the squared distance up to which two parts of each group are one.
    """
    group = _groups(z)
    k = len(group)
    quotient = contract(w, z)
    links = [dict() for _ in group]
    for i, j, value in zip(*_edges(quotient)):
        if i != j:
            links[i][j] = value
    if not any(links):
        return z, 0, [], np.zeros(k)  # no adjacent pair anywhere in the graph
    blocks = _Blocks(x, dimension, z, owner, quotient)
    parts, volume = list(blocks.parts), blocks.volume.copy()
    count = np.bincount(owner, minlength=len(z)).astype(float)
    log_clock, everything = math.log(clock), volume.sum()
    packed = np.bincount(z, weights=np.zeros(len(z)) if spread is None else count * spread, minlength=k)
    generation, node, merges = list(range(k)), list(range(k)), []
    tested, exits, pairs = {}, {}, 0

    def contact(i, j):
        key = generation[i], generation[j]
        if key not in tested:
            geometry = _pair(w, energy, variation, group[i], group[j], count)
            tested[key] = frame.contact(parts[i], parts[j], _stretch(log_clock, *geometry), geometry[0])
        return tested[key]

    def away(i):
        """How open one block is to all others together.

        Escapes over different contacts add up. A block that leaves quickly over
        many contacts, each of them narrow, is no population of its own.
        """
        if generation[i] not in exits:
            others = np.setdiff1d(np.arange(len(z)), group[i])
            resistance, mass = _mouth(w, energy, group[i], others)
            # What a walker from anywhere in the block covers inside of it
            # until it leaves, in squared lengths, against the variance of the
            # block: twice as much for a level of any factor of a product.
            stay = max(0.0, 1.0 - sum(links[i].values()) / volume[i])
            walked = resistance * mass * (1.0 - mass / everything) * stay
            within = (parts[i].trace() - packed[i]) / parts[i].count
            exits[generation[i]] = -math.inf if within <= 0.0 else math.log(2.0 * within / walked) if walked > 0.0 else math.inf
        return exits[generation[i]]

    def open_(i, j):
        """How open two blocks are: real exits resist better than those of a factor
        and better than those of a crowd that chance makes of the smaller block."""
        least = min(away(i), away(j))
        if least == -math.inf:
            return least
        return least + _crowd(min(parts[i].count, parts[j].count), len(x))

    def join(i, j, margin):
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
        group[i] = np.concatenate((group[i], group[j]))
        group[j] = None
        parts[i] = parts[i].join(parts[j])
        parts[j] = None
        volume[i] += volume[j]
        packed[i] += packed[j]
        links[i].pop(j, None)
        links[j].pop(i, None)
        for t, weight in links[j].items():
            del links[t][j]
            links[i][t] = links[t][i] = links[i].get(t, 0.0) + weight
        links[j].clear()

    def groups():
        """The group of every block."""
        out = np.empty(k, dtype=np.int64)
        for label, part in enumerate(part for part in parts if part is not None):
            out[list(part.members)] = label
        return out

    home = np.empty(k, dtype=np.int64)
    home[z] = coarse
    for within in (True, False):
        home = home if within else groups()
        frame = blocks.frame(home)
        tested.clear()
        while True:
            # The strongest contact without an interface goes first.
            forest = list(_frontier(links, volume, home if within else np.zeros(k)))
            found = next(((i, j, m) for i, j in forest if (m := contact(i, j).margin) >= 0.0), None)
            if found is not None:
                join(*found)
                continue
            # What leaks over all contacts together closes at once.
            sweep = [(i, j, m) for i, j in forest if (m := open_(i, j)) >= 0.0]
            if not sweep:
                break
            into = list(range(k))
            for i, j, margin in sweep:
                while into[i] != i:
                    i = into[i]
                while into[j] != j:
                    j = into[j]
                join(i, j, margin)
                into[j] = i
        pairs += len(tested)

    final = groups()
    return final[z].astype(z.dtype), pairs, merges, blocks.level(final)


def _edges(quotient):
    terms = quotient.tocoo()
    return terms.row, terms.col, terms.data
