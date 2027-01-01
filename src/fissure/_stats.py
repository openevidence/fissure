"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ._jit import njit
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
        added = np.zeros(len(kept))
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
            added = projection * np.sqrt(kept * loss / denominator)
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        fisher = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)
        if not untouched:
            # What the motions between groups have in every direction alike is no surface that groups lie on.
            explained, turn = np.linalg.eigh(np.diag(kept) + np.outer(added, added))
            if explained[-1] < 1.0:
                explained = 1.0 / (1.0 / explained - 1.0 / explained[-1] + 1.0)
                energy = mass * float(explained @ (turn.T @ (self.axes @ delta)) ** 2) / variance
                dimension, fisher = explained.sum(), 0.5 * explained @ explained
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

    @classmethod
    def told(cls, told, quotient):
        """The same for groups known by what ``tell`` gives; enough for their level."""
        blocks = object.__new__(cls)
        blocks.quotient, blocks.volume = quotient, np.asarray(quotient.sum(axis=1)).ravel()
        blocks.counts, blocks.means, error = told
        blocks.traces = error * np.maximum(1.0, blocks.counts - 1.0) * blocks.counts
        return blocks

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


def _hy_exit_context(sites, w):
    """Precompute stationary L2-normalized site coordinates and per-edge inverse velocity-clock rates."""
    from scipy import sparse as _sp
    w_csr = w.tocsr()
    n_s = w_csr.shape[0]
    ones = _sp.csr_matrix((np.ones(w_csr.nnz, dtype=np.float64), w_csr.indices.copy(), w_csr.indptr.copy()), shape=w_csr.shape)
    if n_s <= 1 or w_csr.nnz == 0 or sites.shape[1] == 0:
        return ones, np.empty((n_s, 0), dtype=np.float64), 0.0, np.zeros(n_s, dtype=np.float64), 0.0
    deg = np.asarray(w_csr.sum(axis=1)).ravel().astype(np.float64)
    tot_d = float(deg.sum())
    if not tot_d > 0.0:
        return ones, np.empty((n_s, 0), dtype=np.float64), 0.0, deg, 0.0
    pi = deg / tot_d
    xc = sites.astype(np.float64) - pi @ sites.astype(np.float64)
    max_abs = float(np.max(np.abs(xc))) if xc.size else 0.0
    if not (max_abs > 0.0 and math.isfinite(max_abs)):
        return ones, xc, 0.0, deg, tot_d
    _, exp = math.frexp(max_abs)
    exp = max(-1000, min(1000, exp))
    xc = xc * math.ldexp(1.0, -exp)
    s_scaled = math.sqrt(float(np.einsum("i,ij,ij->", pi, xc, xc)))
    sigma_x = math.ldexp(s_scaled, exp)
    if not (s_scaled > 0.0 and math.isfinite(s_scaled) and math.isfinite(sigma_x)):
        return ones, xc, 0.0, deg, tot_d
    xc = xc / s_scaled
    inv_d = np.where(deg > 0.0, 1.0 / np.where(deg > 0.0, deg, 1.0), 0.0)
    rows_e = np.repeat(np.arange(n_s, dtype=np.int32), np.diff(w_csr.indptr))
    cols_e = w_csr.indices
    inv_l = np.ones(w_csr.nnz, dtype=np.float64)
    if n_s < xc.shape[1] and n_s <= 8192:
        g_xx = xc @ xc.T
        g_vx = g_xx - (w_csr @ g_xx) * inv_d[:, None]
        txv = np.ascontiguousarray(g_vx.T)
        step = 20000
        for s0 in range(0, w_csr.nnz, step):
            s1 = min(w_csr.nnz, s0 + step)
            ru, rv = rows_e[s0:s1], cols_e[s0:s1]
            dx = g_xx[ru] - g_xx[rv]
            dv = txv[ru] - txv[rv]
            num = (dv * dv) @ pi
            den = (dx * dv) @ pi
            good = (ru != rv) & (den > 1e-18 * np.maximum(1.0, np.abs(num)))
            inv_l[s0:s1] = np.where(good, den / np.maximum(num, 1e-18), 1.0)
    else:
        edge_num = np.zeros(w_csr.nnz, dtype=np.float64)
        edge_den = np.zeros(w_csr.nnz, dtype=np.float64)
        slab = 64
        for c0 in range(0, xc.shape[1], slab):
            xs = xc[:, c0:c0 + slab]
            gs = (deg[:, None] * xs - (w_csr @ xs)) / tot_d
            vs = gs * (tot_d * inv_d)[:, None]
            hs = (deg[:, None] * vs - (w_csr @ vs)) / tot_d
            b_s = xc.T @ gs
            q_s = xc.T @ hs
            bx_s = xc @ b_s
            qx_s = xc @ q_s
            step = 100000
            for s0 in range(0, w_csr.nnz, step):
                s1 = min(w_csr.nnz, s0 + step)
                ru, rv = rows_e[s0:s1], cols_e[s0:s1]
                dx = xs[ru] - xs[rv]
                edge_num[s0:s1] += np.einsum("ij,ij->i", dx, qx_s[ru] - qx_s[rv])
                edge_den[s0:s1] += np.einsum("ij,ij->i", dx, bx_s[ru] - bx_s[rv])
        good = (rows_e != cols_e) & (edge_den > 1e-18 * np.maximum(1.0, np.abs(edge_num)))
        inv_l = np.where(good, edge_den / np.maximum(edge_num, 1e-18), 1.0)
    return _sp.csr_matrix((inv_l, w_csr.indices.copy(), w_csr.indptr.copy()), shape=w_csr.shape), xc, sigma_x, deg, tot_d


def _hy_inv_lam(sites, w):
    """Per-edge inverse velocity-clock rate (d' B d) / (d' Q d) on the site contact graph."""
    return _hy_exit_context(sites, w)[0]


def _mouth(w, energy, own, others, inv_lam=None, *, xc=None, sigma_x=0.0, deg=None, tot_d=0.0, w_edges=None, prop_of_site=None):
    """Variance-capped velocity-clock exit geometry of one block against all others as one grounded conductor.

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
    x_vec = np.zeros_like(r)
    tolerance = np.finfo(float).eps * rr
    while rr > tolerance:
        product = direction - inv * (inside @ (inv * direction)) - column * _dot(column, direction)
        product -= null * _dot(null, product)
        curvature = _dot(direction, product)
        if not curvature > 0.0:
            raise ArithmeticError("The connected diffusion operator lost positive curvature.")
        step = rr / curvature
        x_vec += step * direction
        value += conductance * step * rr
        r -= step * product
        r -= null * _dot(null, r)
        update = _dot(r, r)
        direction = r + direction * (update / rr)
        rr = update
    if inv_lam is None:
        return (1.0 + value) / conductance, mass
    # Physical voltage in units of 1 / C (H = 1 + value, zero on outside).
    volt = x_vec * inv * conductance
    volt += 1.0 - _dot(boundary, volt)
    w_in = w[own][:, own].tocoo()
    il_in = inv_lam[own][:, own].tocsr()
    e_in = energy[own][:, own].tocoo()
    p_hy = float(np.sum(w_in.data * np.asarray(il_in[w_in.row, w_in.col]).ravel())) if w_in.nnz else 0.0
    j_in = 0.0
    if e_in.nnz:
        u_m = e_in.row < e_in.col
        if np.any(u_m):
            ri, ci, ei = e_in.row[u_m], e_in.col[u_m], e_in.data[u_m]
            ili = np.asarray(il_in[ri, ci]).ravel()
            j_in = float(np.sum(ei * ili * (volt[ri] - volt[ci]) ** 2))
    e_out = energy[own][:, others].tocoo()
    j_out_base = 0.0
    j_out_fb = 0.0
    f_out = None
    flux_pairs = []
    if e_out.nnz:
        il_out = inv_lam[own][:, others].tocsr()
        ilo = np.asarray(il_out[e_out.row, e_out.col]).ravel()
        f_out = e_out.data * (volt[e_out.row] ** 2)
        j_out_base = float(np.sum(f_out))
        j_out_fb = float(np.sum(f_out * ilo))
        if prop_of_site is not None and j_out_base > 0.0:
            dest_props = prop_of_site[others[e_out.col]]
            uniq_p, inv_p = np.unique(dest_props, return_inverse=True)
            sums_p = np.bincount(inv_p, weights=f_out)
            inv_base = 1.0 / j_out_base
            flux_pairs = [(int(h), float(v * inv_base)) for h, v in zip(uniq_p.tolist(), sums_p.tolist()) if v > 0.0]

    var_pi = 0.0
    j_out = j_out_fb
    if xc is not None and sigma_x > 0.0 and math.isfinite(sigma_x) and deg is not None and tot_d > 0.0 and xc.shape[1] > 0:
        d_own = deg[own]
        m_own = float(d_own.sum())
        if m_own > 0.0:
            x_own = xc[own]
            if len(own) == 1:
                mu_a = x_own[0]
                var_scaled = 0.0
            else:
                mu_a = (d_own @ x_own) / m_own
                diff_a = x_own - mu_a
                var_scaled = float(np.einsum("i,ij,ij->", d_own, diff_a, diff_a)) / m_own
            sig2 = sigma_x * sigma_x
            if var_scaled > 0.0:
                if math.isfinite(sig2):
                    var_pi = sig2 * var_scaled
                else:
                    std_pi = sigma_x * math.sqrt(var_scaled)
                    var_pi = std_pi * std_pi
            else:
                var_pi = 0.0
            mu_norm2 = float(mu_a @ mu_a)
            rms2 = var_scaled + mu_norm2
            if mu_norm2 > 1e-18 * rms2 and j_out_base > 0.0 and e_out.nnz and w_edges is not None:
                mu_norm = math.sqrt(mu_norm2)
                u_a = mu_a / mu_norm
                s_proj = xc @ u_a
                den_s = float(np.sum((deg / tot_d) * (s_proj * s_proj)))
                w_r, w_c, w_d = w_edges
                two_num_b = float(np.sum(w_d * (s_proj[w_r] - s_proj[w_c]) ** 2)) / tot_d
                if den_s > 0.0 and two_num_b > 1e-18 * den_s:
                    ds_out = s_proj[own[e_out.row]] - s_proj[others[e_out.col]]
                    e_step2 = float(np.sum(f_out * (ds_out * ds_out))) / j_out_base
                    if e_step2 > 1e-18 * den_s:
                        il_tau = min(2.0 * den_s, e_step2) / two_num_b
                        s_own = s_proj[own]
                        s_in_a = 0.0 if len(own) == 1 else float(np.sum(d_own * (s_own - mu_norm) ** 2)) / m_own
                        b_in_a = 0.0
                        if w_in.nnz:
                            uw = w_in.row < w_in.col
                            if np.any(uw):
                                b_in_a = float(np.sum(w_in.data[uw] * (s_own[w_in.row[uw]] - s_own[w_in.col[uw]]) ** 2)) / m_own
                        w_out = w[own][:, others].tocoo()
                        b_cross_a = (
                            float(np.sum(w_out.data * (s_own[w_out.row] - s_proj[others[w_out.col]]) ** 2)) / m_own
                            if w_out.nnz else 0.0
                        )
                        b_tot_a = b_in_a + b_cross_a
                        il_exit = min(il_tau, (s_in_a + b_cross_a * il_tau) / b_tot_a) if b_tot_a > 1e-18 * den_s else il_tau
                        if il_exit > 0.0 and math.isfinite(il_exit):
                            j_out = il_exit * j_out_base

    j_hy = j_in + j_out
    h_val = 1.0 + value
    walked_unit = (h_val * h_val) * (p_hy / j_hy) if j_hy > 0.0 else (math.inf if p_hy > 0.0 else 0.0)
    if prop_of_site is not None:
        return walked_unit, mass, var_pi, flux_pairs
    return walked_unit, mass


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


class _SeenPy:
    """What the blocks look like where their contacts were found: their variance there."""

    def __init__(self, rows, label):
        k = int(label.max()) + 1
        self.n = np.bincount(label, minlength=k).astype(float)
        self.sum, self.square = np.zeros((k, rows.shape[1])), np.zeros(k)
        for first in range(0, len(rows), 1 << 16):
            part, at = np.asarray(rows[first:first + (1 << 16)], dtype=float), label[first:first + (1 << 16)]
            np.add.at(self.sum, at, part)
            self.square += np.bincount(at, weights=np.einsum("ij,ij->i", part, part), minlength=k)

    def within(self, members):
        n, total = self.n[members].sum(), self.sum[members].sum(axis=0)
        return max(0.0, self.square[members].sum() - float(total @ total) / n) / n


def coarsen(x, dimension, owner, coarse, z, w, energy, variation, clock, spread=None, passage=None, seen_=None, sites=None):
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
    if sites is not None:
        site_x = np.asarray(sites, dtype=np.float64)
    else:
        site_x = np.zeros((len(z), x.shape[1]), dtype=np.float64)
        for chunk in tiles(len(owner), x.raw.shape[1]):
            blk = x._normalized(chunk)
            if x.axes is not None:
                blk = blk @ x.axes
            np.add.at(site_x, owner[chunk], blk)
        site_x /= np.where(count > 0.0, count, 1.0)[:, None]
    inv_lam, xc, sigma_x, deg_s, tot_d = _hy_exit_context(site_x, w)
    w_coo = w.tocoo()
    w_edges = (w_coo.row, w_coo.col, w_coo.data)
    prop_of_site = np.asarray(z, dtype=np.int32)
    members = [[i] for i in range(k)]
    generation, node, merges = list(range(k)), list(range(k)), []
    live_of = list(range(k))
    tested, exits, pairs = {}, {}, 0

    def contact(i, j):
        key = generation[i], generation[j]
        if key not in tested:
            geometry = _pair(w, energy, variation, group[i], group[j], count)
            tested[key] = frame.contact(parts[i], parts[j], _stretch(log_clock, *geometry), geometry[0])
        return tested[key]

    def exit_info(i):
        """How open one block is to all others together, stationary variance, and outgoing proposal flux."""
        if generation[i] not in exits:
            others = np.setdiff1d(np.arange(len(z)), group[i])
            walked_unit, mass, var_pi, flux_b = _mouth(
                w, energy, group[i], others, inv_lam=inv_lam,
                xc=xc, sigma_x=sigma_x, deg=deg_s, tot_d=tot_d,
                w_edges=w_edges, prop_of_site=prop_of_site,
            )
            if not (var_pi > 0.0 and math.isfinite(var_pi) and math.isfinite(walked_unit)):
                away_i = -math.inf
            else:
                walked = (1.0 - mass / everything) * walked_unit
                away_i = math.log(2.0) + math.log(var_pi) - math.log(walked) if walked > 0.0 else math.inf
            exits[generation[i]] = (away_i, var_pi, flux_b)
        return exits[generation[i]]

    def leaking(forest):
        """The first contact in forest order whose exits open under the velocity clock."""
        # Pass 1: mutual exit in strict forest order (one_best).
        for i, j in forest:
            margin = min(exit_info(i)[0], exit_info(j)[0])
            if margin > -math.inf:
                margin += _crowd(min(parts[i].count, parts[j].count), len(x))
            if margin >= 0.0:
                return [(i, j, margin)]

        # Pass 2: one-sided multi-contact exit into dominant partner (ambient first-look only).
        if passage is None:
            live_flux = {}
            open_cache = {}

            def is_open(b):
                val = open_cache.get(b)
                if val is None:
                    a_b = exit_info(b)[0]
                    val = (a_b > -math.inf) and (a_b + _crowd(parts[b].count, len(x)) >= 0.0)
                    open_cache[b] = val
                return val

            def partner_flux(b):
                res = live_flux.get(b)
                if res is None:
                    by_live = {}
                    for prop, val in exit_info(b)[2]:
                        h = live_of[prop]
                        by_live[h] = by_live.get(h, 0.0) + val
                    f_max = max(by_live.values(), default=0.0)
                    res = (by_live, f_max)
                    live_flux[b] = res
                return res

            for i, j in forest:
                best_m = -math.inf
                for s, p in ((i, j), (j, i)):
                    if not is_open(s):
                        continue
                    a_s, v_s, _ = exit_info(s)
                    _, v_p, _ = exit_info(p)
                    by_live, f_max = partner_flux(s)
                    if len(by_live) < 2:
                        continue
                    f_sp = by_live.get(p, 0.0)
                    if not (f_max > 0.0 and f_sp > 0.0 and f_sp >= f_max * (1.0 - 1e-12)):
                        continue
                    m_s = a_s + _crowd(parts[s].count, len(x))
                    if v_p > 0.0 and v_s > v_p:
                        m_s -= math.log(v_s / v_p)
                    if not is_open(p):
                        closed_sum = sum(val for h, val in sorted(by_live.items()) if not is_open(h))
                        f_eff = min(1.0, f_sp / closed_sum) if closed_sum > 0.0 else f_sp
                    else:
                        f_eff = f_sp
                    m_s += math.log(f_eff)
                    if m_s >= 0.0 and m_s > best_m:
                        best_m = m_s
                if best_m >= 0.0:
                    return [(i, j, best_m)]
        return []

    def join(i, j, margin):
        if passage is not None:
            passage.join(i, j)
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
        for prop in parts[j].members:
            live_of[prop] = i
        group[i] = np.concatenate((group[i], group[j]))
        group[j] = None
        members[i] = members[i] + members[j]
        members[j] = None
        parts[i] = parts[i].join(parts[j])
        parts[j] = None
        volume[i] += volume[j]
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
            forest = list(_frontier(links, volume, home if within else np.zeros(k)))
            if not forest:
                break
            if passage is not None:
                hy_sweep = []
                for i, j in forest:
                    m_ex = min(exit_info(i)[0], exit_info(j)[0])
                    if m_ex > -math.inf:
                        m_ex += _crowd(min(parts[i].count, parts[j].count), len(x))
                    if m_ex >= 0.0:
                        hy_sweep.append((i, j, m_ex))
                if hy_sweep:
                    into = list(range(k))
                    for i, j, margin in hy_sweep:
                        while into[i] != i:
                            i = into[i]
                        while into[j] != j:
                            j = into[j]
                        if i == j:
                            continue
                        join(i, j, margin)
                        into[j] = i
                    continue
            found = next(((i, j, m) for i, j in forest if (m := (contact(i, j).margin if passage is None else contact(i, j).margin + passage.between(i, j))) >= 0.0), None)
            if found is not None:
                join(*found)
                continue
            # Every single contact shows one. Close the strongest open exit contact.
            sweep = leaking(forest) if forest else []
            if not sweep:
                sweep = _unimodal_sweep_py(x, owner, z, group, forest)
            if not sweep:
                break
            into = list(range(k))
            for i, j, margin in sweep:
                while into[i] != i:
                    i = into[i]
                while into[j] != j:
                    j = into[j]
                if i == j:
                    continue
                join(i, j, margin)
                into[j] = i
        pairs += len(tested)

    final = groups()
    return final[z].astype(z.dtype), pairs, merges, blocks.level(final)




def _grenander_lcm_bump_1d(t_vals, mark=None):
    """Exact knot-free O(M) Grenander (1956) Least Concave Majorant chord binomial LLR on t >= median(t)."""
    n = len(t_vals)
    if n < 4:
        return -math.inf
    ta = np.asarray(t_vals, dtype=np.float64)
    order = np.argsort(ta, kind="mergesort")
    ts = ta[order]
    ms = None if mark is None else np.asarray(mark, dtype=np.int64)[order]
    t0 = float(ts[n // 2] if (n & 1) else 0.5 * (ts[n // 2 - 1] + ts[n // 2]))
    i0 = int(np.searchsorted(ts, t0, side="left"))
    tail = ts[i0:]
    m_cnt = len(tail)
    if m_cnt < 4:
        return -math.inf
    keep = np.empty(m_cnt, dtype=bool)
    keep[:-1] = tail[:-1] < tail[1:]
    keep[-1] = True
    ux_t = tail[keep]
    uk_t = (np.nonzero(keep)[0] + 1).astype(np.float64)
    ub_t = None if ms is None else np.cumsum(ms[i0:])[keep]
    if t0 < float(tail[0]):
        ux = np.concatenate(([t0], ux_t))
        uk = np.concatenate(([0.0], uk_t))
        ub = None if ub_t is None else np.concatenate(([0], ub_t))
    else:
        ux, uk, ub = ux_t, uk_t, ub_t
    if len(ux) < 3:
        return -math.inf
    hull = []
    ux_l, uk_l = ux.tolist(), uk.tolist()
    for i, (xk, yk) in enumerate(zip(ux_l, uk_l)):
        while len(hull) >= 2:
            h1, h2 = hull[-2], hull[-1]
            if (uk_l[h2] - uk_l[h1]) * (xk - ux_l[h2]) <= (yk - uk_l[h2]) * (ux_l[h2] - ux_l[h1]):
                hull.pop()
            else:
                break
        hull.append(i)
    e_m = math.e * m_cnt
    best = -math.inf
    for ci in range(len(hull) - 1):
        ia, ic = hull[ci], hull[ci + 1]
        if ic - ia < 2:
            continue
        xa, ka, xc, kc = ux[ia], uk[ia], ux[ic], uk[ic]
        l_tot = xc - xa
        if not (l_tot > 0.0):
            continue
        xm = ux[ia + 1 : ic]
        km = uk[ia + 1 : ic]
        l1 = xm - xa
        l2 = xc - xm
        n1 = np.maximum(km - ka - 1.0, 0.0)
        n2 = np.maximum(kc - km - 1.0, 0.0)
        nt = n1 + n2
        p0 = l2 / l_tot
        valid = (l1 > 0.0) & (l2 > 0.0) & (nt >= 1.0) & (n2 > nt * p0)
        if ub is not None:
            valid &= (ub[ic] - ub[ia + 1 : ic]) > 0
        if not np.any(valid):
            continue
        n1v, n2v, ntv, p0v = n1[valid], n2[valid], nt[valid], p0[valid]
        phv = n2v / ntv
        t_val = n2v * np.log(phv / p0v) + np.where(n1v > 0.0, n1v * np.log(np.maximum(1.0 - phv, 1e-300) / (1.0 - p0v)), 0.0)
        pen = t_val - 2.0 * np.log(e_m / ntv)
        mx = float(pen.max())
        if mx > best:
            best = mx
    return best


def _unimodal_sweep_py(x, owner, z, group, forest):
    """Exact pure-Python mirror of C++20 fissure_unimodal_pairs in normalized coordinates."""
    n = len(owner)
    if not forest or n < 4:
        return []
    k_blk = len(group)
    active = [b for b in range(k_blk) if group[b] is not None]
    if len(active) < 2:
        return []
    blk_of_site = np.full(len(z), -1, dtype=np.int32)
    for idx_b, b in enumerate(active):
        blk_of_site[group[b]] = idx_b
    row_blk = blk_of_site[owner]
    b_to_idx = {b: idx_b for idx_b, b in enumerate(active)}
    x_norm = np.vstack([x._normalized(sl) for sl in tiles(len(x), x.shape[1])]).astype(np.float64, copy=False)
    x_sq = np.einsum("ij,ij->i", x_norm, x_norm)
    nb = len(active)
    mu = np.zeros((nb, x_norm.shape[1]), dtype=np.float64)
    cnt = np.zeros(nb, dtype=np.int64)
    for idx_b in range(nb):
        mb = (row_blk == idx_b)
        c_b = int(mb.sum())
        cnt[idx_b] = c_b
        if c_b > 0:
            mu[idx_b] = x_norm[mb].mean(axis=0)
    mu_all = x_norm.mean(axis=0)
    needed = set()
    for i, j in forest:
        needed.add(b_to_idx[i])
        needed.add(b_to_idx[j])
    ray_bump = {}
    ray_d2 = {}
    rms2 = {}
    for idx_b in needed:
        if cnt[idx_b] <= 0:
            ray_bump[idx_b] = 1.0
            ray_d2[idx_b] = 0.0
            rms2[idx_b] = 0.0
            continue
        ub = mu[idx_b] - mu_all
        n2 = float(np.dot(ub, ub))
        nrm = math.sqrt(n2)
        if not (nrm > 1e-12):
            ray_d2[idx_b] = 0.0
            ray_bump[idx_b] = -1.0
            rms2[idx_b] = 0.0
            continue
        ray_d2[idx_b] = n2
        mb = (row_blk == idx_b)
        diff = x_norm[mb] - mu[idx_b]
        rms2[idx_b] = float(np.einsum("ij,ij->", diff, diff)) / float(cnt[idx_b])
        ray_bump[idx_b] = _grenander_lcm_bump_1d(x_norm @ (ub / nrm), mark=mb)
    deg_uni = np.zeros(nb, dtype=np.int64)
    for i, j in forest:
        bi, bj = b_to_idx[i], b_to_idx[j]
        if cnt[bi] <= 0 or cnt[bj] <= 0:
            continue
        if ray_bump.get(bj, 1.0) <= 0.0:
            deg_uni[bi] += 1
        if ray_bump.get(bi, 1.0) <= 0.0:
            deg_uni[bj] += 1
    found = []
    for i, j in forest:
        bi, bj = b_to_idx[i], b_to_idx[j]
        if cnt[bi] <= 0 or cnt[bj] <= 0:
            continue
        i_core = (cnt[bi] > cnt[bj]) and (ray_d2.get(bi, 0.0) <= rms2.get(bi, 0.0))
        j_core = (cnt[bj] > cnt[bi]) and (ray_d2.get(bj, 0.0) <= rms2.get(bj, 0.0))
        if (not i_core) and ray_bump.get(bi, 1.0) > 0.0:
            continue
        if (not j_core) and ray_bump.get(bj, 1.0) > 0.0:
            continue
        delta = mu[bi] - mu[bj]
        nrm = float(np.linalg.norm(delta))
        if not (nrm > 1e-12):
            continue
        u = delta / nrm
        mid = 0.5 * (mu[bi] + mu[bj])
        d2 = x_sq - 2.0 * (x_norm @ mid) + float(np.dot(mid, mid))
        m_ij = (row_blk == bi) | (row_blk == bj)
        r2_ij = float(np.mean(d2[m_ij]))
        leptokurtic_majority_hub = False
        if i_core or j_core:
            b_hub, b_spk = (bi, bj) if i_core else (bj, bi)
            u_out = -u if i_core else u
            m_h = row_blk == b_hub
            m_s = row_blk == b_spk
            nh, ns = int(np.sum(m_h)), int(np.sum(m_s))
            is_tail = False
            if nh >= 2 and ns >= 1:
                dt_h = (x_norm[m_h] - mu[b_hub]) @ u_out
                dt_s = (x_norm[m_s] - mu[b_spk]) @ u_out
                sh2 = float(np.dot(dt_h, dt_h))
                ss2 = float(np.dot(dt_s, dt_s))
                if sh2 > 0.0 and (ns < 3 or ss2 > 0.0):
                    va = sh2 / nh
                    vb = ss2 / ns
                    sh3 = float(np.sum(dt_h ** 3))
                    sh4 = float(np.sum(dt_h ** 4))
                    ss3 = float(np.sum(dt_s ** 3))
                    ss4 = float(np.sum(dt_s ** 4))
                    kh4 = sh4 / nh
                    n_out_hub = max(0, int(n - cnt[bi] - cnt[bj]))
                    multi_spoke = deg_uni[b_hub] >= 2
                    # The shape of one or two rows says nothing: they have no skewness, and their spread is one number.
                    outward = ns < 3 or (ss3 > 0.0 and vb > va)
                    subexp_tail = False
                    if (nh > n_out_hub) and outward and (sh3 > 0.0):
                        sh3_r = (sh3 / nh) / (va ** 1.5)
                        kh4_r = kh4 / (va * va)
                        if sh3_r > 2.0 and kh4_r > 9.0:
                            ntot = float(nh + ns)
                            j_off = (ns / ntot) * nrm
                            dh, ds = -j_off, nrm - j_off
                            j2 = (sh2 + nh * dh * dh) + (ss2 + ns * ds * ds)
                            j3 = (sh3 + 3.0 * dh * sh2 + nh * dh ** 3) + (ss3 + 3.0 * ds * ss2 + ns * ds ** 3)
                            j4 = (sh4 + 4.0 * dh * sh3 + 6.0 * dh * dh * sh2 + nh * dh ** 4) + (ss4 + 4.0 * ds * ss3 + 6.0 * ds * ds * ss2 + ns * ds ** 4)
                            jv = j2 / ntot
                            if jv > 0.0:
                                js3_r = (j3 / ntot) / (jv ** 1.5)
                                jk4_r = (j4 / ntot) / (jv * jv)
                                subexp_tail = (jk4_r - js3_r * js3_r) > (kh4_r - sh3_r * sh3_r)
                    is_tail = (ns >= 3 and outward and multi_spoke) or subexp_tail
                    leptokurtic_majority_hub = subexp_tail
            if not is_tail:
                i_core = False
                j_core = False
                if ray_bump.get(bi, 1.0) > 0.0 or ray_bump.get(bj, 1.0) > 0.0:
                    continue
        m_other = int(np.sum((~m_ij) & (d2 <= r2_ij)))
        if m_other < (0 if leptokurtic_majority_hub else min(int(cnt[bi]), int(cnt[bj]))):
            continue
        in_ball = m_ij | (d2 <= r2_ij)
        t_ball = x_norm[in_ball] @ u
        rb_ball = row_blk[in_ball]
        mx = -math.inf
        if not i_core:
            pen_pos = _grenander_lcm_bump_1d(t_ball, mark=(rb_ball == bi))
            if pen_pos > 0.0:
                continue
            mx = max(mx, pen_pos)
        if not j_core:
            pen_neg = _grenander_lcm_bump_1d(-t_ball, mark=(rb_ball == bj))
            if pen_neg > 0.0:
                continue
            mx = max(mx, pen_neg)
        if mx <= 0.0:
            found.append((i, j, -mx if math.isfinite(mx) else 0.0))
    return found


def _edges(quotient):
    terms = quotient.tocoo()
    return terms.row, terms.col, terms.data
