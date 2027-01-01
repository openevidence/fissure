"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from ctypes import byref
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import _native
from ._native import matmul
from ._support import Block

_SETTLED = math.sqrt(np.finfo(float).eps)  # a relative change that ends an iteration


def _direction(vector):
    """Length and unit direction of a vector; a zero or unrepresentable one has none."""
    step = float(np.max(np.abs(vector), initial=0.0))
    if not 0.0 < step < math.inf:
        return 0.0, np.zeros_like(vector)
    scaled = vector / step
    norm = float(np.linalg.norm(scaled))
    return step * norm, scaled / norm


def _square(block):
    """Squared norm of the scatter matrix of a block, measured when first needed."""
    if block.square is None:
        square = np.empty(1)
        block.source._call("fissure_square", block.source.ready(block), square)
        block.square = float(square[0])
    return block.square


class _Meeting:
    """Two blocks with scatter matrices A and B whose means are ``length * axis`` apart."""

    def __init__(self, left, right):
        source = left.source
        self.length, self.axis = _direction(left.mean - right.mean)
        self.toward = np.empty((2, left.mean.size))  # A and B times the axis
        shared, deviation = np.empty(1), np.empty(1)
        pair = source.ready(left, right)
        source._call("fissure_meet", byref(pair[0]), byref(pair[1]), self.axis, left.trace + right.trace, self.toward, shared, deviation)
        self.along = (self.toward @ self.axis).tolist()
        # |A + B|^2, and the same less the mean diagonal of A + B. Measured
        # entry by entry when both matrices are at hand.
        self.square = _square(left) + _square(right) + 2.0 * float(shared[0])
        self.deviation = float(deviation[0])
        if self.deviation < 0.0:
            self.deviation = max(0.0, self.square - (left.trace + right.trace) ** 2 / left.mean.size)

    def join(self, left, right):
        """The union of the two blocks. Its moments follow from those of the pair."""
        n = left.count + right.count
        share = right.count / n
        mean = left.mean + share * (right.mean - left.mean)
        weight = left.count * share
        between = weight * self.length**2
        trace = left.trace + right.trace + between
        radial = np.zeros_like(mean)
        for block, step, toward in ((left, share, self.toward[0]), (right, share - 1.0, self.toward[1])):
            # About the new mean, a distance step * length along the axis away.
            step *= self.length
            radial += block.radial + 2.0 * step * toward + (block.trace + block.count * step**2) * step * self.axis
        out = Block(left.source, np.concatenate((left.rows, right.rows)), mean, trace, radial, left.members + right.members)
        out.square = self.square + 2.0 * between * sum(self.along) + between**2
        left.source.unite(left, right, out, weight, self.length * self.axis)
        return out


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


def _spread_distance(left, right, av, bv, meeting, rank):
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
    if not apart > 0.0 or meeting.length <= 0.0:
        return max(0.0, apart)
    halves, cubes = left.source.line(left, right, meeting.axis, meeting.along)
    across, slopes = [], []
    for block, variance, form, cube in zip((left, right), (av, bv), meeting.along, cubes):
        rest = variance - form / block.count
        moment = float(block.radial @ meeting.axis) - cube
        across.append(rest)
        slopes.append(meeting.length * moment / (form * rest) if form * rest > 0.0 else 0.0)
    ratio = math.log(across[0]) - math.log(across[1]) if min(across) > 0.0 else 0.0
    half = 0.5 * (ratio - min(max(ratio, min(slopes)), max(slopes)))
    if abs(2.0 * half) >= abs(math.log(av) - math.log(bv)):
        return apart  # the trend explains nothing
    joint = min(apart, _scale_distance(math.exp(half), math.exp(-half), left.count, right.count, rank))
    share = float(_direction(left.radial / av + right.radial / bv)[1] @ meeting.axis) ** 2
    share *= _one_mode(left.count + right.count, *halves)
    if share <= 0.0:
        return apart
    rest = math.log1p(-share) if share < 1.0 else -math.inf
    return float(-np.logaddexp(math.log(share) - joint, rest - apart))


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
    table -= np.outer(normal, 2.0 * matmul(normal, table))
    u, singular, axes = _native.svd(table[1:])
    directions = np.vstack((np.zeros(len(singular)), u))
    directions -= np.outer(normal, 2.0 * matmul(normal, directions))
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



def _stretched(block, along):
    """Probability that a direction is the longest axis of a block, given the scatter along it."""
    trace = block.trace
    if not trace > 0.0:
        return 0.0
    free, square = block.count - 1.0, _square(block)
    if not free > 0.0:
        return 0.0
    share = square / trace**2
    typical = trace * max(0.0, share - (1.0 - share) * (1.0 + 2.0 * share) / free)
    if along <= typical * (1.0 + 2.0**-33):
        return 0.0
    if block.longest is None:
        found = np.empty(1)
        block.source._call("fissure_longest", block.source.ready(block), found)
        block.longest = float(found[0])
    longest, rest = block.longest, trace - block.longest
    other = max(0.0, square - longest**2) / rest if rest > 2.0**-33 * longest else 0.0
    if longest <= other * (1.0 + 2.0**-33):
        return 0.0
    longest *= 1.0 - rest / (free * (longest - other))
    span = longest - typical
    return min(1.0, (along - typical) * span / (span**2 + 2.0 * longest**2 / free)) if span > 0.0 else 0.0


def _compute_stretched_reach(left, right, meeting):
    """Unimodal longest-axis reach log-odds, evaluated lazily when diffusion and overlap do not merge."""
    longest = sum(block.count * _stretched(block, along) for block, along in zip((left, right), meeting.along))
    if longest > 0.0:
        halves, _ = left.source.line(left, right, meeting.axis, meeting.along)
        longest *= _one_mode(left.count + right.count, *halves) / (left.count + right.count)
    return _log_odds(longest)


@dataclass
class _Contact:
    """The terms of a merge test that depend on the two blocks alone."""

    meeting: _Meeting
    base: float  # how much longer the walk between them takes than in one uniform strip
    residual: float
    spread: float
    innovation: float
    resolved: float
    reach: object  # evaluated only when nothing else joins the two

    def overlap(self):
        """Log odds that both are one population, from their positions and spreads.

        On a chart the odds of an unresolved scale are the energy orthogonal to
        the observed step relative to that along it. An observed jump pays the
        full unexplained displacement; along a chart only the aligned rate is
        seen, and its survival over a unit exponential time is 1 / (1 + rate).
        """
        chart = 0.0
        if math.isfinite(self.residual):
            unseen = math.log(self.residual) if self.residual > 0.0 else -math.inf
            chart = np.logaddexp(unseen, -self.spread) - math.log1p(self.residual)
        chart -= math.log1p(self.innovation / (1.0 + self.residual))
        return float(max(self.resolved, chart))

    @cached_property
    def margin(self):
        """Log odds of one population against two; the two join from zero on."""
        margin = self.base + self.overlap()
        return margin if margin >= 0.0 else max(margin, min(self.base, 0.0) + self.reach())


def _stretch(clock, residual, conductance, perimeter, mass):
    """Log time of the walk between two sides, relative to the same mass in one uniform strip.

    ``mass`` is the harmonic volume of the sides. Below zero the walk is held
    up between them: there is an interface.
    """
    return math.log1p(residual) - math.log(conductance) + clock - math.log(mass / 3.0) + 2.0 * math.log(perimeter)


def _crowd(m, n):
    """Log of the largest factor t by which chance crowds m of n rows.

    A region where m / t rows are expected holds m of them at a price of
    m (log t - 1 + 1 / t) nats, and the table has n t / m such regions. One
    row is a crowd of any size. Large crowds are thin: for them t is close
    to 1 + sqrt(2 log(n / m) / m).
    """
    if m <= 1:
        return math.inf
    nats = math.log(n / m)
    s = (m + nats) / (m - 1.0)
    while True:  # Newton steps from above, until rounding stops them
        t = s - (m * (s + math.expm1(-s)) - s - nats) / (-m * math.expm1(-s) - 1.0)
        if not t < s:
            return s
        s = t


def _beyond(kept, added):
    """``A`` when only what the motions have beyond their least direction explains anything.

    ``A = diag(kept) + added added^T`` with a greatest eigenvalue t below one.
    Returns the same two for ``(A^{-1} - (1 / t - 1) I)^{-1}``, whose greatest is one.
    The distance of t to the entries, not t, is solved for: every difference
    below is exact, however small the entries are.
    """
    most, squares = float(kept.max()), added * added
    behind, seen = most - kept, squares > 0.0
    g, b = squares[seen], behind[seen]
    past = max(0.0, float((g - b).max(initial=0.0)))
    while len(g) and (past > 0.0 or b.all()):  # Newton steps from below, until rounding stops them
        share = g / (b + past)
        t = past + float((share.sum() - 1.0) / (share @ (1.0 / (b + past))))
        if not t > past:
            break
        past = t
    top, gap = most + past, behind + past
    left_over = gap / top + kept
    share = np.divide(squares, gap, out=np.zeros(len(kept)), where=seen)
    rest = (0.0 if past > 0.0 else max(0.0, 1.0 - share.sum())) + top * float(np.sum(share / left_over))
    return kept / left_over, added / (left_over * math.sqrt(rest))


@dataclass
class _Frame:
    """The frame of all merge tests between groups of blocks: its scale, its axes and what they leave to chance."""

    variance: float
    rank: float
    home: np.ndarray  # the group of every block
    volume: np.ndarray  # of every block
    origin: np.ndarray  # of every block: the mean place of the rows that its group reaches
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray

    def contact(self, left, right, clock, residual, conductance, perimeter, mass):
        """What two blocks reveal of an interface or of separate origins."""
        meeting = _Meeting(left, right)
        av = (left.trace + self.variance) / left.count
        bv = (right.trace + self.variance) / right.count
        delta = left.mean - right.mean
        spread = _spread_distance(left, right, av, bv, meeting, self.rank)
        innovation = self._innovation(left, right, meeting)

        # Two centres drawn around that of the rows in reach, in as many
        # directions as the rows of a block take, against one.
        both = list(left.members + right.members)
        origin = matmul(self.volume[both], self.origin[both]) / self.volume[both].sum()
        out, off = left.mean - origin, right.mean - origin
        scale = float(out @ out + off @ off) / (av + bv)
        prior = 0.25 * self.rank * math.log1p(scale)
        information = 0.5 * self.rank * (scale / (1.0 + scale)) ** 2
        precision = math.log(information) - math.log1p(information) if information else -math.inf
        distance = 0.25 * self.rank * float(delta @ delta) / (av + bv)
        resolved = precision + prior - distance - spread - innovation
        base = _stretch(clock, residual, conductance, perimeter, mass)
        return _Contact(meeting, base, residual, spread, innovation, resolved,
                        lambda: _compute_stretched_reach(left, right, meeting))

    def _innovation(self, left, right, meeting):
        """What the displacement of two blocks adds to the motions of all others.

        Returns the evidence for it per unit of mass.

        If M contains sqrt(count) times each centre of a group and b is a unit
        contrast, M.T b is the displacement times sqrt(mass). Project b out
        of M *before* using the other displacements to estimate covariance.
        A one-rank inverse update evaluates this in the fixed basis of M.
        The displacement of two pieces of one group is orthogonal to all
        motions between groups. Nothing has to be projected out of M.
        """
        a, b = left.count, right.count
        mass = a * b / (a + b)
        d = left.mean.size
        iso = 2.0 * self.variance / d
        # W = A + B + iso I, for the scatter matrices A and B of the blocks.
        inner = left.trace + right.trace
        trace = inner + 2.0 * self.variance
        square = meeting.square + 2.0 * iso * inner + (iso * iso) * d
        # The orthogonal decomposition W = tr(W) I/d + W° gives the
        # fractions of squared scatter explained by radial and directional
        # variation. Charge only the latter to the other chart directions.
        directional = meeting.deviation / square
        variance = trace / ((a + b) * self.rank)
        spherical = trace**2 / (d * square)
        ratio = self.power / (variance + directional * self.power)
        kept = variance / (variance + directional * self.power)
        own, other = self.home[list(left.members)], self.home[list(right.members)]
        increment = second = 0.0
        added = np.zeros(len(kept))
        if own[0] == other[0]:
            step = (math.sqrt(mass) * meeting.length) * meeting.axis
            along = matmul(self.axes, step)
            energy = (kept @ along**2 + max(0.0, step @ step - along @ along)) / variance
        else:
            contrast = np.zeros_like(self.root_counts)
            contrast[own] = math.sqrt(mass) / a
            contrast[other] = -math.sqrt(mass) / b
            contrast *= self.root_counts
            projection = matmul(contrast, self.directions)
            # A complete contrast basis has no orthogonal complement. Do not
            # contaminate a vanishing denominator with a squared rounding error.
            unexplained = 0.0
            if len(projection) < len(contrast) - 1:
                remainder = contrast - matmul(self.directions, projection)
                unexplained = remainder @ remainder
            loss, weights = directional * ratio, projection**2
            # The denominator is 1 - weights @ loss. Its positive expansion
            # remains accurate when a contrast almost spans its own direction.
            denominator = unexplained + weights @ kept
            energy = (len(contrast) - 1) * (weights @ ratio) / denominator
            increment = (weights @ (kept * loss)) / denominator
            second = (weights @ (kept**2 * loss)) / denominator
            added = projection * np.sqrt(kept * loss / denominator)
        # A = v (v I + residual scatter)^{-1}. Under the reference,
        # expected quadratic energy is tr(A). A fractional increase in
        # variance has Fisher information tr(A^2) / 2. Compute both after
        # the same rank-one downdate, including the unobserved directions.
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        information = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)
        if not untouched:
            # Groups that lie on a surface move along it. What they move in
            # every direction alike is no surface: only what C has beyond its
            # least eigenvalue explains a displacement.
            kept, step = _beyond(kept, added)
            along = (math.sqrt(mass) * meeting.length) * matmul(self.axes, meeting.axis)
            energy = (kept @ along**2 + (step @ along) ** 2) / variance
            dimension = kept.sum() + step @ step
            information = 0.5 * (kept @ kept + 2.0 * (kept @ step**2) + (step @ step) ** 2)

        # Information in the common scale, relative to a spherical cloud
        # of the same dimension, is proportional to participation rank.
        # Profile that scale over n residual units and one new contrast.
        # Variance can only increase under the alternative.
        # Along the line of the centres the displacement first makes up for the
        # variance that the blocks lack there.
        lack = max(0.0, 1.0 - (sum(meeting.along) + iso) / ((a + b) * variance))
        excess = max(0.0, (energy - (a + b) * lack) / dimension - 1.0)
        units = a + b + 1
        gain = units * math.log1p(excess / units) - math.log1p(excess)
        entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
        return float(np.logaddexp(0.0, information * spherical * gain - entropy)) / mass


class _Blocks:
    """The proposed blocks of a table, and what any grouping of them says about all others."""

    def __init__(self, x, parts, links, volume):
        self.links, self.volume = links.copy(), volume.copy()
        self.counts = np.array([part.count for part in parts], dtype=np.float64)
        self.means = np.stack([part.mean for part in parts])
        self.traces = np.array([part.trace for part in parts])
        self.scatter = x.pooled(parts)

    @classmethod
    def told(cls, told, links, volume):
        """The same for groups known by what ``tell`` gives; enough for their level."""
        blocks = object.__new__(cls)
        blocks.links, blocks.volume = links, volume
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
        k = int(home.max()) + 1

        def total(values, room=k, at=home):
            return np.bincount(at, weights=values, minlength=room)

        count, volume = total(self.counts), total(self.volume)
        mean = np.zeros((k, self.means.shape[1]), dtype=np.float64)
        np.add.at(mean, home, self.counts[:, None] * self.means)
        mean /= count[:, None]
        gap = self.means - mean[home]
        variance = total(self.traces + self.counts * np.einsum("ij,ij->i", gap, gap)) / count
        links = total(self.links.ravel(), k * k, (home[:, None] * k + home).ravel()).reshape(k, k)
        np.fill_diagonal(links, 0.0)
        root = np.sqrt(volume)
        rate, mode = _native.eigh((np.diag(links.sum(axis=1)) - links) / np.outer(root, root))
        steps, seen = np.zeros(k), count
        while np.any(seen > steps * (1.0 + _SETTLED)):
            steps = np.maximum(steps, seen)
            share = matmul(mode / (1.0 + steps[:, None] * np.maximum(rate, 0.0)), mode.T) * np.outer(1.0 / root, root)
            seen = share.sum(axis=1) ** 2 / (share**2 / count).sum(axis=1)
        return count, mean, variance, volume, links, share

    def frame(self, home):
        """The frame of all merge tests between groups, or inside of them."""
        count, mean, variance, volume, links, share = self._groups(home)
        # One prior observation from the stationary walk. Conditional on a
        # step between groups, draw one observation at each endpoint. Half
        # their expected squared distance equals within-group variance plus
        # between-group displacement energy. A remote population cannot
        # inflate a local scale just by translating away from all its neighbours.
        between = 0.0
        for i, row in enumerate(links):
            near = np.flatnonzero(row)
            delta = mean[near] - mean[i]
            between += float(row[near] @ np.einsum("ij,ij->i", delta, delta))
        prior, d = (volume @ variance + 0.5 * between) / volume.sum(), mean.shape[1]
        gap = self.means - mean[home]
        within = self.scatter + matmul((self.counts[:, None] * gap).T, gap)
        within.flat[:: d + 1] += prior / d
        rank = within.trace() ** 2 / np.einsum("ij,ij->", within, within)
        return _Frame(prior, rank, home, self.volume, matmul(share, mean)[home], *_contrasts(count, mean))

    def level(self, home):
        """Squared distance up to which two parts of a group are one: half the typical distance of two rows.

        First, for every group, the median of the mean squares between its
        rows and those in its reach; then the median of these medians over the
        rows in reach. A group at the rim is far from all others, but they are
        not far from each other.
        """
        _, mean, variance, _, _, share = self._groups(home)
        apart = np.empty(len(mean))
        for i, weight in enumerate(share):
            delta = mean - mean[i]
            apart[i] = _median(np.einsum("ij,ij->i", delta, delta) + variance + variance[i], weight)
        return np.array([0.25 * _median(apart, weight) for weight in share])


def _median(values, weights):
    """The least value that has half of the weight at or below it."""
    order = np.argsort(values, kind="stable")
    below = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(below, 0.5 * below[-1])]])


def _forest(links, volume, home=None):
    """The maximum-contact spanning forest in decreasing score order (C++20 Kruskal)."""
    k = len(links)
    if k < 2:
        return []
    out_a = np.empty(k, dtype=np.int32)
    out_b = np.empty(k, dtype=np.int32)
    n_out = np.empty(1, dtype=np.int64)
    _native.serial(
        "fissure_forest",
        k,
        np.ascontiguousarray(links, dtype=np.float64),
        np.ascontiguousarray(volume, dtype=np.float64),
        None if home is None else np.ascontiguousarray(home, dtype=np.int32),
        out_a,
        out_b,
        n_out,
    )
    m = int(n_out[0])
    return list(zip(out_a[:m].tolist(), out_b[:m].tolist()))


def dense(quotient):
    """Contacts between groups as a table without its diagonal, and their volumes."""
    ptr, col, weight = quotient
    k = len(ptr) - 1
    row = np.repeat(np.arange(k), np.diff(ptr))
    links = np.zeros((k, k))
    links[row, col] = weight
    np.fill_diagonal(links, 0.0)
    return links, np.bincount(row, weights=weight, minlength=k)


class _Seen:
    """What the blocks look like where their contacts were found: their variance there."""

    def __init__(self, rows, label, retire=False):
        k = int(label.max()) + 1
        self.n = np.bincount(label, minlength=k).astype(float)
        self.sum, self.square = np.zeros((k, rows.shape[1])), np.zeros(k)
        for first in range(0, len(rows), 1 << 16):
            raw_sl = rows[first:first + (1 << 16)]
            part, at = np.asarray(raw_sl, dtype=float), label[first:first + (1 << 16)]
            np.add.at(self.sum, at, part)
            self.square += np.bincount(at, weights=np.einsum("ij,ij->i", part, part), minlength=k)
            if retire:
                _native.serial("fissure_retire", _native.Source(raw_sl).ref)

    def within(self, members):
        n, total = self.n[members].sum(), self.sum[members].sum(axis=0)
        return max(0.0, self.square[members].sum() - float(total @ total) / n) / n


def coarsen(x, owner, count, coarse, z, contacts, sites=None, passage=None, seen_=None):
    """Merge the strongest contact without an interface until every contact shows one.

    The blocks ``z`` are pieces of the groups ``coarse``. Pieces of one group
    meet first, in the frame of the groups: the motions between these tell how
    the populations vary, and the sampling noise of small pieces would hide
    it. What is left of them makes the frame in which all others meet.

    Returns the labels, the number of pairs tested, the merges in order, the
    contacts and volumes of the remaining groups, and the squared distance up
    to which two parts of each are one.
    """
    links, volume = dense(contacts.quotient(z))
    k = len(volume)
    if k == 1:
        return z, 0, [], links, volume, np.zeros(1)
    parts = x.moments(owner, z, np.bincount(z, weights=count).astype(np.int64))
    blocks = _Blocks(x, parts, links, volume)
    clock = math.log(contacts.clock)
    size = np.bincount(z, weights=np.diff(contacts.ptr))
    has_sites = sites is not None
    packed = None if has_sites else np.bincount(z, weights=0.0 * count if contacts.spread is None else count * contacts.spread, minlength=k)
    layout = contacts.arrange(z, sites=sites)
    sites = None
    grain = _native.call_int("fissure_pair_grain")
    generation = list(range(k))
    node = list(range(k))
    members = [[b] for b in range(k)]
    live_of = list(range(k))
    merges = []
    geometry, tested, exits, everything, pairs = {}, {}, {}, volume.sum(), 0

    def measure(forest):
        # A merge makes the results of later pairs obsolete, so look ahead only
        # while the pairs in hand leave processors idle.
        fresh, load = {}, 0.0
        for i, j in forest:
            key = generation[i], generation[j]
            if key in geometry:
                continue
            fresh[key] = members[i], members[j]
            load += max(size[i] + size[j], grain)
            if load >= grain * _native.threads():
                break
        geometry.update(zip(fresh, layout.pairs(list(fresh.values())).tolist()))

    def contact(forest, t):
        i, j = forest[t]
        pair = generation[i], generation[j]
        if pair not in tested:
            if pair not in geometry:
                measure(forest[t:])
            tested[pair] = frame.contact(parts[i], parts[j], clock, *geometry[pair])
        return tested[pair]

    def open_(forest, t):
        """How open a single contact is."""
        margin = contact(forest, t).margin
        return margin if passage is None else margin + passage.between(*forest[t])

    def join(i, j, meeting, margin):
        if passage is not None:
            passage.join(i, j)
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
        for prop in members[j]:
            live_of[prop] = i
        members[i] = members[i] + members[j]
        members[j] = None
        parts[i] = meeting.join(parts[i], parts[j])
        parts[j] = None
        volume[i] += volume[j]
        size[i] += size[j]
        links[i] += links[j]
        links[i, i] = 0.0
        links[:, i] = links[i]
        links[j] = links[:, j] = 0.0

    def ensure_exits():
        fresh = [b for b in range(k) if members[b] is not None and generation[b] not in exits]
        if not fresh:
            return
        geom, f_ptr, f_col, f_val = layout.mouth_exits([members[b] for b in fresh])
        for idx_f, b in enumerate(fresh):
            walked_unit, mass = float(geom[idx_f, 2]), float(geom[idx_f, 3])
            if has_sites:
                var_pi = float(geom[idx_f, 4])
            elif seen_ is not None:
                var_pi = seen_.within(members[b])
            else:
                var_pi = (parts[b].trace - float(packed[members[b]].sum())) / parts[b].count
            # What a walker from anywhere in the block covers inside of it
            # until it leaves under the energy-weighted velocity clock, in
            # squared lengths, against the stationary variance var_pi of the
            # block: twice as much for any subset of a product factor.
            if not (var_pi > 0.0 and math.isfinite(var_pi) and math.isfinite(walked_unit)):
                away_b = -math.inf
            else:
                walked = (1.0 - mass / everything) * walked_unit
                away_b = math.log(2.0) + math.log(var_pi) - math.log(walked) if walked > 0.0 else math.inf
            p0, p1 = int(f_ptr[idx_f]), int(f_ptr[idx_f + 1])
            flux_b = list(zip(f_col[p0:p1].tolist(), f_val[p0:p1].tolist()))
            exits[generation[b]] = (away_b, var_pi, flux_b)

    def leaking(forest):
        """The first contact in forest order whose exits open under the velocity clock.

        Escapes over different contacts add up. Pass 1 checks mutually open
        blocks; if none exist, Pass 2 checks a single open block (under its own
        crowd bound, spread-capped by its partner, weighted by its closed-target
        flux share) exiting into its dominant live exit partner. If exits stall,
        fall back to the knot-free Grenander LCM unimodality test.
        """
        ensure_exits()

        # Pass 1: mutual exit in strict forest order (one_best).
        for i, j in forest:
            margin = min(exits[generation[i]][0], exits[generation[j]][0])
            if margin > -math.inf:
                margin += _crowd(min(parts[i].count, parts[j].count), len(x))
            if margin >= 0.0:
                return [(i, j, margin)]

        # Pass 2: one-sided multi-contact exit into dominant partner (ambient first-look only;
        # held-out passage blocks are already view-certified, and a single-contact block has no
        # additional contacts to add up beyond the direct contact test).
        if passage is None:
            live_flux = {}
            open_cache = {}

            def is_open(b):
                val = open_cache.get(b)
                if val is None:
                    a_b = exits[generation[b]][0]
                    val = (a_b > -math.inf) and (a_b + _crowd(parts[b].count, len(x)) >= 0.0)
                    open_cache[b] = val
                return val

            def partner_flux(b):
                res = live_flux.get(b)
                if res is None:
                    by_live = {}
                    for prop, val in exits[generation[b]][2]:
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
                    a_s, v_s, _ = exits[generation[s]]
                    _, v_p, _ = exits[generation[p]]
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

        # Pass 3: knot-free O(M) ball-restricted Grenander LCM unimodality test in C++20 (zero hard N cap, zero constants).
        found = []
        if forest:
            active = [b for b in range(k) if members[b] is not None]
            blk_map = np.full(k, -1, dtype=np.int32)
            for idx_b, b in enumerate(active):
                for m0 in members[b]:
                    blk_map[m0] = idx_b
            blk_of_site = np.ascontiguousarray(blk_map[z], dtype=np.int32)
            pa = np.array([blk_map[i] for i, _ in forest], dtype=np.int32)
            pb = np.array([blk_map[j] for _, j in forest], dtype=np.int32)
            margins = np.empty(len(forest), dtype=np.float64)
            own_c = np.ascontiguousarray(owner) if owner.dtype in (np.uint16, np.uint32) else np.ascontiguousarray(owner, dtype=np.uint32)
            _native.call(
                "fissure_unimodal_pairs",
                x.source.ref,
                None if x.store is None else x.store.handle,
                int(bool(getattr(x, "external", False))),
                own_c,
                int(own_c.dtype.itemsize),
                blk_of_site,
                len(active),
                pa,
                pb,
                len(forest),
                margins,
            )
            for (i, j), m_val in zip(forest, margins.tolist()):
                if m_val >= 0.0:
                    found.append((i, j, m_val))
        return found

    def groups():
        """The group of every block."""
        out = np.empty(k, np.int32)
        for label, own in enumerate(filter(None, members)):
            out[own] = label
        return out

    home = np.empty(k, np.int32)
    home[z] = coarse
    for within in (True, False):
        if within and home.max() + 1 == k:
            continue  # every block is a whole group
        home = home if within else groups()
        frame = blocks.frame(home)
        tested.clear()
        while True:
            forest = _forest(links, volume, home if within else None)
            if not forest:
                break
            if passage is not None:
                # Velocity-clock exit sweep on intact view-proposed blocks before direct contact
                # merges erase weaker orthogonal product factors.
                ensure_exits()
                hy_sweep = []
                for i, j in forest:
                    m_ex = min(exits[generation[i]][0], exits[generation[j]][0])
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
                        join(i, j, _Meeting(parts[i], parts[j]), margin)
                        into[j] = i
                    continue
            # The strongest contact without an interface goes first.
            found = next(((t, m) for t in range(len(forest)) if (m := open_(forest, t)) >= 0.0), None)
            if found is not None:
                t, margin = found
                join(*forest[t], contact(forest, t).meeting, margin)
                continue
            # Every single contact shows one. Close the strongest open exit
            # contact before direct contact testing resumes.
            sweep = leaking(forest)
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
                join(i, j, _Meeting(parts[i], parts[j]), margin)
                into[j] = i
        pairs += len(tested)

    live = np.array([i for i in range(k) if members[i] is not None])
    final = groups()
    return final[z], pairs, merges, links[np.ix_(live, live)], volume[live], blocks.level(final)
