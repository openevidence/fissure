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
        # A = v (v I + residual scatter)^{-1}. Under the reference,
        # expected quadratic energy is tr(A). A fractional increase in
        # variance has Fisher information tr(A^2) / 2. Compute both after
        # the same rank-one downdate, including the unobserved directions.
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        information = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)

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
        mean = np.stack([total(self.counts * column) for column in self.means.T], axis=1) / count[:, None]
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


def _forest(links, volume):
    """The maximum-contact spanning forest in decreasing score order.

    Ranking by cut / sqrt(V_i + V_j) gives the contact current per incident
    volume. Keep direct contacts unless a path of stronger ones already
    joins their endpoints (Kruskal's algorithm).
    """
    i, j = np.nonzero(np.triu(links, 1))
    score = links[i, j] / np.sqrt(volume[i] + volume[j])
    parent = list(range(len(links)))

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    for t in np.lexsort((j, i, -score)):
        a, b = root(int(i[t])), root(int(j[t]))
        if a != b:
            parent[a] = b
            pairs.append((int(i[t]), int(j[t])))
    return pairs


def dense(quotient):
    """Contacts between groups as a table without its diagonal, and their volumes."""
    ptr, col, weight = quotient
    k = len(ptr) - 1
    row = np.repeat(np.arange(k), np.diff(ptr))
    links = np.zeros((k, k))
    links[row, col] = weight
    np.fill_diagonal(links, 0.0)
    return links, np.bincount(row, weights=weight, minlength=k)


def coarsen(x, owner, count, coarse, z, contacts):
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
    packed = np.bincount(z, weights=0.0 * count if contacts.spread is None else count * contacts.spread, minlength=k)
    layout = contacts.arrange(z)
    grain = _native.call_int("fissure_pair_grain")
    generation = list(range(k))
    node = list(range(k))
    members = [[b] for b in range(k)]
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

    def join(i, j, meeting, margin):
        merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
        node[i] = k + len(merges) - 1
        generation[i] = k + len(merges)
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

    def leaking(forest):
        """The contacts of two blocks that are both open to all others together.

        Escapes over different contacts add up. A block that leaves quickly over
        many contacts, each of them narrow, is no population of its own.
        """
        fresh = [b for b in range(k) if members[b] is not None and generation[b] not in exits]
        for b, (residual, conductance, _, mass) in zip(fresh, layout.mouths([members[b] for b in fresh]).tolist()):
            # What a walker from anywhere in the block covers inside of it
            # until it leaves, in squared lengths, against the variance of the
            # block: twice as much for a level of any factor of a product.
            stay = max(0.0, 1.0 - links[b].sum() / volume[b])
            walked = (1.0 + residual) / conductance * mass * (1.0 - mass / everything) * stay
            within = (parts[b].trace - packed[members[b]].sum()) / parts[b].count
            exits[generation[b]] = -math.inf if within <= 0.0 else math.log(2.0 * within / walked) if walked > 0.0 else math.inf
        found = []
        for i, j in forest:
            # Real exits resist better than a crowd that chance makes of the smaller block.
            margin = min(exits[generation[i]], exits[generation[j]])
            if margin > -math.inf:
                margin += _crowd(min(parts[i].count, parts[j].count), len(x))
            if margin >= 0.0:
                found.append((i, j, margin))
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
            # The strongest contact without an interface goes first.
            forest = _forest(np.where(home[:, None] == home, links, 0.0) if within else links, volume)
            found = next(((t, m) for t in range(len(forest)) if (m := contact(forest, t).margin) >= 0.0), None)
            if found is not None:
                t, margin = found
                join(*forest[t], contact(forest, t).meeting, margin)
                continue
            # Every single contact shows one. What leaks over all of them
            # together closes at once, so that no block decides for the next.
            open_ = leaking(forest) if forest else []
            if not open_:
                break
            into = list(range(k))
            for i, j, margin in open_:
                while into[i] != i:
                    i = into[i]
                while into[j] != j:
                    j = into[j]
                join(i, j, _Meeting(parts[i], parts[j]), margin)
                into[j] = i
        pairs += len(tested)

    live = np.array([i for i in range(k) if members[i] is not None])
    final = groups()
    return final[z], pairs, merges, links[np.ix_(live, live)], volume[live], blocks.level(final)
