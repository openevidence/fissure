"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from ctypes import byref
from dataclasses import dataclass

import numpy as np

from . import _native
from ._native import matmul
from ._support import Block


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

    def __init__(self, left, right, axes, upright, lifted_upright=None):
        source, r = left.source, len(axes)
        self._axes = axes
        self.length, self.axis = _direction(left.mean - right.mean)
        self.toward = np.empty((2, left.mean.size))  # A and B times the axis
        if r:
            ca = source.chart(left, axes, upright, lifted_upright)
            cb = source.chart(right, axes, upright, lifted_upright)
            self.chart = ca + cb
        else:
            self.chart = np.empty((0, 0))
        shared, deviation = np.empty(1), np.empty(1)
        pair = source.ready(left, right)
        source._call("fissure_meet", byref(pair[0]), byref(pair[1]), axes, upright.handle, 0, self.axis,
                     left.trace + right.trace, None, self.toward, shared, deviation)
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
        if left.chart is not None and right.chart is not None and len(self._axes):
            r = len(self._axes)
            if 8 * r * r * (len(left.source._charts) + 1) <= 256 << 20:
                vd = matmul(self._axes, self.length * self.axis)
                out.chart = left.chart + right.chart + weight * np.outer(vd, vd)
                left.source._charts[id(out)] = out
        left.source.drop_chart(left, right)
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


def _expit(x):
    """1 / (1 + exp(-x)) without overflow."""
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _log_mills(z):
    """log of the normal distribution over its density at z."""
    if z > -20.0:
        return math.log(0.5 * math.erfc(-z / math.sqrt(2.0))) + 0.5 * z * z + 0.5 * math.log(2.0 * math.pi)
    tail = -z
    for i in range(16, 0, -1):
        tail = -z + i / tail
    return -math.log(tail)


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
    return root, directions, singular**2 / (len(root) - 1), axes


def _scale_field(parts, prior):
    """One log variance at each original site of the quotient graph.

    Work in the same count-weighted basis as the centre contrasts. An
    additive constant (including choice of input units) projects out.
    """
    counts = np.array([part.count for part in parts])
    scales = np.array([part.trace + prior for part in parts]) / counts
    field = np.log(scales)
    field -= np.average(field, weights=counts)
    return np.sqrt(counts) * field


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
    missing: float
    memory: float
    resolved: float
    noise: float
    reach_fn: object = None
    _reach_cache: object = None

    def overlap(self, dest=1.0):
        """Log odds that both are one population, from their positions and spreads.

        On a chart the odds of an unresolved scale are the energy orthogonal to
        the observed step relative to that along it. An observed jump pays the
        full unexplained displacement; along a chart only the aligned rate is
        seen, and its survival over a unit exponential time is 1 / (1 + rate).
        ``dest`` is the conditional exit-destination probability 2 Q_ij / (ext_i + ext_j)
        weighting separate-origin odds B_1.
        """
        odds = self.residual * self.missing
        chart = 0.0
        if math.isfinite(odds):
            chart = np.logaddexp(math.log(odds) if odds else -math.inf, -self.spread) - math.log1p(odds)
        chart += self.memory - math.log1p(self.innovation / (1.0 + self.residual))
        resolved = self.resolved + (math.log(dest) if dest > 0.0 else -math.inf)
        return float(np.logaddexp(self.noise, max(resolved, chart)))

    def get_reach(self):
        if self._reach_cache is None:
            self._reach_cache = self.reach_fn() if self.reach_fn is not None else -math.inf
        return self._reach_cache

    def margin(self, leaving=0.0, wider=0.0, dest=1.0):
        b = self.base + wider
        ov = self.overlap(dest)
        m = b + ov
        lv = leaving * math.exp(wider) / (1.0 + self.residual)
        if lv > 0.0:
            m = max(m, math.log(lv * math.pi**2 / 3.0))
        if m >= 0.0:
            return m
        return max(m, min(b, 0.0) + self.get_reach())


def _stretch(clock, residual, conductance, perimeter, mass):
    """Log time of the walk between two sides, relative to the same mass in one uniform strip.

    ``mass`` is the harmonic volume of the sides. Below zero the walk is held
    up between them: there is an interface.
    """
    return math.log1p(residual) - math.log(conductance) + clock - math.log(mass / 3.0) + 2.0 * math.log(perimeter)


@dataclass
class _Background:
    """The frame of all merge tests of a graph: its scale, its axes and what they leave to chance."""

    variance: float
    rank: float
    spectrum: np.ndarray
    local_model: dict  # per-module localized origin & radial excess statistics
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray
    scale_field: np.ndarray
    pilot_map: tuple | None = None
    lifted_upright: object = None

    def __post_init__(self):
        self.upright = _native.Upright(self.axes.T)

    def _local_context(self, left, right, has_external=True):
        """Return (local_origin, local_log_noise) weighted by 1 / (1 + eta) on Q_mod."""
        lm = self.local_model
        km = lm["km"]
        if km <= 1 or not has_external:
            p_loc = lm["pi"]
            hm = np.ones(km, dtype=np.float64)
        else:
            mod_of_cand = lm["mod_of_cand"]
            mab = sorted({mod_of_cand[ci] for ci in left.members} | {mod_of_cand[ci] for ci in right.members})
            eu = lm["eta_w"][:, mab].min(axis=1)
            hm = np.where(np.isfinite(eu), 1.0 / (1.0 + eu), 0.0)
            w_loc = hm * lm["vol"]
            w_sum = float(w_loc.sum())
            p_loc = w_loc / w_sum if w_sum > 0.0 else lm["pi"]
        mu0 = matmul(p_loc, lm["means"])
        d = lm["d"]
        h0 = hm[lm["mod_of_cand"]]
        w_v0 = h0 * lm["vol0"]
        wv0_s = float(w_v0.sum())
        p_v0 = w_v0 / wv0_s if wv0_s > 0.0 else lm["pi0"]
        eff = max(0.0, float(p_v0 @ lm["diff0"]))
        err = math.sqrt(float((p_v0 * p_v0) @ lm["var0"]))
        rate = 1.0 + 0.5 * d * float(p_v0 @ lm["contr0"])
        if eff > 0.0 and err > 0.0:
            z_a = eff / err - rate * err
            eff *= _expit(math.log(rate * err) + _log_mills(z_a))
        exc_v = rate * math.expm1(eff)
        exc = exc_v / (1.0 + exc_v)
        if exc <= 0.0:
            return mu0, -math.inf
        ret = lm["retained"]
        losses = np.log1p(exc * (1.0 - ret) / ret)
        infl = 0.5 * float(p_loc @ (lm["dim0"] * lm["contr"] * losses))
        if infl <= 0.0:
            return mu0, -math.inf
        g_loc = float(hm @ matmul(lm["m_wit"], hm))
        info = np.finfo(float)
        energy = np.outer(p_loc, p_loc) * lm["gap2"]
        g_gab = 0.0
        for part, total in (
            (p_loc @ lm["returned"], p_loc @ lm["offset2"]),
            (np.sum(energy * lm["beyond"]), energy.sum()),
        ):
            share = min(max(float(part / total), info.tiny), 1.0 - info.eps) if total > 0.0 else 0.5
            g_gab += _log_odds(share)
        ln_loc = infl + math.log(-math.expm1(-infl)) - max(0.0, g_loc) - max(0.0, g_gab)
        return mu0, ln_loc

    def contact(self, left, right, clock, residual, conductance, perimeter, mass, has_external=True):
        """What two blocks reveal of an interface or of separate origins."""
        meeting = _Meeting(left, right, self.axes, self.upright, self.lifted_upright)
        av = (left.trace + self.variance) / left.count
        bv = (right.trace + self.variance) / right.count
        delta = left.mean - right.mean
        spread = _spread_distance(left, right, av, bv, meeting, self.rank)
        innovation, missing, memory = self._innovation(left, right, meeting)
        meeting.chart = None

        # Two centres drawn around the localized walk origin against one.
        mu0, local_noise = self._local_context(left, right, has_external)
        out_left, out_right = left.mean - mu0, right.mean - mu0
        scale = float(out_left @ out_left + out_right @ out_right) / (av + bv)
        prior = 0.25 * np.log1p(self.rank * scale * self.spectrum).sum()
        information = 0.5 * self.rank * (scale / (1.0 + scale)) ** 2
        precision = math.log(information) - math.log1p(information) if information else -math.inf
        distance = 0.25 * self.rank * float(delta @ delta) / (av + bv)
        resolved = precision + prior - distance - spread - innovation
        noise = local_noise + math.log(missing)
        return _Contact(meeting, _stretch(clock, residual, conductance, perimeter, mass), residual, spread, innovation, missing, memory, resolved, noise, lambda l=left, r=right, mt=meeting: _compute_stretched_reach(l, r, mt))

    def _innovation_pilot(self, left, right, meeting):
        """Exact rank-2 Woodbury downdate against the fixed coarse pilot basis U_0.

        Projects any fine unit contrast f out of the pilot basis P_0 via
        M_{-f} = M_0 - p g^T (p = P_0^T f, g = sqrt(m) Delta), reducing
        identically to the rank-1 formula whenever f lies in span(P_0).
        """
        fine_to_pilot, init_counts, counts0, inv_root_c0 = self.pilot_map
        a, b = left.count, right.count
        mass = a * b / (a + b)
        k0 = len(inv_root_c0)
        pilots_l = {int(fine_to_pilot[mb]) for mb in left.members}
        pilots_r = {int(fine_to_pilot[mb]) for mb in right.members}
        whole_l = sum(int(counts0[p]) for p in pilots_l) == a
        whole_r = sum(int(counts0[p]) for p in pilots_r) == b
        if whole_l and whole_r:
            # Algebraically g == h = M_0^T p_vec: exact O(r^2) rank-1 path, zero d x d scatter formation!
            p_vec = np.zeros(k0, dtype=np.float64)
            for p in pilots_l:
                p_vec[p] = math.sqrt(mass) / a
            for p in pilots_r:
                p_vec[p] = -math.sqrt(mass) / b
            p_vec *= self.root_counts
            return self._innovation_rank1(left, right, meeting, p_vec)
        p_vec = np.zeros(k0, dtype=np.float64)
        for mb in left.members:
            p_vec[fine_to_pilot[mb]] += (math.sqrt(mass) / a) * init_counts[mb]
        for mb in right.members:
            p_vec[fine_to_pilot[mb]] -= (math.sqrt(mass) / b) * init_counts[mb]
        p_vec *= inv_root_c0
        g_vec = math.sqrt(mass) * (left.mean - right.mean)

        d = left.mean.size
        iso = 2.0 * self.variance / d
        inner = left.trace + right.trace
        trace = inner + 2.0 * self.variance
        square = meeting.square + 2.0 * iso * inner + (iso * iso) * d
        directional = meeting.deviation / square
        shape = meeting.chart / trace
        shape.flat[:: len(shape) + 1] += iso / trace
        variance = trace / ((a + b) * self.rank)
        spherical = trace**2 / (d * square)

        kept = variance / (variance + directional * self.power)
        V0 = self.axes
        V0T = V0.T
        r = len(kept)
        untouched = d - r

        def apply_A0(x):
            return x + matmul(V0T, (kept - 1.0) * matmul(V0, x))

        # Exact baseline 2 tr(A_0 S^2) - tr((A_0 S)^2) = off + seen0 in O(r^2)
        response0 = kept[:, None] * shape
        seen0 = 2.0 * float(np.sum(response0 * shape)) - float(np.sum(response0 * response0.T))
        off, rest = 0.0, d - r
        if rest:
            off = max(0.0, meeting.square - float(np.sum(meeting.chart**2)))
            off += 2.0 * iso * max(0.0, inner - float(np.trace(meeting.chart)))
            off = (off + iso * iso * rest) / trace**2
            if np.finfo(float).eps * square / trace**2 > 2.0**-33 * (off + seen0):
                off = self._remainder(left, right, iso, trace)

        p2 = float(p_vec @ p_vec)
        scale_c = directional / max(k0 - 1, 1)
        if p2 <= 0.0 or scale_c <= 0.0:
            Ag = apply_A0(g_vec)
            energy = float(g_vec @ Ag) / variance
            dimension = untouched + float(kept.sum())
            information = 0.5 * (untouched + float(kept @ kept))
            norm_Ag2 = float(Ag @ Ag)
            seen_all = off + seen0
        else:
            s0 = np.sqrt(max(k0 - 1, 1) * self.power)
            h_vec = matmul(V0T, s0 * matmul(p_vec, self.directions))
            Ah = apply_A0(h_vec)
            Ag = apply_A0(g_vec)
            B = np.column_stack((h_vec, g_vec))
            E = np.column_stack((Ah, Ag))
            S_inv = np.array([[-p2, -1.0], [-1.0, 0.0]], dtype=np.float64)
            W_inv = np.linalg.inv((variance / scale_c) * S_inv + B.T @ E)

            Afg = Ag - E @ (W_inv @ (E.T @ g_vec))
            energy = float(g_vec @ Afg) / variance
            norm_Ag2 = float(Afg @ Afg)

            EtE = E.T @ E
            dimension = untouched + float(kept.sum()) - float(np.sum(W_inv * EtE))
            A0_E = np.column_stack((apply_A0(Ah), apply_A0(Ag)))
            M_sq = W_inv @ EtE
            tr_Af2 = untouched + float(kept @ kept) - 2.0 * float(np.sum(W_inv * (E.T @ A0_E))) + float(np.sum(M_sq * M_sq.T))
            information = 0.5 * tr_Af2

            # Exact O(d^2) rank-2 correction to 2 tr(A_{-f} S^2) - tr((A_{-f} S)^2) using 2 matvecs S @ E
            sa_m = left.source.matrix(left, (left, right))
            sb_m = right.source.matrix(right, (left, right))
            X_E = (matmul(sa_m, E) + matmul(sb_m, E) + iso * E) / trace
            A0_XE = X_E + matmul(V0T, (kept - 1.0)[:, None] * matmul(V0, X_E))
            M_q = W_inv @ (E.T @ X_E)
            seen_all = (
                (off + seen0)
                - 2.0 * float(np.sum(W_inv * (X_E.T @ X_E)))
                + 2.0 * float(np.sum(W_inv * (X_E.T @ A0_XE)))
                - float(np.sum(M_q * M_q.T))
            )

        lack = max(0.0, 1.0 - (sum(meeting.along) + iso) / ((a + b) * variance))
        excess = max(0.0, (energy - (a + b) * lack) / dimension - 1.0)
        units = a + b + 1
        gain = units * math.log1p(excess / units) - math.log1p(excess)
        entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
        innovation = float(np.logaddexp(0.0, information * spherical * gain - entropy)) / mass

        field = self.scale_field
        missing = 1.0 - float(p_vec @ field) ** 2 / (float(field @ field) + 1.0 + self.rank)

        score2 = norm_Ag2 / variance**2
        phase = self.variance / (2.0 * information * self.rank) * score2
        lost = trace**2 / square * seen_all
        tiny = np.finfo(float).tiny
        gap = max(-math.expm1(-phase) + math.exp(-phase) * lost, tiny)
        memory = math.log(max(2.0 - gap, tiny)) - math.log(gap)
        return innovation, missing, memory

    def _innovation(self, left, right, meeting):
        """What the displacement of two blocks adds to the motions of all others.

        Returns the evidence for it per unit of mass, the share of the change of
        scale it leaves open, and how long the walk remembers its energy.

        If M contains sqrt(count) times each proposed centre and b is a unit
        contrast, M.T b is the displacement times sqrt(mass). Project b out
        of M *before* using the other displacements to estimate covariance.
        A one-rank inverse update evaluates this in the fixed basis of M.
        """
        if self.pilot_map is not None:
            return self._innovation_pilot(left, right, meeting)
        a, b = left.count, right.count
        mass = a * b / (a + b)
        contrast = np.zeros_like(self.root_counts)
        contrast[list(left.members)] = math.sqrt(mass) / a
        contrast[list(right.members)] = -math.sqrt(mass) / b
        contrast *= self.root_counts
        return self._innovation_rank1(left, right, meeting, contrast)

    def _innovation_rank1(self, left, right, meeting, contrast):
        a, b = left.count, right.count
        mass = a * b / (a + b)
        projection = matmul(contrast, self.directions)
        # A complete contrast basis has no orthogonal complement. Do not
        # contaminate a vanishing denominator with a squared rounding error.
        unexplained = 0.0
        if len(projection) < len(contrast) - 1:
            remainder = contrast - matmul(self.directions, projection)
            unexplained = remainder @ remainder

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
        shape = meeting.chart / trace
        shape.flat[:: len(shape) + 1] += iso / trace
        variance = trace / ((a + b) * self.rank)
        spherical = trace**2 / (d * square)
        ratio = self.power / (variance + directional * self.power)
        loss = directional * ratio
        kept = variance / (variance + directional * self.power)
        weights = projection**2
        # The denominator is 1 - weights @ loss. Its positive expansion
        # remains accurate when a contrast almost spans its own direction.
        denominator = unexplained + weights @ kept
        energy = (len(contrast) - 1) * (weights @ ratio) / denominator
        increment = (weights @ (kept * loss)) / denominator
        # A = v (v I + residual scatter)^{-1}. Under the reference,
        # expected quadratic energy is tr(A). A fractional increase in
        # variance has Fisher information tr(A^2) / 2. Compute both after
        # the same rank-one downdate, including the unobserved directions.
        untouched = d - len(kept)
        dimension = untouched + kept.sum() + increment
        second = (weights @ (kept**2 * loss)) / denominator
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
        innovation = float(np.logaddexp(0.0, information * spherical * gain - entropy)) / mass

        # The contrast under study estimates a whole covariance change. Its
        # Wishart mean-square error, relative to the squared matrix norm, is
        # 1 + rank per independent residual.
        field = self.scale_field
        missing = 1.0 - (contrast @ field) ** 2 / (field @ field + 1.0 + self.rank)

        # Score of the held-out displacement under the other motion modes.
        # A = v (vI + C)^-1. Choose isotropic Gaussian perturbations h in
        # feature space with E||A h||² equal to one stationary variance
        # per effective direction. The characteristic function of the
        # linear score perturbation gives exp(-Var/2) per crossing.
        displacement = matmul(self.axes, left.mean - right.mean)
        delivered = displacement * (kept / denominator)
        score2 = mass * (delivered @ delivered) / variance**2
        phase = self.variance / (2.0 * information * self.rank) * score2

        # Let S be the scatter of the pair, normalized by its trace. For two
        # standard normal vectors with cross-covariance H = I - A, the lag-one
        # covariance of their S energies is 2 tr(S H S H), against the variance
        # 2 tr(S S) of either. Evaluate one MINUS the correlation. In the centre
        # subspace write L for the projection of S and D for that of A. Then
        # ||L||² - tr(L H L H) = 2 tr(D L²) - tr((D L)²), which retains at least
        # half the first term because 0 <= D <= I.
        update = np.sqrt(kept * loss / denominator) * projection
        response = kept[:, None] * shape + np.outer(update, matmul(update, shape))
        seen = 2.0 * np.sum(response * shape) - np.sum(response * response.T)
        # The squared norm of S outside the centre subspace, by difference;
        # directly where that would cost more than half the digits.
        off, rest = 0.0, d - len(shape)
        if rest:
            off = max(0.0, meeting.square - float(np.sum(meeting.chart**2)))
            off += 2.0 * iso * max(0.0, inner - float(np.trace(meeting.chart)))
            off = (off + iso * iso * rest) / trace**2
            if np.finfo(float).eps * square / trace**2 > 2.0**-33 * (off + seen):
                off = self._remainder(left, right, iso, trace)
        lost = trace**2 / square * (off + seen)
        # Sum the two-sided correlation of the scalar walk.
        tiny = np.finfo(float).tiny
        gap = max(-math.expm1(-phase) + math.exp(-phase) * lost, tiny)
        memory = math.log(max(2.0 - gap, tiny)) - math.log(gap)
        return innovation, missing, memory

    def _remainder(self, left, right, iso, trace):
        """Squared norm of the normalized scatter outside the centre subspace."""
        r, d = self.axes.shape
        shape, found = np.empty((r, r)), np.empty(4)
        matrices = [left.source.matrix(block, (left, right)) for block in (left, right)]
        _native.call("fissure_shape", *matrices, iso, trace, self.axes, r, d, shape, found)
        return float(found[2])


def _groups(labels):
    """Members of every label, in ascending order."""
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def _modules(quotient, labels, state):
    """Modularity modules of the blocks, separately inside every pilot state.

    A bridge of one vertex cannot then mix the origins of two states.
    """
    ptr, col, weight = quotient
    k = len(ptr) - 1
    home = np.empty(k, np.int64)
    for block, rows in enumerate(_groups(labels)):
        values, counts = np.unique(state[rows], return_counts=True)
        home[block] = values[np.argmax(counts)]
    module = np.empty(k, np.int32)
    states = []
    for value in np.unique(home):
        members = np.flatnonzero(home == value)
        place = np.full(k, -1)
        place[members] = np.arange(len(members))
        row = np.repeat(np.arange(k), np.diff(ptr))
        inside = (place[row] >= 0) & (place[col] >= 0)
        sums = np.bincount(place[row[inside]], weights=weight[inside], minlength=len(members))
        sub = np.r_[0, np.cumsum(np.bincount(place[row[inside]], minlength=len(members)))]
        total = sums.sum()
        found = np.arange(len(members))
        if total > 0.0:
            units = np.ceil(weight[inside] * (float(1 << np.finfo(np.float64).nmant) / total))
            found = _native.multilevel(sub, place[col[inside]], units)
        found = found + len(states)
        module[members] = found
        states += [value] * (int(found.max()) + 1 - len(states))
    return module, np.array(states)


def _noise(x, parts, means, counts, within, radius2, labels, owner, quotient, volume, state):
    """Build the localized per-module background model (origin, Haar variance, resistance)."""
    k, d = means.shape
    ptr, col, weight = quotient
    metric = _native.Metric(within, np.sqrt(counts)[:, None] * means, len(x))
    dimension = metric.dimension
    second, fourth = x.whitened(owner, labels, means, metric)
    excess, var0 = x.concentration(parts, metric, second, fourth, True)
    del metric
    pooled = second.sum() / len(x)
    scale = (second + pooled) / counts if pooled else np.ones(k)
    shift = np.empty(k)
    _native.call("fissure_exchange", k, ptr, col, weight, volume, scale, dimension, shift)
    freedom = np.maximum(0.0, counts - 1.0)

    module, mod_state = _modules(quotient, labels, state)
    groups = _groups(module)
    km = len(groups)
    q_mod = np.zeros((km, km))
    np.add.at(q_mod, (module[np.repeat(np.arange(k), np.diff(ptr))], module[col]), weight)
    vol_mod = q_mod.sum(axis=1)
    counts_m = np.bincount(module, weights=counts, minlength=km)
    means_m = np.zeros((km, d))
    np.add.at(means_m, module, counts[:, None] * means)
    means_m /= counts_m[:, None]
    unions = [
        Block(x, np.concatenate([parts[i].rows for i in members]), means_m[m], None, None, ())
        for m, members in enumerate(groups)
    ]
    centres = np.sqrt(counts)[:, None] * (means - means_m[module])
    within += matmul(centres.T, centres)
    metric = _native.Metric(within, np.sqrt(counts_m)[:, None] * means_m, len(x))
    second, fourth = x.whitened(owner, module[labels], means_m, metric)
    log_ratio = np.array([
        x.union_concentration(union, [parts[i] for i in members], metric, second[m:m + 1], fourth[m:m + 1])
        for m, (union, members) in enumerate(zip(unions, groups))
    ])
    del metric

    pi_m = vol_mod / vol_mod.sum()
    centre = matmul(pi_m, means_m)
    offset = means_m - centre
    step = q_mod / vol_mod[:, None]
    back = matmul(step, matmul(step, means_m)) - centre
    offset2 = np.einsum("ij,ij->i", offset, offset)
    returned = np.einsum("ij,ij->i", back, offset)

    gap2, width = np.empty((km, km)), np.empty((km, km))
    for m, part in enumerate(unions):
        delta = means_m - part.mean
        gap2[m] = np.einsum("ij,ij->i", delta, delta)
        along = part.forms(delta) / np.where(gap2[m] > 0.0, gap2[m], 1.0)
        width[m] = np.sqrt((np.maximum(0.0, along) + radius2 / d) / part.count)
    del unions
    near = gap2 > 0.0
    beyond = np.maximum(0.0, 1.0 - 3.0 * (width + width.T) ** 2 / np.where(near, gap2, 1.0))
    slack = 1.0 - math.sqrt(np.finfo(float).eps)
    for m in range(km):
        filled = gap2[:, m, None] + gap2[m] < slack * gap2
        filled[m] = filled[:, m] = False
        near &= ~filled
    gap2 = np.where(near, gap2, 0.0)

    freedom_m = np.maximum(0.0, counts_m - 1.0)
    root = 1.0 / np.sqrt(vol_mod)
    walk = (q_mod * root[:, None]) * root - np.outer(np.sqrt(pi_m), np.sqrt(pi_m))
    walk *= walk
    eps = np.finfo(float).eps
    retained = np.clip(np.sum(walk, axis=1) / np.maximum(1.0 - pi_m, eps), eps, 1.0)
    reliable = np.exp(-log_ratio)
    witness = (reliable[:, None] * walk) * reliable[None, :]

    off = q_mod - np.diag(np.diag(q_mod))
    values, vectors = _native.eigh(np.diag(off.sum(axis=1)) - off)
    inverse = np.zeros(km)
    inverse[1:] = np.where(values[1:] > 0.0, 1.0 / np.where(values[1:] > 0.0, values[1:], 1.0), 0.0)
    pinv = matmul(vectors * inverse, vectors.T)
    diagonal = np.diag(pinv)
    resistance = np.maximum(0.0, diagonal[:, None] + diagonal[None, :] - 2.0 * pinv)
    harmonic = np.outer(vol_mod, vol_mod) / (vol_mod[:, None] + vol_mod[None, :])
    eta = harmonic * resistance / (counts_m[:, None] + counts_m[None, :])
    eta = np.where(mod_state[:, None] == mod_state[None, :], eta, np.inf)

    return {
        "vol0": volume.copy(),
        "pi0": volume / volume.sum(),
        "diff0": excess - shift,
        "var0": var0,
        "dim0": dimension,
        "contr0": freedom / (freedom + d),
        "means": means_m,
        "vol": vol_mod,
        "pi": pi_m,
        "contr": freedom_m / (freedom_m + d),
        "d": d,
        "retained": retained,
        "m_wit": witness,
        "offset2": offset2,
        "returned": returned,
        "gap2": gap2,
        "beyond": beyond,
        "eta_w": eta,
        "mod_of_cand": module,
        "km": km,
    }


def _background(x, eigenvalues, labels, owner, count, quotient, volume, state, precomputed=None):
    """The blocks and the frame of their merge tests."""
    d = len(eigenvalues)
    ptr, col, weight = quotient
    k = len(volume)
    if precomputed is None:
        parts = x.moments(owner, labels, np.bincount(labels, weights=count).astype(np.int64))
        within_pre = None
    else:
        fine_parts, fine_to_pilot = precomputed
        # Assemble exact pilot Block moments from fine children via parallel-axis theorem
        # (never calls x.moments() twice, preserving single-pass streamed/mmap RowStore).
        groups_p = _groups(fine_to_pilot)
        parts = []
        for p_id, kids in enumerate(groups_p):
            if len(kids) == 1:
                parts.append(fine_parts[int(kids[0])])
            else:
                kid_blocks = [fine_parts[int(b)] for b in kids]
                c_p = sum(b.count for b in kid_blocks)
                m_p = sum(b.count * b.mean for b in kid_blocks) / c_p
                tr_p = sum(b.trace + b.count * float((b.mean - m_p) @ (b.mean - m_p)) for b in kid_blocks)
                rows_p = np.concatenate([b.rows for b in kid_blocks])
                parts.append(Block(x, rows_p, m_p, float(tr_p), None, (p_id,)))
        fine_counts = np.array([b.count for b in fine_parts], dtype=np.float64)
        fine_means = np.stack([b.mean for b in fine_parts])
        pilot_means = np.stack([b.mean for b in parts])
        centres_fp = np.sqrt(fine_counts)[:, None] * (fine_means - pilot_means[fine_to_pilot])
        within_pre = x.pooled(fine_parts) + matmul(centres_fp.T, centres_fp)
    # One prior observation from the stationary quotient. Conditional on an
    # edge, draw one observation at each endpoint. Half their expected
    # squared distance equals within-block variance plus between-block
    # displacement energy. A remote population cannot inflate a local
    # scale just by translating away from all its neighbours.
    means = np.stack([part.mean for part in parts])
    counts = np.array([part.count for part in parts], dtype=np.float64)
    variance = np.array([part.trace / part.count for part in parts])
    between = 0.0
    for i in range(k):
        delta = means[col[ptr[i]:ptr[i + 1]]] - means[i]
        between += float(weight[ptr[i]:ptr[i + 1]] @ np.einsum("ij,ij->i", delta, delta))
    radius2 = (volume @ variance + 0.5 * between) / volume.sum()
    within = x.pooled(parts) if within_pre is None else within_pre
    within.flat[:: d + 1] += radius2 / d
    rank = within.trace()**2 / np.einsum("ij,ij->", within, within)
    spectrum = eigenvalues + radius2 / d
    spectrum /= spectrum.sum()
    factors = _contrasts(counts, means)
    local_model = _noise(x, parts, means, counts, within, radius2, labels, owner, quotient, volume, state)
    lifted_u = None
    m_axes = x.measure._keep[2]
    if m_axes is not None and not (x.blocks is not None and x._turn) and len(factors[3]):
        lifted_u = _native.Upright(matmul(m_axes, factors[3].T))
    return parts, _Background(radius2, rank, spectrum, local_model, *factors, _scale_field(parts, radius2), lifted_upright=lifted_u)


def _within(links, inside):
    """The contacts of some blocks among themselves."""
    out = np.zeros_like(links)
    out[np.ix_(inside, inside)] = links[np.ix_(inside, inside)]
    return out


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


def _dest_share(q_ij, ext_i, ext_j):
    """Conditional probability 2 Q_ij / (ext_i + ext_j) that a leaving step traverses (i, j)."""
    if q_ij <= 0.0:
        return 1.0
    other = max(0.0, ext_i - q_ij) + max(0.0, ext_j - q_ij)
    return 1.0 / (1.0 + other / (2.0 * q_ij))


def coarsen(x, eigenvalues, owner, count, z, contacts, pilot=None):
    """Merge the strongest contact without an interface until every contact shows one.

    When ``pilot`` is a coarser partition refined by ``z``, the background nuisance
    model stays anchored on ``pilot`` (via exact rank-2 Woodbury downdates), and
    coarsening first verifies splits inside each pilot block before global merges.
    Returns the labels, the number of pairs tested, the merges in order, and
    the contacts and volumes of the remaining blocks. Consumes ``contacts``.
    """
    ptr, col, weight = quotient = contacts.quotient(z)
    k = len(ptr) - 1
    row = np.repeat(np.arange(k), np.diff(ptr))
    volume = np.bincount(row, weights=weight, minlength=k)
    links = np.zeros((k, k))
    links[row, col] = weight
    np.fill_diagonal(links, 0.0)
    if k == 1:
        return z, 0, [], links, volume

    use_pilot = pilot is not None and int(pilot.max()) + 1 < k
    if use_pilot:
        init_counts = np.bincount(z, weights=count).astype(np.int64)
        parts = x.moments(owner, z, init_counts)
        ptr0, col0, w0 = q0 = contacts.quotient(pilot)
        k0 = len(ptr0) - 1
        row0 = np.repeat(np.arange(k0), np.diff(ptr0))
        vol0 = np.bincount(row0, weights=w0, minlength=k0)
        fine_to_pilot = np.zeros(k, dtype=np.int32)
        fine_to_pilot[z] = pilot
        parts0, bg0 = _background(x, eigenvalues, pilot, owner, count, q0, vol0, contacts.state, precomputed=(parts, fine_to_pilot))
        counts0 = np.array([part.count for part in parts0], dtype=np.float64)
        inv_root_c0 = 1.0 / np.sqrt(counts0)
        lm0 = bg0.local_model
        lm_fine = dict(lm0)
        lm_fine["vol0"] = volume.copy()
        lm_fine["pi0"] = volume / volume.sum()
        lm_fine["diff0"] = lm0["diff0"][fine_to_pilot]
        # Fine children inherit their parent pilot block nuisance variance intentionally.
        lm_fine["var0"] = lm0["var0"][fine_to_pilot]
        lm_fine["contr0"] = lm0["contr0"][fine_to_pilot]
        lm_fine["mod_of_cand"] = lm0["mod_of_cand"][fine_to_pilot]
        background = _Background(
            bg0.variance, bg0.rank, bg0.spectrum, lm_fine,
            bg0.root_counts, bg0.directions, bg0.power, bg0.axes, bg0.scale_field,
            pilot_map=(fine_to_pilot, init_counts.astype(np.float64), counts0, inv_root_c0),
            lifted_upright=bg0.lifted_upright,
        )
    else:
        fine_to_pilot = None
        parts, background = _background(x, eigenvalues, z, owner, count, quotient, volume, contacts.state)

    clock = math.log(contacts.clock)
    size = np.bincount(z, weights=np.diff(contacts.ptr))
    layout = contacts.arrange(z)
    grain = _native.call_int("fissure_pair_grain")
    generation = list(range(k))
    node = list(range(k))
    members = [[b] for b in range(k)]
    merges = []
    geometry, tested, faces, routes = {}, {}, {}, np.empty(1)

    def measure(forest):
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
            tested[pair] = background.contact(parts[i], parts[j], clock, *geometry[pair])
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

    def closed(asked, home, overlap, reach_arr, total):
        """Those of some blocks that show an interface against all others in the same home."""
        keys, fresh = {}, {}
        for i in asked:
            rest = [b for j in np.flatnonzero(home == home[i]) if j != i for b in members[j]]
            keys[i] = key = generation[i], frozenset(rest)
            if rest and key not in faces:
                fresh[key] = members[i], rest
        faces.update(zip(fresh, layout.pairs(list(fresh.values())).tolist()) if fresh else ())
        def _cl_m(i):
            f = faces[keys[i]]
            b = _stretch(clock, *f)
            m0 = max(b + overlap[i], min(b, 0.0) + reach_arr[i])
            lv = total[i] / volume[i] / (1.0 + f[0]) if total[i] > 0.0 else 0.0
            ml = math.log(lv * math.pi**2 / 3.0) if lv > 0.0 else -math.inf
            return float(np.logaddexp(m0, ml))
        return [i for i in asked if keys[i] not in faces or _cl_m(i) < 0.0]

    def run_phase(same_pilot_only):
        same_mask = (fine_to_pilot[:, None] == fine_to_pilot[None, :]) if same_pilot_only else None
        apply_dest = not same_pilot_only

        def active_links():
            return np.where(same_mask, links, 0.0) if same_pilot_only else links

        def shared():
            """The contact that opens most once other blocks conduct as well, if any opens."""
            inside = np.array([i for i in range(k) if members[i] is not None])
            while True:
                among = _within(active_links(), inside)
                total, forest = among.sum(axis=1), _forest(among, volume)
                overlap, reach_arr, home, wide = np.full(k, -math.inf), np.full(k, -math.inf), np.full(k, -1), []
                home[inside] = inside
                for t, (i, j) in enumerate(forest):
                    home[home == home[j]] = home[i]
                    here = contact(forest, t)
                    direct = among[i, j]
                    df = _dest_share(direct, total[i], total[j]) if apply_dest else 1.0
                    own = here.overlap(df)
                    overlap[i], overlap[j] = max(overlap[i], own), max(overlap[j], own)
                    leaving = direct / min(volume[i], volume[j])
                    margin = here.margin(leaving, 0.0, df)
                    if here._reach_cache is not None:
                        reach_arr[i] = max(reach_arr[i], here._reach_cache)
                        reach_arr[j] = max(reach_arr[j], here._reach_cache)
                    a, b = max(0.0, total[i] - direct), max(0.0, total[j] - direct)
                    if a * b > 0.0:
                        w_hi = math.log1p(a * b / (a + b) / direct)
                        df_hi = _dest_share(direct * math.exp(w_hi), total[i], total[j]) if apply_dest else 1.0
                        if here.margin(leaving, w_hi, df_hi) >= 0.0:
                            _native.serial("fissure_bypass", k, among.copy(), i, j, routes)
                            eff_q = max(direct, float(routes[0]))
                            w_real = math.log(eff_q / direct)
                            df_real = _dest_share(eff_q, total[i], total[j]) if apply_dest else 1.0
                            margin = here.margin(leaving, w_real, df_real)
                    if margin >= 0.0:
                        wide.append((margin, -t, i, j, here.meeting))
                if not wide:
                    return None
                first = sorted({i for _, _, *pair, _ in wide for i in pair})
                out = closed(first, home, overlap, reach_arr, total) or closed(np.setdiff1d(inside, first).tolist(), home, overlap, reach_arr, total)
                if not out:
                    margin, _, i, j, meeting = max(wide, key=lambda t: t[:2])
                    return i, j, meeting, margin
                inside = np.setdiff1d(inside, out)

        while True:
            cur = active_links()
            forest = _forest(cur, volume)
            if not forest:
                break
            row_sums = cur.sum(axis=1)
            for t, (i, j) in enumerate(forest):
                here = contact(forest, t)
                df = _dest_share(cur[i, j], row_sums[i], row_sums[j]) if apply_dest else 1.0
                margin = here.margin(cur[i, j] / min(volume[i], volume[j]), 0.0, df)
                if margin >= 0.0:
                    join(i, j, here.meeting, margin)
                    break
            else:
                found = None
                soon = {}
                for pair in forest:
                    for i in pair:
                        if i not in soon:
                            sh = cur[i].sum() / volume[i]
                            if sh * math.pi**2 / 3.0 >= 1.0:
                                soon[i] = sh
                if soon:
                    keys_l, fresh_l = {}, {}
                    for i in soon:
                        rest = [
                            b
                            for j in range(k)
                            if j != i and members[j] is not None and (not same_pilot_only or fine_to_pilot[j] == fine_to_pilot[i])
                            for b in members[j]
                        ]
                        keys_l[i] = key = generation[i], frozenset(rest)
                        if rest and key not in faces:
                            fresh_l[key] = members[i], rest
                    if fresh_l:
                        faces.update(zip(fresh_l, layout.pairs(list(fresh_l.values())).tolist()))
                    scores_l = {}
                    for i, sh in soon.items():
                        if keys_l[i] in faces:
                            lv = sh / (1.0 + faces[keys_l[i]][0])
                            if lv > 0.0:
                                scores_l[i] = math.log(lv * math.pi**2 / 3.0)
                    best_m, best_t = -math.inf, None
                    for t, (i, j) in enumerate(forest):
                        if i in scores_l and j in scores_l:
                            m_l = min(scores_l[i], scores_l[j])
                            if m_l > best_m or (m_l == best_m and best_t is not None and t < best_t):
                                best_m, best_t = m_l, t
                    if best_m >= 0.0 and best_t is not None:
                        found = (*forest[best_t], contact(forest, best_t).meeting, best_m)
                if found is None:
                    found = shared()
                if found is None:
                    break
                join(*found)

    if use_pilot:
        run_phase(same_pilot_only=True)
    run_phase(same_pilot_only=False)

    live = [i for i in range(k) if members[i] is not None]
    final = np.empty(k, np.int32)
    for label, i in enumerate(live):
        final[members[i]] = label
    return final[z], len(tested), merges, links[np.ix_(live, live)], volume[live]
