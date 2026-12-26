"""Coarsen candidate blocks by diffusion relative to an interface null."""

from __future__ import annotations

import math
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, log_ndtr
import warnings
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import LinAlgWarning as _LinAlgWarning, solve as _solve_spd

from ._propose import _groups, _multilevel, contract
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

    def gram(self, axes):
        if self.factor is None:
            return axes @ self.scatter @ axes.T
        if not len(self.factor):
            return np.zeros((len(axes), len(axes)), dtype=np.float64)
        proj = axes @ self.factor.T
        return proj @ proj.T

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


@njit(cache=True, nogil=True)
def _haar_variance(scatter, df):
    """Variance of m times the normalized squared-radius concentration.

    Conditional on scatter, a centred Gaussian block has Haar-distributed
    row directions in the (m-1)-dimensional mean-zero subspace. Only the
    traceless part of its spectrum can fluctuate under these rotations.
    In dimensions one and two the fourth-power sum is constant.
    """
    if df <= 2:
        return 0.0
    square = scatter @ scatter
    t2 = np.sum(scatter * scatter)
    t3 = np.sum(square * scatter)
    t4 = np.sum(square * square)
    u = t2 - 1.0 / df
    v = t4 - 4.0 * t3 / df + 6.0 * t2 / df**2 - 3.0 / df**3
    numerator = (df**2 + 6 * df + 12) * u**2 + 2 * df * (df + 2) * v
    return 8.0 * (df - 2) * max(0.0, numerator) / ((df + 2)**2 * (df + 4) * (df + 6))


@njit(cache=True, nogil=True)
def _exchange(indptr, indices, weights, volume, scale, dimension):
    """Resolved change of scale between two endpoints of one contact.

    At stationarity the two ends sampled independently given a common
    middle vertex have the same joint law as a two-step walk. Compare
    assigning their scales in the observed vs. exchanged order. The squared
    Gaussian affinity of the two assignments is (4ab/(a+b)^2)^dimension.
    Use the orthogonal fraction of their squared relative displacement,
    (a-b)^2 / (a b). A constant scale field gives exactly zero.
    """
    shift = np.zeros(len(scale))
    for i, a in enumerate(scale):
        for slot in range(indptr[i], indptr[i + 1]):
            middle = indices[slot]
            endpoint = 0.0
            for t in range(indptr[middle], indptr[middle + 1]):
                j = indices[t]
                b = scale[j]
                distance = (a - b)**2 / (a * b)
                # 4ab/(a+b)^2 = 1 / (1 + distance / 4).
                resolved = -math.expm1(-dimension * math.log1p(0.25 * distance))
                endpoint += weights[t] * (resolved * distance)
            shift[i] += weights[slot] * (endpoint / volume[middle])
        shift[i] = math.log1p(shift[i] / volume[i])
    return shift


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
    return root, directions, singular**2 / (len(root) - 1), axes


def _scale_field(parts, prior):
    """One log variance at each original site of the quotient graph.

    Work in the same count-weighted basis as the centre contrasts. An
    additive constant (including choice of input units) projects out.
    """
    counts = np.array([part.count for part in parts])
    scales = np.array([part.trace() + prior for part in parts]) / counts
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


def _shape_moments(within, axes):
    """A normalized scatter matrix on the axes of the centres, and its energy outside of them."""
    tensor = within / within.trace()
    shape = axes @ tensor @ axes.T
    omitted = tensor - axes.T @ shape @ axes
    return shape, float(np.sum(omitted * omitted)) if len(axes) < len(within) else 0.0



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
    missing: float
    memory: float
    resolved: float
    noise: float
    reach_fn: object = None
    _reach_cache: object = None

    def overlap(self, dest=1.0):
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


@dataclass
class _Background:
    variance: float
    rank: float
    spectrum: np.ndarray
    local_model: dict
    root_counts: np.ndarray
    directions: np.ndarray
    power: np.ndarray
    axes: np.ndarray
    scale_field: np.ndarray
    rows: tuple  # the measure, its rows block after block, and where each block starts
    pilot_map: tuple | None = None

    def _positions(self, block, axis):
        """Rows of a block along a direction."""
        x, order, start = self.rows
        return np.concatenate([tile @ axis for b in block.members for tile in x.blocks(order[start[b]:start[b + 1]])])

    def _local_context(self, left, right, has_external):
        """Return (local_origin, local_log_noise) weighted by 1 / (1 + eta) on Q_mod."""
        lm = self.local_model
        km = lm["km"]
        if km <= 1 or not has_external:
            p_loc = lm["pi"]
            hm = np.ones(km, dtype=np.float64)
        else:
            mod_of_cand = lm["mod_of_cand"]
            mab = sorted(
                {mod_of_cand[ci] for ci in left.members}
                | {mod_of_cand[ci] for ci in right.members}
            )
            eu = lm["eta_w"][:, mab].min(axis=1)
            hm = np.where(np.isfinite(eu), 1.0 / (1.0 + eu), 0.0)
            w_loc = hm * lm["vol"]
            w_sum = float(w_loc.sum())
            p_loc = w_loc / w_sum if w_sum > 0.0 else lm["pi"]
        mu0 = p_loc @ lm["means"]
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
            lbf = (
                math.log(rate * err)
                + 0.5 * math.log(2.0 * math.pi)
                + log_ndtr(z_a)
                + 0.5 * z_a * z_a
            )
            eff *= float(expit(lbf))
        exc_v = rate * math.expm1(eff)
        exc = exc_v / (1.0 + exc_v)
        if exc <= 0.0:
            return mu0, -math.inf
        ret = lm["retained"]
        losses = np.log1p(exc * (1.0 - ret) / ret)
        infl = 0.5 * float(p_loc @ (lm["dim0"] * lm["contr"] * losses))
        if infl <= 0.0:
            return mu0, -math.inf
        g_loc = float(hm @ (lm["m_wit"] @ hm))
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


    def contact(self, left, right, base, residual, has_external=True):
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

        # Two centres drawn around that of the walk against one.
        mu0, local_noise = self._local_context(left, right, has_external)
        out_left, out_right = left.mean - mu0, right.mean - mu0
        scale = float(out_left @ out_left + out_right @ out_right) / (av + bv)
        prior = 0.25 * np.log1p(self.rank * scale * self.spectrum).sum()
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
        untouched = d - len(kept)

        if self.pilot_map is not None:
            fine_to_pilot, init_counts, inv_root_c0 = self.pilot_map
            k0 = len(inv_root_c0)
            p_vec = np.zeros(k0, dtype=np.float64)
            for mb in left.members:
                p_vec[fine_to_pilot[mb]] += (math.sqrt(mass) / a) * init_counts[mb]
            for mb in right.members:
                p_vec[fine_to_pilot[mb]] -= (math.sqrt(mass) / b) * init_counts[mb]
            p_vec *= inv_root_c0
            g_vec = math.sqrt(mass) * delta
            V0 = self.axes
            V0T = V0.T

            def apply_A0(xv):
                return xv + V0T @ ((kept - 1.0) * (V0 @ xv))

            shape, off = _shape_moments(scatter, V0)
            response0 = kept[:, None] * shape
            seen0 = 2.0 * float(np.sum(response0 * shape)) - float(np.sum(response0 * response0.T))
            p2 = float(p_vec @ p_vec)
            scale_c = directional / max(k0 - 1, 1)
            if p2 <= 0.0 or scale_c <= 0.0:
                Ag = apply_A0(g_vec)
                energy = float(g_vec @ Ag) / variance
                dimension = untouched + float(kept.sum())
                fisher = 0.5 * (untouched + float(kept @ kept))
                norm_Ag2 = float(Ag @ Ag)
                seen_all = off + seen0
            else:
                s0 = np.sqrt(max(k0 - 1, 1) * self.power)
                h_vec = V0T @ (s0 * (self.directions.T @ p_vec))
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
                fisher = 0.5 * (untouched + float(kept @ kept) - 2.0 * float(np.sum(W_inv * (E.T @ A0_E))) + float(np.sum(M_sq * M_sq.T)))
                X_E = (scatter @ E) / trace
                A0_XE = X_E + V0T @ ((kept - 1.0)[:, None] * (V0 @ X_E))
                M_q = W_inv @ (E.T @ X_E)
                seen_all = (
                    (off + seen0)
                    - 2.0 * float(np.sum(W_inv * (X_E.T @ X_E)))
                    + 2.0 * float(np.sum(W_inv * (X_E.T @ A0_XE)))
                    - float(np.sum(M_q * M_q.T))
                )
            lack = max(0.0, 1.0 - (sum(along) + iso) / ((a + b) * variance))
            excess = max(0.0, (energy - (a + b) * lack) / dimension - 1.0)
            units = a + b + 1
            gain = units * math.log1p(excess / units) - math.log1p(excess)
            entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
            innovation = float(np.logaddexp(0.0, fisher * spherical * gain - entropy)) / mass
            field = self.scale_field
            missing = 1.0 - float(p_vec @ field) ** 2 / (float(field @ field) + 1.0 + self.rank)
            phase = self.variance / (2.0 * fisher * self.rank) * norm_Ag2 / variance**2
            tiny = np.finfo(float).tiny
            gap = max(-math.expm1(-phase) + math.exp(-phase) * (trace**2 / square * seen_all), tiny)
            memory = math.log(max(2.0 - gap, tiny)) - math.log(gap)
        else:
            contrast = np.zeros_like(self.root_counts)
            contrast[list(left.members)] = math.sqrt(mass) / a
            contrast[list(right.members)] = -math.sqrt(mass) / b
            contrast *= self.root_counts
            projection = self.directions.T @ contrast
            unexplained = 0.0
            if len(projection) < len(contrast) - 1:
                remainder = contrast - self.directions @ projection
                unexplained = remainder @ remainder
            ratio = self.power / (variance + directional * self.power)
            loss = directional * ratio
            weights = projection**2
            denominator = unexplained + weights @ kept
            energy = (len(contrast) - 1) * (weights @ ratio) / denominator
            increment = (weights @ (kept * loss)) / denominator
            dimension = untouched + kept.sum() + increment
            second = (weights @ (kept**2 * loss)) / denominator
            fisher = 0.5 * (untouched + kept @ kept + 2.0 * second + increment**2)
            lack = max(0.0, 1.0 - (sum(along) + iso) / ((a + b) * variance))
            excess = max(0.0, (energy - (a + b) * lack) / dimension - 1.0)
            units = a + b + 1
            gain = units * math.log1p(excess / units) - math.log1p(excess)
            entropy = math.lgamma(a + b + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)
            innovation = float(np.logaddexp(0.0, fisher * spherical * gain - entropy)) / mass
            field = self.scale_field
            missing = 1.0 - (contrast @ field) ** 2 / (field @ field + 1.0 + self.rank)
            delivered = (self.axes @ delta) * (kept / denominator)
            phase = self.variance / (2.0 * fisher * self.rank) * mass * float(delivered @ delivered) / variance**2
            shape, off = _shape_moments(scatter, self.axes)
            update = np.sqrt(kept * loss / denominator) * projection
            response = kept[:, None] * shape + np.outer(update, update @ shape)
            seen = 2.0 * np.sum(response * shape) - np.sum(response * response.T)
            tiny = np.finfo(float).tiny
            gap = max(-math.expm1(-phase) + math.exp(-phase) * (trace**2 / square * (off + seen)), tiny)
            memory = math.log(max(2.0 - gap, tiny)) - math.log(gap)
        resolved = precision + prior - distance - spread - innovation
        def _reach_lazy(l=left, r=right, ax=axis, al=along, bg=self):
            lon = l.count * _stretched_py(l, al[0]) + r.count * _stretched_py(r, al[1])
            if lon > 0.0:
                pos = np.sort(np.concatenate([bg._positions(block, ax) for block in (l, r)]))
                lon *= _one_mode(len(pos), *_halves(pos)) / (l.count + r.count)
            return _log_odds(lon)
        return _Contact(base, residual, spread, innovation, missing, memory, resolved, local_noise + math.log(missing), _reach_lazy)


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


def _whitened_concentration(parts, whitening, radii, fourth, need_var):
    """Compute per-block log radial excess (and optional Haar variance) without (k, d, d) storage."""
    k = len(parts)
    d = whitening.shape[0]
    log_ratio = np.zeros(k, dtype=np.float64)
    var = np.zeros(k, dtype=np.float64) if need_var else None

    # Batch factored blocks into <= d-row chunks for peak BLAS3 throughput and O(d^2) scratch.
    buf_idx = []
    buf_f = []
    buf_rows = 0

    def flush_batch():
        nonlocal buf_rows
        if not buf_idx:
            return
        mat = np.vstack(buf_f) @ whitening
        off = 0
        for idx_b, f_b in zip(buf_idx, buf_f):
            r_b = len(f_b)
            sub = mat[off : off + r_b]
            off += r_b
            tot_r = radii[idx_b]
            m_c = parts[idx_b].count
            # Spectral identity: tr((R^T R)^p) == tr((R R^T)^p) for all p >= 1.
            gram = (sub @ sub.T) / tot_r
            t2 = float(np.sum(gram * gram))
            expected = (1.0 + 2.0 * t2) * (m_c - 1) / (m_c + 1)
            observed = m_c * fourth[idx_b] / (tot_r * tot_r)
            log_ratio[idx_b] = math.log(observed / expected)
            if need_var:
                var[idx_b] = _haar_variance(gram, m_c - 1) / (expected * expected)
        buf_idx.clear()
        buf_f.clear()
        buf_rows = 0

    for i_b, part in enumerate(parts):
        tot_r = radii[i_b]
        m_c = part.count
        if m_c <= 1 or part.trace() == 0.0 or tot_r == 0.0:
            continue
        if part.factor is not None:
            if len(part.factor):
                buf_idx.append(i_b)
                buf_f.append(part.factor)
                buf_rows += len(part.factor)
                if buf_rows >= d:
                    flush_batch()
            else:
                expected = (m_c - 1) / (m_c + 1)
                observed = m_c * fourth[i_b] / (tot_r * tot_r)
                log_ratio[i_b] = math.log(observed / expected)
        else:
            sh = (whitening.T @ part.scatter @ whitening) / tot_r
            expected = (1.0 + 2.0 * float(np.sum(sh * sh))) * (m_c - 1) / (m_c + 1)
            observed = m_c * fourth[i_b] / (tot_r * tot_r)
            log_ratio[i_b] = math.log(observed / expected)
            if need_var:
                var[i_b] = _haar_variance(sh, m_c - 1) / (expected * expected)
    flush_batch()
    return (log_ratio, var) if need_var else log_ratio


def _background(x, eigenvalues, labels, owner, quotient, volume, w, state=None):
    d = len(eigenvalues)
    parts = [None] * len(volume)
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
    # One prior observation from the stationary quotient. Conditional on an
    # edge, draw one observation at each endpoint. Half their expected
    # squared distance equals within-block variance plus between-block
    # displacement energy. A remote population cannot inflate a local
    # scale just by translating away from all its neighbours.
    means = np.stack([part.mean for part in parts])
    variance = np.asarray([part.trace() / part.count for part in parts])
    i, j, weight = _edges(quotient)
    delta = means[i] - means[j]
    between = weight @ np.einsum("ij,ij->i", delta, delta)
    radius2 = (volume @ variance + 0.5 * between) / volume.sum()
    within = _sum_scatter(parts, d)
    within.flat[:: d + 1] += radius2 / d
    rank = within.trace()**2 / np.sum(within * within)
    spectrum = eigenvalues + radius2 / d
    spectrum /= spectrum.sum()
    # Pairwise overlap uses local_model exclusively; global uncertainty is unused.
    uncertainty = -math.inf
    for i, part in enumerate(parts):
        part.members = (i,)
    factors = _contrasts([part.count for part in parts], means)
    field = _scale_field(parts, radius2)
    # Proposal-refinement-invariant modularity scale Q_mod = _multilevel(quotient).
    # When pilot states are present, build modularity modules within each
    # biconnected state so a 1-vertex bridge cannot mix origins across states.
    if state is not None and int(state.max()) > 0:
        cand_state = np.empty(len(volume), dtype=np.int64)
        for ci, rows_c in enumerate(_groups(labels)):
            vals_s, cnts_s = np.unique(state[rows_c], return_counts=True)
            cand_state[ci] = vals_s[int(np.argmax(cnts_s))]
        mod_of_cand = np.empty(len(volume), dtype=np.int32)
        mod_state_list = []
        moff = 0
        for s_val in np.unique(cand_state):
            c_idx = np.flatnonzero(cand_state == s_val)
            if len(c_idx) == 1:
                mod_of_cand[c_idx[0]] = moff
                mod_state_list.append(int(s_val))
                moff += 1
                continue
            sub_q = quotient[c_idx][:, c_idx].tocsr()
            tot_sq = float(sub_q.sum())
            if tot_sq <= 0.0:
                for ci in c_idx:
                    mod_of_cand[ci] = moff
                    mod_state_list.append(int(s_val))
                    moff += 1
                continue
            q_mesh = sub_q.copy()
            units = float(1 << np.finfo(np.float64).nmant)
            q_mesh.data = np.ceil(q_mesh.data * (units / tot_sq))
            loc_m = _multilevel(q_mesh, None)
            n_loc = int(loc_m.max()) + 1
            mod_of_cand[c_idx] = loc_m + moff
            mod_state_list.extend([int(s_val)] * n_loc)
            moff += n_loc
        mod_state = np.asarray(mod_state_list, dtype=np.int64)
    else:
        q_mesh = quotient.copy()
        tot_q = float(volume.sum())
        units = float(1 << np.finfo(np.float64).nmant)
        q_mesh.data = np.ceil(q_mesh.data * (units / tot_q))
        mod_of_cand = _multilevel(q_mesh, None)
        mod_state = None
    km = int(mod_of_cand.max()) + 1
    z_mod = mod_of_cand[labels]
    q_mod = contract(w, z_mod)
    vol_mod = np.asarray(q_mod.sum(axis=1)).ravel()

    mod_parts = [None] * km
    for ci, mi in enumerate(mod_of_cand):
        mod_parts[mi] = parts[ci] if mod_parts[mi] is None else mod_parts[mi].join(parts[ci])
    within_mod = _sum_scatter(mod_parts, d)
    within_mod.flat[:: d + 1] += radius2 / d

    means_m = np.stack([p.mean for p in mod_parts])
    counts_m = np.asarray([p.count for p in mod_parts], dtype=np.float64)
    factor_m = np.linalg.cholesky(within_mod)
    white_m = np.linalg.solve(factor_m, (np.sqrt(counts_m)[:, None] * means_m).T).T
    _, s_rad, vt_rad = np.linalg.svd(white_m, full_matrices=km < d)
    s_rad = np.pad(s_rad, (0, d - len(s_rad)))
    scales_rad = np.hypot(1.0 / math.sqrt(len(x)), s_rad / math.sqrt(max(1, km - 1)))
    whitening_m = np.linalg.solve(factor_m.T, vt_rad.T / scales_rad)

    radii_m = np.zeros(km)
    fourth_m = np.zeros(km)
    for mi, block in _blocks(x, z_mod, owner):
        residuals = (block - means_m[mi]) @ whitening_m
        r2 = np.einsum("ij,ij->i", residuals, residuals)
        radii_m[mi] += r2.sum()
        fourth_m[mi] += r2 @ r2
    radii_m[counts_m <= 1] = 0.0
    fourth_m[counts_m <= 1] = 0.0
    log_ratio = _whitened_concentration(mod_parts, whitening_m, radii_m, fourth_m, False)
    pi_m = vol_mod / vol_mod.sum()
    centre = pi_m @ means_m
    offset = means_m - centre
    step = q_mod.multiply(1.0 / vol_mod[:, None]).tocsr()
    back = step @ (step @ means_m) - centre
    offset2 = np.einsum("ij,ij->i", offset, offset)
    returned = np.einsum("ij,ij->i", back, offset)
    # Cut one unimodal population at its mode (Khintchine): each side's mean lies
    # within sqrt(3) of its own standard deviation, so the two means sit at most
    # sqrt(3) * (s_a + s_b) apart. Only the excess across Gabriel neighbours needs
    # a second population. Computed via thin factors to stay strictly O(N * d).
    gap2 = np.zeros((km, km))
    width = np.zeros((km, km))
    for mi, part in enumerate(mod_parts):
        delta_m = means_m - part.mean
        gap2[mi] = np.einsum("ij,ij->i", delta_m, delta_m)
        denom_g = np.where(gap2[mi] > 0.0, gap2[mi], 1.0)
        if part.factor is not None:
            if len(part.factor):
                proj_m = delta_m @ part.factor.T
                along = np.einsum("ij,ij->i", proj_m, proj_m) / denom_g
            else:
                along = np.zeros(km, dtype=np.float64)
        else:
            along = np.einsum("ij,ij->i", delta_m @ part.scatter, delta_m) / denom_g
        width[mi] = np.sqrt((np.maximum(0.0, along) + radius2 / d) / part.count)
    near = gap2 > 0.0
    beyond = np.maximum(0.0, 1.0 - 3.0 * (width + width.T) ** 2 / np.where(near, gap2, 1.0))
    slack = 1.0 - math.sqrt(np.finfo(float).eps)
    for mi in range(km):
        filled = gap2[:, mi, None] + gap2[mi] < slack * gap2
        filled[mi] = filled[:, mi] = False
        near &= ~filled
    gap2 = np.where(near, gap2, 0.0)
    del mod_parts

    dof_m = np.maximum(0.0, counts_m - 1.0)
    contr = dof_m / (dof_m + d)
    inv_m = 1.0 / np.sqrt(vol_mod)
    walk_m = q_mod.multiply(inv_m[:, None]).multiply(inv_m).toarray()
    rt_m = np.sqrt(pi_m)
    qc_m = walk_m - np.outer(rt_m, rt_m)
    retained = np.clip(
        np.sum(qc_m * qc_m, axis=1) / np.maximum(1.0 - pi_m, np.finfo(float).eps),
        np.finfo(float).eps,
        1.0,
    )
    rel = np.exp(-log_ratio)
    m_wit = (rel[:, None] * (qc_m * qc_m)) * rel[None, :]

    q_arr = q_mod.toarray()
    ext_w = q_arr.sum(axis=1) - np.diag(q_arr)
    lap_w = np.diag(ext_w) - (q_arr - np.diag(np.diag(q_arr)))
    n_cc_m, cc_m = connected_components(q_mod, directed=False)
    evals_w, evecs_w = np.linalg.eigh(lap_w)
    inv_ev = np.zeros_like(evals_w)
    inv_ev[n_cc_m:] = np.where(evals_w[n_cc_m:] > 0.0, 1.0 / evals_w[n_cc_m:], 0.0)
    lw_pinv = (evecs_w * inv_ev) @ evecs_w.T
    dp_w = np.diag(lw_pinv)
    r_w = np.maximum(0.0, dp_w[:, None] + dp_w[None, :] - 2.0 * lw_pinv)
    if n_cc_m > 1:
        r_w = np.where(cc_m[:, None] == cc_m[None, :], r_w, np.inf)
    if mod_state is not None:
        r_w = np.where(mod_state[:, None] == mod_state[None, :], r_w, np.inf)
    m_hm = (vol_mod[:, None] * vol_mod[None, :]) / (vol_mod[:, None] + vol_mod[None, :])
    eta_w = np.where(
        np.isfinite(r_w),
        m_hm * r_w / (counts_m[:, None] + counts_m[None, :]),
        np.inf,
    )

    # Fine Q_0 per-block radial excess (eliminates Q_mod negative-excess zeroing
    # on pearson/thinning while keeping retention, witnesses, and eta on Q_mod).
    counts0 = np.asarray([part.count for part in parts], dtype=np.float64)
    factor0 = np.linalg.cholesky(within)
    white0 = np.linalg.solve(factor0, (np.sqrt(counts0)[:, None] * means).T).T
    _, s_rad0, vt_rad0 = np.linalg.svd(white0, full_matrices=len(parts) < d)
    s_rad0 = np.pad(s_rad0, (0, d - len(s_rad0)))
    dim0 = float(np.sum(1.0 / (1.0 + s_rad0**2)))
    scales_rad0 = np.hypot(1.0 / math.sqrt(len(x)), s_rad0 / math.sqrt(max(1, len(parts) - 1)))
    whitening0 = np.linalg.solve(factor0.T, vt_rad0.T / scales_rad0)
    k0 = len(parts)
    rad0 = np.zeros(k0)
    f40 = np.zeros(k0)
    for i_b, block in _blocks(x, labels, owner):
        res0 = (block - means[i_b]) @ whitening0
        r2_0 = np.einsum("ij,ij->i", res0, res0)
        rad0[i_b] += r2_0.sum()
        f40[i_b] += r2_0 @ r2_0
    rad0[counts0 <= 1] = 0.0
    f40[counts0 <= 1] = 0.0
    lr0, var0 = _whitened_concentration(parts, whitening0, rad0, f40, True)
    pr0 = rad0.sum() / len(x)
    scl0 = (rad0 + pr0) / counts0 if pr0 else np.ones(k0)
    ex0 = _exchange(quotient.indptr, quotient.indices, quotient.data, volume, scl0, dim0)
    dof0 = np.maximum(0.0, counts0 - 1.0)
    contr0 = dof0 / (dof0 + d)
    vol0 = volume.copy()
    pi0 = vol0 / vol0.sum()

    local_model = {
        "vol0": vol0,
        "pi0": pi0,
        "diff0": lr0 - ex0,
        "var0": var0,
        "dim0": dim0,
        "contr0": contr0,
        "means": means_m,
        "vol": vol_mod,
        "pi": pi_m,
        "contr": contr,
        "d": d,
        "retained": retained,
        "m_wit": m_wit,
        "offset2": offset2,
        "returned": returned,
        "gap2": gap2,
        "beyond": beyond,
        "eta_w": eta_w,
        "mod_of_cand": mod_of_cand,
        "km": km,
    }
    block = labels[owner[x.order]]
    order = np.argsort(block, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(block, minlength=len(parts)))]
    return parts, _Background(
        radius2, rank, spectrum, local_model, *factors, _scale_field(parts, radius2), (x, order, start),
    )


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
    """Return the best aligned perimeter divided by mean transported charge.

    The unit injection gives the contrast F across each voltage level. Its
    correlation squared with the original indicator is F² mass / level_mass.
    The two-way alignment (F * correlation)² discounts a spurious small
    contour, with no lower bound on either population's size. Include the
    input boundary in the same minimization; there both factors are one.
    """
    order = np.argsort(voltage, kind="stable")
    width = np.diff(voltage[order])
    flow = -np.cumsum(current[order])[:-1]
    mean_flow = _dot(flow * flow, width) / resistance
    degree = volumes[order]
    prefix = np.cumsum(degree)[:-1]
    suffix = np.cumsum(degree[::-1])[-2::-1]
    level_mass = prefix * suffix / (prefix + suffix)
    alignment = flow**4 * mass / level_mass
    area = _contour_areas(variation.indptr, variation.indices, variation.data, order)
    # Only distinct voltage levels define an indicator. A level of zero
    # contrast has infinite cost, by continuity.
    use = (width > 0) & (alignment > 0)
    best = np.min(area[use] / alignment[use], initial=cut)
    return best / mean_flow


def _mouth(w, energy, variation, own, others):
    """Geometry of one block against the others as one conductor without end.

    The current enters over the volume of the block and leaves through its
    contacts e with the others, which lie at zero. As for a pair, the jump at
    the boundary is eliminated: with C = sum(e) and L the Laplacian inside,
        (L + diag(e) - e e'/C) z = q - e/C,   C R = 1 + C (q - e/C)' z.
    """
    inside = energy[own][:, own]
    out = np.asarray(energy[own][:, others].sum(axis=1)).ravel()
    far = np.asarray(variation[own][:, others].sum(axis=1)).ravel()
    volume = np.asarray(w[own][:, own].sum(axis=1)).ravel() + np.asarray(w[own][:, others].sum(axis=1)).ravel()
    conductance, mass = float(out.sum()), float(volume.sum())
    current, boundary = volume / mass, out / conductance
    degree = np.asarray(inside.sum(axis=1)).ravel() + out
    inv, null = 1.0 / np.sqrt(degree), np.sqrt(degree / degree.sum())
    column = boundary * math.sqrt(conductance) * inv
    r = inv * (current - boundary)
    r -= null * _dot(null, r)
    direction, solution, rr, value = r.copy(), np.zeros_like(r), _dot(r, r), 0.0
    tolerance = np.finfo(float).eps * rr
    while rr > tolerance:
        product = direction - inv * (inside @ (inv * direction)) - column * _dot(column, direction)
        product -= null * _dot(null, product)
        curvature = _dot(direction, product)
        if not curvature > 0.0:
            raise ArithmeticError("The connected diffusion operator lost positive curvature.")
        step = rr / curvature
        value += conductance * step * rr
        solution += step * direction
        r -= step * product
        r -= null * _dot(null, r)
        update = _dot(r, r)
        direction = r + direction * (update / rr)
        rr = update
    voltage = solution * inv * conductance
    voltage += 1.0 - _dot(boundary, voltage)
    # Contours, from the ground up. It takes the whole current and has no end.
    order = np.argsort(voltage, kind="stable")
    width = np.diff(voltage[order])
    flow = 1.0 - np.cumsum(current[order])[:-1]
    suffix = np.cumsum(volume[order][::-1])[-2::-1]
    area = _contour_areas(*(lambda v: (v.indptr, v.indices, v.data))(variation[own][:, own].tocsr()), order)
    area = area + np.cumsum(far[order][::-1])[-2::-1]
    alignment = flow**4 * mass / suffix
    use = (width > 0) & (alignment > 0)
    best = np.min(area[use] / alignment[use], initial=far.sum())
    transported = voltage[order[0]] + _dot(flow * flow, width)
    return value, conductance, best / (transported / (1.0 + value)), mass


def _dc_bypass(links, i, j, ext_arr):
    """Exact DC Schur-complement parallel bypass factor kappa = C_DC(i, j) / Q_ij.

    Eliminating all other blocks C in the connected component of {i, j} from
    the quotient Laplacian L_Q gives the exact effective conductance
    C_DC(i, j) = Q_ij + Q_{i,C} L_{CC}^(-1) Q_{C,j}. Disconnected components
    never couple, and L_{CC} is strictly positive definite on the connected
    component of {i, j}.
    """
    c_dir = links[i].get(j, 0.0)
    if c_dir <= 0.0:
        return 1.0
    # Collect the connected component of {i, j} so disconnected regions stay isolated.
    seen = {i, j}
    stack = [i, j]
    while stack:
        u = stack.pop()
        for nb, val in links[u].items():
            if val > 0.0 and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    seen.discard(i)
    seen.discard(j)
    if not seen:
        return 1.0
    other = sorted(seen)
    m = len(other)
    pos = {u: idx for idx, u in enumerate(other)}
    l_cc = np.zeros((m, m), dtype=np.float64)
    q_ci = np.zeros(m, dtype=np.float64)
    q_cj = np.zeros(m, dtype=np.float64)
    for idx, u in enumerate(other):
        l_cc[idx, idx] = ext_arr[u]
        for nb, val in links[u].items():
            if val <= 0.0:
                continue
            if nb == i:
                q_ci[idx] = val
            elif nb == j:
                q_cj[idx] = val
            elif nb in pos:
                l_cc[idx, pos[nb]] = -val
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _LinAlgWarning)
            sol = _solve_spd(l_cc, q_cj, assume_a="pos", check_finite=False)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(l_cc, q_cj, rcond=None)[0]
    bypass = float(q_ci @ sol)
    return 1.0 + max(0.0, bypass) / c_dir


def _stretch(clock, residual, conductance, perimeter, mass):
    """Log time of the walk between two sides, relative to the same mass in one uniform strip."""
    return math.log1p(residual) - math.log(conductance) + clock - math.log(mass / 3.0) + 2.0 * math.log(perimeter)


def _pair(w, energy, variation, left, right):
    """Geometry of one adjacent pair: residual, conductance, perimeter, harmonic volume."""
    rows, n = np.concatenate((left, right)), len(left)
    volume = np.asarray(w[rows][:, rows].sum(axis=1)).ravel()
    area = variation[rows][:, rows]
    va, vb = volume[:n].sum(), volume[n:].sum()
    mass = va * vb / (va + vb)
    current = volume.copy()
    current[:n] /= va
    current[n:] /= -vb
    voltage, residual, conductance = _voltage(energy[rows][:, rows], current, n)
    return residual, conductance, _interface(area, voltage, current, volume, mass, 1.0 + residual, area[:n, n:].sum()), mass


def _frontier(links, volume, inside=None):
    """The maximum-contact spanning forest of some blocks in decreasing score order (Kruskal)."""
    parent = list(range(len(links)))

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    edges = [
        (-cut / math.sqrt(volume[i] + volume[j]), i, j)
        for i, row in enumerate(links) for j, cut in row.items()
        if i < j and (inside is None or (i in inside and j in inside))
    ]
    for _, i, j in sorted(edges):
        a, b = root(i), root(j)
        if a != b:
            parent[a] = b
            yield i, j


def _dest_share(q_ij, ext_i, ext_j):
    """Conditional probability 2 Q_ij / (ext_i + ext_j) that a leaving step traverses (i, j)."""
    if q_ij <= 0.0:
        return 1.0
    other = max(0.0, ext_i - q_ij) + max(0.0, ext_j - q_ij)
    return 1.0 / (1.0 + other / (2.0 * q_ij))


def coarsen(x, eigenvalues, owner, z, w, energy, variation, clock, state=None, pilot=None):
    """Merge the strongest contact without an interface until every contact shows one."""
    group = _groups(z)
    k = len(group)
    quotient = contract(w, z)
    volume = np.asarray(quotient.sum(axis=1)).ravel()
    links = [dict() for _ in group]
    for i, j, value in zip(*_edges(quotient)):
        if i != j:
            links[i][j] = value
    if not any(links):
        return z, 0, []

    use_pilot = pilot is not None and int(pilot.max()) + 1 < k
    if use_pilot:
        d = len(eigenvalues)
        parts = [None] * k
        for i_b, block in _blocks(x, z, owner):
            mean = block.mean(axis=0)
            delta = block - mean
            radius2 = np.einsum("ij,ij->i", delta, delta)
            radial = delta.T @ (radius2 - radius2.mean())
            if len(block) < d:
                factor = delta if len(block) > 1 else np.empty((0, d), dtype=np.float64)
                part = _Moments(len(block), mean, None, radial=radial, factor=factor)
            else:
                part = _Moments(len(block), mean, delta.T @ delta, radial=radial)
            parts[i_b] = part if parts[i_b] is None else parts[i_b].join(part)
        for i_b, part in enumerate(parts):
            part.members = (i_b,)
        part_of = z[owner[x.order]]
        order_fine = np.argsort(part_of, kind="stable")
        start_fine = np.r_[0, np.cumsum(np.bincount(part_of, minlength=k))]
        init_counts = np.array([part.count for part in parts], dtype=np.float64)
        q0 = contract(w, pilot)
        vol0 = np.asarray(q0.sum(axis=1)).ravel()
        parts0, bg0 = _background(x, eigenvalues, pilot, owner, q0, vol0, w, state=state)
        fine_to_pilot = np.zeros(k, dtype=np.int32)
        fine_to_pilot[z] = pilot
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
            (x, order_fine, start_fine),
            pilot_map=(fine_to_pilot, init_counts, inv_root_c0),
        )
    else:
        fine_to_pilot = None
        parts, background = _background(x, eigenvalues, z, owner, quotient, volume, w, state=state)

    log_clock = math.log(clock)
    generation, node, merges = list(range(k)), list(range(k)), []
    tested, faces = {}, {}

    def contact(i, j):
        key = generation[i], generation[j]
        if key not in tested:
            geometry = _pair(w, energy, variation, group[i], group[j])
            tested[key] = background.contact(parts[i], parts[j], _stretch(log_clock, *geometry), geometry[0])
        return tested[key]

    def closed(asked, home, overlap, reach_arr, total):
        """Which of some blocks show an interface against all others in the same home."""
        out = set()
        for i in asked:
            others = [j for j in range(k) if j != i and home[j] == home[i]]
            if not others:
                out.add(i)
                continue
            rest_members = frozenset(b for j in others for b in parts[j].members)
            key = generation[i], rest_members
            if key not in faces:
                rest_sites = np.concatenate([group[j] for j in others])
                faces[key] = _pair(w, energy, variation, group[i], rest_sites)
            f = faces[key]
            b = _stretch(log_clock, *f)
            m0 = max(b + overlap[i], min(b, 0.0) + reach_arr[i])
            lv = total[i] / volume[i] / (1.0 + f[0]) if total[i] > 0.0 else 0.0
            ml = math.log(lv * math.pi**2 / 3.0) if lv > 0.0 else -math.inf
            if float(np.logaddexp(m0, ml)) < 0.0:
                out.add(i)
        return out

    def run_phase(same_pilot_only):
        apply_dest = not same_pilot_only

        def active_links():
            if not same_pilot_only:
                return links
            return [
                {j: c for j, c in row.items() if fine_to_pilot[j] == fine_to_pilot[i]}
                for i, row in enumerate(links)
            ]

        def shared():
            inside = {i for i in range(k) if parts[i] is not None}
            while True:
                cur_l = active_links()
                among = [{j: c for j, c in row.items() if j in inside} if i in inside else {} for i, row in enumerate(cur_l)]
                total = np.array([sum(row.values()) for row in among])
                overlap, reach_arr, home, wide = np.full(k, -math.inf), np.full(k, -math.inf), np.full(k, -1), []
                for i in inside:
                    home[i] = i
                for t, (i, j) in enumerate(_frontier(cur_l, volume, inside)):
                    home[home == home[j]] = home[i]
                    here = contact(i, j)
                    direct = among[i][j]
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
                            eff_ratio = _dc_bypass(among, i, j, total)
                            eff_q = max(direct, direct * eff_ratio)
                            w_real = math.log(eff_q / direct)
                            df_real = _dest_share(eff_q, total[i], total[j]) if apply_dest else 1.0
                            margin = here.margin(leaving, w_real, df_real)
                    if margin >= 0.0:
                        wide.append((margin, -t, i, j))
                if not wide:
                    return None
                first = sorted({idx for _, _, a, b in wide for idx in (a, b)})
                out = closed(first, home, overlap, reach_arr, total) or closed(sorted(inside - set(first)), home, overlap, reach_arr, total)
                if not out:
                    margin, _, i, j = max(wide)
                    return i, j, margin
                inside -= out

        while True:
            cur_l = active_links()
            forest = list(_frontier(cur_l, volume))
            if not forest:
                break
            row_sums = [sum(row.values()) for row in cur_l]
            for i, j in forest:
                here = contact(i, j)
                df = _dest_share(cur_l[i][j], row_sums[i], row_sums[j]) if apply_dest else 1.0
                margin = here.margin(cur_l[i][j] / min(volume[i], volume[j]), 0.0, df)
                if margin >= 0.0:
                    break
            else:
                found = None
                soon = {}
                for pair in forest:
                    for i in pair:
                        if i not in soon:
                            sh = sum(cur_l[i].values()) / volume[i]
                            if sh * math.pi**2 / 3.0 >= 1.0:
                                soon[i] = sh
                if soon:
                    scores_l = {}
                    for i, sh in soon.items():
                        others = [
                            j for j in range(k)
                            if j != i and parts[j] is not None and (not same_pilot_only or fine_to_pilot[j] == fine_to_pilot[i])
                        ]
                        if not others:
                            continue
                        rest_members = frozenset(b for j in others for b in parts[j].members)
                        key = generation[i], rest_members
                        if key not in faces:
                            rest_sites = np.concatenate([group[j] for j in others])
                            faces[key] = _pair(w, energy, variation, group[i], rest_sites)
                        lv = sh / (1.0 + faces[key][0])
                        if lv > 0.0:
                            scores_l[i] = math.log(lv * math.pi**2 / 3.0)
                    best_m, best_t = -math.inf, None
                    for t, (i, j) in enumerate(forest):
                        if i in scores_l and j in scores_l:
                            m_l = min(scores_l[i], scores_l[j])
                            if m_l > best_m or (m_l == best_m and best_t is not None and t < best_t):
                                best_m, best_t = m_l, t
                    if best_m >= 0.0 and best_t is not None:
                        found = (*forest[best_t], best_m)
                if found is None:
                    found = shared()
                if found is None:
                    break
                i, j, margin = found
            merges.append((node[i], node[j], 0.0 if margin == 0.0 else margin))
            node[i] = k + len(merges) - 1
            generation[i] = k + len(merges)
            group[i] = np.concatenate((group[i], group[j]))
            group[j] = None
            parts[i] = parts[i].join(parts[j])
            parts[j] = None
            volume[i] += volume[j]
            links[i].pop(j, None)
            links[j].pop(i, None)
            for t, weight in links[j].items():
                del links[t][j]
                links[i][t] = links[t][i] = links[i].get(t, 0.0) + weight
            links[j].clear()

    if use_pilot:
        run_phase(same_pilot_only=True)
    run_phase(same_pilot_only=False)

    result = np.empty_like(z)
    for label, rows in enumerate(r for r in group if r is not None):
        result[rows] = label
    return result, len(tested), merges


def _edges(quotient):
    terms = quotient.tocoo()
    return terms.row, terms.col, terms.data
