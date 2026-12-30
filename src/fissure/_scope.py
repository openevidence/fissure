"""Estimate contact support without sending pilot mass through a single site.

For vertex i, let m_i be the size of the largest vertex-biconnected
block containing i in the union of the directed pilot lists. Each pilot
has length min(m_i - 1, ceil(2 log m_i)), as in a single homogeneous
support. Adding an edge can only enlarge the maximum block, never shrink
it. Iterating the population map from the whole table therefore yields
its greatest fixed point on a finite lattice. An isolated edge counts as
a block of two. This is a pilot statistic: no contact is subsequently
removed because its endpoints have different support states.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from ._jit import njit
from scipy.special import gammaln

from ._knn import compute_knn, compute_knn_dual


def _pilot(n):
    return np.minimum(n - 1, np.ceil(2.0 * np.log(n)).astype(np.int64))


@njit(cache=True, nogil=True)
def _blocks(ip, indices):
    """Nonrecursive depth-first search with a stack of open edges."""
    n = len(ip) - 1
    m = len(indices) // 2
    next_edge = ip[:-1].copy()
    discovery = np.full(n, -1, np.int64)
    low = np.empty(n, np.int64)
    parent = np.full(n, -1, np.int64)
    left = np.empty(m, np.int64)
    right = np.empty(m, np.int64)
    # Block-cut forest: each new block contributes at least one vertex
    # not in any earlier block. At most one repeated site per tree link.
    nodes = np.empty(2 * n, np.int64)
    start = np.zeros(n + 1, np.int64)
    seen = np.full(n, -1, np.int64)
    written = top = step = block = 0
    for root in range(n):
        if discovery[root] >= 0:
            continue
        i = root
        discovery[i] = low[i] = step
        step += 1
        while i >= 0:
            if next_edge[i] < ip[i + 1]:
                j = indices[next_edge[i]]
                next_edge[i] += 1
                if j == parent[i] or discovery[j] >= discovery[i]:
                    continue
                left[top], right[top] = i, j
                top += 1
                if discovery[j] < 0:
                    parent[j] = i
                    i = j
                    discovery[i] = low[i] = step
                    step += 1
                else:
                    low[i] = min(low[i], discovery[j])
                continue
            a = parent[i]
            if a >= 0:
                low[a] = min(low[a], low[i])
                if low[i] >= discovery[a]:
                    while top:
                        top -= 1
                        u, v = left[top], right[top]
                        for vertex in (u, v):
                            if seen[vertex] != block:
                                seen[vertex] = block
                                nodes[written] = vertex
                                written += 1
                        if u == a and v == i:
                            break
                    block += 1
                    start[block] = written
            i = a
    return nodes[:written], start[:block + 1]


def _population(idx, pilot):
    n = len(idx)
    use = np.arange(idx.shape[1])[None, :] < pilot[:, None]
    ptr = np.r_[0, np.cumsum(pilot)]
    directed = sp.csr_matrix((np.ones(ptr[-1], np.int8), idx[use], ptr), shape=(n, n))
    mesh = directed.maximum(directed.T).tocsr()
    mesh.sort_indices()
    rows, start = _blocks(mesh.indptr, mesh.indices)
    sizes = np.diff(start)
    occurrences = np.repeat(sizes, sizes)
    population = np.zeros(n, np.int64)
    np.maximum.at(population, rows, occurrences)
    # Equal state iff the entire set of maximizing blocks is equal. Two
    # different blocks can intersect in only one point, so no two rows
    # can share a state consisting of two or more blocks.
    apex = occurrences == population[rows]
    points = rows[apex]
    choices = np.repeat(np.arange(len(sizes)), sizes)[apex]
    tied = np.flatnonzero(np.bincount(points, minlength=n) > 1)
    label = np.zeros(n, np.int64)
    label[points] = choices
    label[tied] = len(sizes) + np.arange(len(tied))
    return population, np.unique(label, return_inverse=True)[1]


def _balance(idx, dist, dimension):
    n = len(idx)
    count = np.full(n, n, np.int64)
    pilot = _pilot(count)
    while True:
        count, state = _population(idx, pilot)
        updated = _pilot(count)
        if np.array_equal(updated, pilot):
            break
        pilot = updated
    # Average log radius ratios within a support state. A zero interior
    # radius below a positive pilot radius has infinite log ratio; equal
    # zero radii are tied. A one-neighbor pilot is exhaustive.
    i = np.arange(n)
    ambient = 1.0 / dimension
    mask = np.arange(idx.shape[1])[None, :] < pilot[:, None] - 1
    outer = dist[i, pilot - 1, None]
    with np.errstate(divide="ignore", over="ignore"):
        ratio = np.divide(outer, dist, out=np.ones_like(dist), where=mask & (outer > 0))
    log_sum = np.log(ratio).sum(axis=1)
    dilation = np.divide(log_sum, pilot - 1, out=np.full(n, ambient), where=pilot > 1)
    mean = np.bincount(state, weights=dilation) / np.bincount(state)
    inverse = np.clip(mean, ambient, 1.0)[state]
    observed = pilot / (count - 1.0)
    inverse = observed * ambient + (1.0 - observed) * inverse
    mass = 2.0 * np.log(count)
    width = mass * (count / mass) ** (inverse / (1.0 + inverse))
    return np.minimum(count - 1, width), count, inverse, state


def contacts(sites, device, dimension, shell_width, spread=None):
    """Retrieve exact prefixes for both graph contact and frozen prediction."""
    n = len(sites)
    pilot = int(_pilot(n))
    # Allocation estimate only. A wider supported width is always honored.
    capacity = min(n - 1, math.ceil(pilot * math.sqrt(pilot)))
    # Query interpolation is a different task. Keep the original pooled
    # reference width, Euclidean distances and serialization contract exactly
    # so query distances (measured without within-site spread) match frozen radii.
    if spread is None:
        idx, dist = compute_knn(sites, capacity, device, spread=None)
        prediction = math.ceil(shell_width(dist, pilot, dimension)[0])
        raw_dist = dist
        if prediction > capacity:
            _, raw_dist = compute_knn(sites, prediction, device, spread=None)
        frozen = raw_dist[:, :prediction].copy()
        clock_tau = _projected_clock_py(idx, dist, pilot)
        if clock_tau is not None:
            idx, dist = _knn_with_clock_py(sites, capacity, None, clock_tau)
        width, population, inverse, state = _balance(idx[:, :pilot], dist[:, :pilot], dimension)
        graph_width = math.ceil(width.max())
        probe = min(n - 1, graph_width + 1)
        if probe > capacity:
            if clock_tau is not None:
                idx, dist = _knn_with_clock_py(sites, probe, None, clock_tau)
            else:
                idx, dist = compute_knn(sites, probe, device, spread=None)
    else:
        (idx, dist), (_, raw_dist) = compute_knn_dual(sites, capacity, device, spread=spread)
        prediction = math.ceil(shell_width(raw_dist, pilot, dimension)[0])
        if prediction > capacity:
            _, raw_dist = compute_knn(sites, prediction, device, spread=None)
        frozen = raw_dist[:, :prediction].copy()
        clock_tau = _projected_clock_py(idx, dist, pilot)
        if clock_tau is not None:
            idx, dist = _knn_with_clock_py(sites, capacity, spread, clock_tau)
        width, population, inverse, state = _balance(idx[:, :pilot], dist[:, :pilot], dimension)
        graph_width = math.ceil(width.max())
        probe = min(n - 1, graph_width + 1)
        if probe > capacity:
            if clock_tau is not None:
                idx, dist = _knn_with_clock_py(sites, probe, spread, clock_tau)
            else:
                idx, dist = compute_knn(sites, probe, device, spread=spread)
    return (np.ascontiguousarray(idx[:, :probe]), dist[:, :probe],
            width, population, inverse, state, frozen)


def resolution(sites, count, first, radius2, width, population, inverse, state):
    """RMS error of one step measured against a midpoint within its state.

    If delta is that step, the squared distance difference is the change
    of squared radius minus twice the projection of the midpoint on delta.
    The midpoint covariance is half the empirical covariance. Conditional
    on a power-law ball the expected first squared radius is the fraction
    Gamma(1+2/d) Gamma(m) / Gamma(m+2/d) of the population squared radius.
    The extrapolation only concerns the unobserved part of the support.
    """
    caps = np.empty(len(sites))
    eta = 2.0 * inverse
    gain = np.exp(gammaln(population + eta) - gammaln(population) - gammaln(1.0 + eta))
    f = width / (population - 1.0)
    order = np.argsort(state, kind="stable")
    for rows in np.split(order, np.cumsum(np.bincount(state))[:-1]):
        p = count[rows] / count[rows].sum()
        original = sites[rows]
        center = p @ original
        x = original - center
        other = sites[first[rows]] - center
        delta = x - other
        change = np.einsum("ij,ij->i", x + other, delta)
        unseen = p * (1.0 - f[rows]) * gain[rows]
        if x.shape[1] <= len(x):
            covariance = (x.T * p) @ x
            steps = (delta.T * unseen) @ delta
            cross = np.sum(covariance * steps)
        else:
            dots = x @ delta.T
            cross = p @ ((dots * dots) @ unseen)
        direct = (p * f[rows]) @ (radius2[rows] ** 2)
        caps[rows] = np.sqrt(direct + max(0.0, unseen @ (change ** 2) + 2.0 * cross))
    return caps


def resolution_shell(sites, count, indptr, indices, d2_vals, radius2, tol, width, population, inverse, state):
    """Zero-hash vectorized uniform first-shell expectation of resolution cap (exact O(nnz_0 * d))."""
    n, d = sites.shape
    caps = np.empty(n)
    eta = 2.0 * inverse
    gain = np.exp(gammaln(population + eta) - gammaln(population) - gammaln(1.0 + eta))
    f = width / (population - 1.0)
    # Build row-normalized CSR A0 of tied nearest neighbours (d2 <= radius2 + tol) once!
    hi0 = radius2 + tol
    row_of_edge = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    keep = d2_vals <= hi0[row_of_edge]
    a0_rows = row_of_edge[keep]
    a0_cols = indices[keep]
    deg0 = np.bincount(a0_rows, minlength=n)
    # Guarantee every row has >= 1 nearest neighbour (fallback to first CSR entry if numerical edge)
    miss_r = np.flatnonzero(deg0 == 0)
    if len(miss_r):
        a0_rows = np.concatenate((a0_rows, miss_r))
        a0_cols = np.concatenate((a0_cols, indices[indptr[miss_r]]))
        deg0 = np.bincount(a0_rows, minlength=n)
    A0 = sp.csr_matrix((1.0 / deg0[a0_rows], (a0_rows, a0_cols)), shape=(n, n))
    # Precompute uniform mean of first-shell neighbours for every site (O(nnz_0 * d))
    full_mask = (deg0 == n - 1)
    if full_mask.all():
        mean_nbr_all = (sites.sum(axis=0, keepdims=True) - sites) / max(1, n - 1)
    else:
        mean_nbr_all = A0 @ sites
    order = np.argsort(state, kind="stable")
    for rows in np.split(order, np.cumsum(np.bincount(state))[:-1]):
        p = count[rows] / count[rows].sum()
        original = sites[rows]
        center = p @ original
        x = original - center
        unseen = p * (1.0 - f[rows]) * gain[rows]
        # Exact E_j[(||x_i||^2 - ||x_j||^2)^2] using 1D scalar moments of r2_j = ||sites[j] - center||^2!
        # Note: A0 may reference sites in the same state (or rare boundary); compute r2 on all sites lazily only for needed cols!
        A0_sub = A0[rows]
        used_cols = np.unique(A0_sub.indices)
        r2_all = np.zeros(n, dtype=np.float64)
        x_used = sites[used_cols] - center
        r2_all[used_cols] = np.einsum("ij,ij->i", x_used, x_used)
        r2_i = np.einsum("ij,ij->i", x, x)
        m1_r2 = A0_sub @ r2_all
        m2_r2 = A0_sub @ (r2_all * r2_all)
        change2_mean = r2_i * r2_i - 2.0 * r2_i * m1_r2 + m2_r2
        # Exact cross = sum_i unseen[i] * E_j[(x_i - x_j)^T Cov (x_i - x_j)]
        #             = sum_i unseen[i] * (q_i - 2 (Cov x_i) . (mu_nbr_i - center) + E_j[q_j])!
        mu_nbr = mean_nbr_all[rows] - center
        if d <= len(x):
            cov = (x.T * p) @ x
            Cx = x @ cov
            q_i = np.einsum("ij,ij->i", x, Cx)
            q_all = np.zeros(n, dtype=np.float64)
            q_all[used_cols] = np.einsum("ij,ij->i", x_used, x_used @ cov)
            cross = float(unseen @ (q_i - 2.0 * np.einsum("ij,ij->i", Cx, mu_nbr) + (A0_sub @ q_all)))
        else:
            # Cov = X^T diag(p) X -> for any vector v, v^T Cov v = ||sqrt(p) (X v)||^2!
            # Avoid O(d^2) by projecting via X: Cx_row = (x @ x.T) * p @ x!
            # For u in used_cols: q_all[u] = sum_k p_k (x_k . x_u)^2!
            G_xx = x @ x.T
            q_i = (G_xx * G_xx) @ p
            G_xm = x @ mu_nbr.T
            term_mid = np.einsum("ij,ij,i->j", G_xx, G_xm, p)
            # q_all[used_cols] via chunked matmul to stay O(n * len(rows)) memory
            G_xu = x @ x_used.T
            q_all = np.zeros(n, dtype=np.float64)
            q_all[used_cols] = (G_xu * G_xu).T @ p
            cross = float(unseen @ (q_i - 2.0 * term_mid + (A0_sub @ q_all)))
        direct = (p * f[rows]) @ (radius2[rows] ** 2)
        caps[rows] = np.sqrt(direct + max(0.0, float(unseen @ change2_mean) + 2.0 * cross))
    return caps


def _log_span_py(small, large):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        span = np.log1p((large - small) / small)
        span = np.where(np.isposinf(span), np.log(large) - np.log(small), span)
    return np.where(small == large, 0.0, span)


def _interval_weights_py(lower, upper):
    n = len(upper)
    weights = np.zeros(max(0, n - 1), dtype=np.float64)
    if n < 4:
        return weights, 1.0
    gaps = np.flatnonzero(upper[:-1] < lower[1:]) + 1
    if not len(gaps):
        return weights, 1.0
    span = _log_span_py(upper[gaps - 1], lower[gaps])
    pending = [(0, n, 1.0)]
    unresolved = 1.0
    while pending:
        a, b, parent = pending.pop()
        first, last = np.searchsorted(gaps, (a + 2, b - 1))
        if first >= last:
            continue
        j = gaps[first:last]
        length = span[first:last]
        left = _log_span_py(lower[a], upper[j - 1])
        right = _log_span_py(lower[j], upper[b - 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.where(left == 0.0, np.where(length > 0.0, np.inf, 0.0), np.where(np.isinf(left), 0.0, (j - a - 1) * np.log1p(length / left)))
            hi = np.where(right == 0.0, np.where(length > 0.0, np.inf, 0.0), np.where(np.isinf(right), 0.0, (b - j - 1) * np.log1p(length / right)))
        evidence = np.minimum(lo, hi)
        at = int(np.argmax(evidence))
        best = float(evidence[at])
        if best <= 0.0:
            continue
        tail = math.exp(-best)
        log_cdf = math.log1p(-tail) if tail <= 0.5 else math.log(-math.expm1(-best))
        log_chance = (b - a - 3) * log_cdf
        if a == 0 and b == n:
            unresolved = -math.expm1(log_chance)
        chance = parent * math.exp(log_chance)
        if chance > 0.0:
            cut = int(j[at])
            weights[cut - 1] = chance
            pending.extend(((a, cut, chance), (cut, b, chance)))
    return weights, unresolved


def _project_interval_py(s2, weights):
    m = len(s2)
    vals = np.zeros(m, dtype=np.float64)
    levels = sorted(set([1.0] + [float(w) for w in weights if w > 0.0]))
    prev = 0.0
    for u in levels:
        du = u - prev
        if du > 0.0:
            bnds = np.r_[0, np.flatnonzero(weights >= u) + 1]
            cnts = np.diff(np.r_[bnds, m])
            vals += du * np.repeat(np.add.reduceat(s2, bnds) / cnts, cnts)
        prev = u
    return vals


def _projected_clock_py(idx, radii, pilot):
    """Pure-Python mirror of csrc/clock.hpp::projected_clock() using exact interval order statistics."""
    n = len(idx)
    tau = np.zeros(n, dtype=np.float64)
    if n < 4 or pilot < 1:
        return None
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in idx[i, :pilot]:
            a, b = find(i), find(int(j))
            if a != b:
                parent[b] = a
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    active = False
    for members in comps.values():
        m = len(members)
        if m < 4:
            continue
        mem = np.asarray(members, dtype=np.int64)
        r_hi = radii[mem, pilot - 1].astype(np.float64, copy=False)
        order = np.argsort(r_hi, kind="stable")
        s_hi = r_hi[order]
        s_lo = np.sort(radii[mem, 0].astype(np.float64, copy=False))
        w, _ = _interval_weights_py(s_lo, s_hi)
        if not np.any(w > 0.0):
            continue
        vals = _project_interval_py(s_hi * s_hi, w)
        shifted = vals - vals[0]
        tau[mem[order]] = shifted
        if np.any(shifted != 0.0):
            active = True
    return tau if active else None
def _knn_with_clock_py(sites, k, spread, tau):
    """Exact pairwise d2 + spread + |tau_i - tau_j| top-k ranking (Pure-Python mirror)."""
    x = np.asarray(sites, dtype=np.float64)
    n = len(x)
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    norms = np.einsum("ij,ij->i", x, x)
    sp = None if spread is None else np.asarray(spread, dtype=np.float64)
    for i in range(n):
        d2 = norms + norms[i] - 2.0 * (x @ x[i])
        np.maximum(d2, 0.0, out=d2)
        if sp is not None:
            d2 = d2 + sp[i] + sp
        d2 = d2 + np.abs(tau[i] - tau)
        d2[i] = np.inf
        part = np.argpartition(d2, k)[:k]
        ord_p = part[np.lexsort((part, d2[part]))]
        idx[i] = ord_p
        dist[i] = np.sqrt(d2[ord_p])
    return idx, dist
