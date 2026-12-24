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
from numba import njit
from scipy.special import gammaln

from ._knn import (
    _count_shells_impl,
    _fill_shells_impl,
    compute_knn,
    compute_knn_dual,
    wilkinson_tol,
)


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


def _blocks_to_population(n, mesh):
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


def _population(idx, pilot):
    n = len(idx)
    use = np.arange(idx.shape[1])[None, :] < pilot[:, None]
    ptr = np.r_[0, np.cumsum(pilot)]
    directed = sp.csr_matrix((np.ones(ptr[-1], np.int8), idx[use], ptr), shape=(n, n))
    mesh = directed.maximum(directed.T).tocsr()
    mesh.sort_indices()
    return _blocks_to_population(n, mesh)


def _population_shells(idx, pilot, sites, dk, tol, tied_mask, spread=None):
    """Exact closed tie-shell pilot union, scanning only rows with cutoff ties."""
    n = len(sites)
    tied_rows = np.flatnonzero(tied_mask)
    nt = len(tied_rows)
    if nt == 0:
        return _population(idx, pilot)
    sites_c = np.ascontiguousarray(sites, dtype=np.float64)
    q_sites = sites_c if nt == n else np.ascontiguousarray(sites_c[tied_rows], dtype=np.float64)
    q_dk = np.ascontiguousarray(dk[tied_rows], dtype=np.float64)
    q_tol = np.ascontiguousarray(tol[tied_rows], dtype=np.float64)
    q_sp = None if spread is None else np.ascontiguousarray(spread[tied_rows], dtype=np.float64)
    blocks, sp_blocks, has_sp, q_sp_arr, ex_arr, ic_t, bc_t, jobs, step = _count_shells_impl(
        sites_c, q_sites, q_dk, q_tol, tied_rows, ref_spread=spread, query_spread=q_sp
    )
    # Any simple graph on n >= 2 vertices with at least two universal vertices
    # (adjacent to all n - 1 other vertices) is 2-vertex-connected.
    deg = pilot.copy()
    deg[tied_rows] = ic_t + bc_t
    if n >= 2 and int(np.count_nonzero(deg >= n - 1)) >= 2:
        return np.full(n, n, np.int64), np.zeros(n, np.int64)
    ip_t, ids_t, _, _ = _fill_shells_impl(
        blocks, sp_blocks, has_sp, n, q_sites, q_sp_arr, q_dk, q_tol, ex_arr, ic_t, bc_t, jobs, step
    )
    if nt == n:
        directed = sp.csr_matrix((np.ones(len(ids_t), np.int8), ids_t, ip_t), shape=(n, n))
    else:
        pilot_u = np.where(tied_mask, 0, pilot)
        use_u = np.arange(idx.shape[1])[None, :] < pilot_u[:, None]
        r_u = np.repeat(np.arange(n, dtype=np.int32), pilot_u)
        c_u = idx[use_u]
        r_t = np.repeat(tied_rows.astype(np.int32), np.diff(ip_t))
        r_all = np.concatenate((r_u, r_t))
        c_all = np.concatenate((c_u, ids_t))
        directed = sp.csr_matrix((np.ones(len(r_all), np.int8), (r_all, c_all)), shape=(n, n))
    mesh = directed.maximum(directed.T).tocsr()
    mesh.sort_indices()
    return _blocks_to_population(n, mesh)


def _balance(idx, dist, dimension, sites=None, spread=None):
    n, k_avail = idx.shape
    rows = np.arange(n)
    d2 = dist * dist
    count = np.full(n, n, np.int64)
    pilot = _pilot(count)
    while True:
        tied_mask = None
        if sites is not None:
            dk_p = d2[rows, pilot - 1]
            tol_p = wilkinson_tol(sites, dk_p)
            has_next = pilot < k_avail
            if np.any(has_next):
                tied_mask = np.zeros(n, dtype=bool)
                r_chk = rows[has_next]
                p_chk = pilot[has_next]
                # Match _count_shell_chunk's rounded upper bound (dk + tol) plus
                # 2 ULP for sqrt/square round-trips so partial and full scans agree.
                hi_chk = dk_p[has_next] + tol_p[has_next]
                tied_mask[has_next] = d2[r_chk, p_chk] <= hi_chk + 2.0 * np.spacing(hi_chk)
                if not np.any(tied_mask):
                    tied_mask = None
        if tied_mask is not None:
            count, state = _population_shells(idx, pilot, sites, dk_p, tol_p, tied_mask, spread=spread)
        else:
            count, state = _population(idx, pilot)
        updated = _pilot(count)
        if np.array_equal(updated, pilot):
            break
        pilot = updated
    # Average log radius ratios within a support state. A zero interior
    # radius below a positive pilot radius has infinite log ratio; equal
    # zero radii are tied. A one-neighbor pilot is exhaustive.
    ambient = 1.0 / dimension
    mask = np.arange(k_avail)[None, :] < pilot[:, None] - 1
    outer = dist[rows, pilot - 1, None]
    active = mask & (outer > 0)
    if sites is not None:
        dk_f = d2[rows, pilot - 1]
        tol_f = wilkinson_tol(sites, dk_f)
        active = active & ((dk_f[:, None] - d2) > tol_f[:, None])
    with np.errstate(divide="ignore", over="ignore"):
        ratio = np.divide(outer, dist, out=np.ones_like(dist), where=active)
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
    pilot_probe = min(n - 1, pilot + 1)
    # Allocation estimate only. A wider supported width is always honored.
    capacity = min(n - 1, max(math.ceil(pilot * math.sqrt(pilot)), pilot_probe))
    # Query interpolation is a different task. Keep the original pooled
    # reference width, Euclidean distances and serialization contract exactly
    # so query distances (measured without within-site spread) match frozen radii.
    if spread is None:
        idx, dist = compute_knn(sites, capacity, device, spread=None)
        width, population, inverse, state = _balance(
            idx[:, :pilot_probe], dist[:, :pilot_probe], dimension, sites=sites, spread=None
        )
        graph_width = math.ceil(width.max())
        probe_width = min(n - 1, graph_width + 1)
        prediction = math.ceil(shell_width(dist, pilot, dimension)[0])
        needed = max(prediction, probe_width)
        if needed > capacity:
            idx, dist = compute_knn(sites, needed, device, spread=None)
        frozen = dist[:, :prediction].copy()
    else:
        (idx, dist), (_, raw_dist) = compute_knn_dual(sites, capacity, device, spread=spread)
        width, population, inverse, state = _balance(
            idx[:, :pilot_probe], dist[:, :pilot_probe], dimension, sites=sites, spread=spread
        )
        graph_width = math.ceil(width.max())
        probe_width = min(n - 1, graph_width + 1)
        if probe_width > capacity:
            idx, dist = compute_knn(sites, probe_width, device, spread=spread)
        prediction = math.ceil(shell_width(raw_dist, pilot, dimension)[0])
        if prediction > capacity:
            _, raw_dist = compute_knn(sites, prediction, device, spread=None)
        frozen = raw_dist[:, :prediction].copy()
    return (np.ascontiguousarray(idx[:, :probe_width]), dist[:, :probe_width],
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
