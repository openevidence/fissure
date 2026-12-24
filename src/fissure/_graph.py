"""Canonical empirical support, neighbourhood measure, and diffusion geometry."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import get_num_threads, njit

from ._knn import tie_shells, wilkinson_tol
from ._scope import contacts, resolution, resolution_shell


def _width(dist, pilot, dimension):
    """Balance relative sampling error k0/k with first-order boundary bias.

    Conditional on a uniform ball, mean log(R/r) estimates 1/d. Restrict d
    to [1, affine rank]. Estimate the local dilation beyond ambient using
    the fraction of the support not already covered by this pilot: an
    exhaustive neighbourhood observes the whole affine cloud, not a local
    tangent. This also defines the two-site graph, where no interior radius
    exists. The real-valued target is rounded up only for storage.
    """
    n = len(dist)
    inside = dist[:, :pilot - 1]
    ambient = 1.0 / dimension
    local = np.log(dist[:, pilot - 1:pilot] / inside).mean() if inside.size else ambient
    local = np.clip(local, ambient, 1.0)
    covered = pilot / (n - 1)
    inverse = covered * ambient + (1.0 - covered) * local
    pilot_mass = 2.0 * math.log(n)
    k = pilot_mass * (n / pilot_mass) ** (inverse / (1.0 + inverse))
    return min(n - 1, k), inverse


@njit(cache=True, nogil=True)
def _shared_block(idx, kernel, values, start, stop):
    """Dot products of the overlapping closed, directed neighbourhoods.

    Only materialize entries on the kNN union. A dense Gram matrix would
    cost n² memory. The mark vector is reset after every row.
    """
    n, k = idx.shape
    mark = np.zeros(n)
    for i in range(start, stop):
        mark[i] = 1.0
        for t in range(k):
            mark[idx[i, t]] = kernel[i, t]
        for t in range(k):
            j = idx[i, t]
            value = mark[j]
            for h in range(k):
                value += kernel[j, h] * mark[idx[j, h]]
            values[i, t] = value
        mark[i] = 0.0
        for t in range(k):
            mark[idx[i, t]] = 0.0



@njit(cache=True, nogil=True)
def _shared_shell_block(ip, ids, H_val, is_bnd, ic, corr, row_sum, out_D, start, stop):
    """Compute exact shared-neighbour overlap D_ij = sum_{h != i,j} H_ih^{wor(i,j)} H_jh on CSR support."""
    n = len(ip) - 1
    mark = np.zeros(n)
    mark_wor = np.zeros(n)
    for i in range(start, stop):
        p0, p1 = ip[i], ip[i + 1]
        deg = p1 - p0
        ci = corr[i]
        # Exact O(1)-per-edge identity when all other n-1 sites lie on i's uniform boundary shell:
        # H_ih^{wor} = hi_w for all h != i, j (and 0 at h == i, j).
        if ic[i] == 0 and deg == n - 1 and deg > 0:
            hi_w = H_val[p0] * ci
            for p in range(p0, p1):
                j = ids[p]
                q0, q1 = ip[j], ip[j + 1]
                hji = 0.0
                if ic[j] == 0 and q1 - q0 == n - 1:
                    hji = H_val[q0]
                else:
                    lo, hi_b = q0, q1 - 1
                    while lo <= hi_b:
                        mid = (lo + hi_b) >> 1
                        v = ids[mid]
                        if v == i:
                            hji = H_val[mid]
                            break
                        if v < i:
                            lo = mid + 1
                        else:
                            hi_b = mid - 1
                # sum_{h != i, j} H_jh * hi_w = hi_w * (row_sum[j] - H[j, i])
                out_D[p] = hi_w * (row_sum[j] - hji)
            continue
        # Mark ONLY h != i (leave mark[i] == 0 so h == i is excluded from D_ij!)
        for p in range(p0, p1):
            j = ids[p]
            hv = H_val[p]
            mark[j] = hv
            mark_wor[j] = hv * ci if is_bnd[p] else hv
        for p in range(p0, p1):
            j = ids[p]
            q0, q1 = ip[j], ip[j + 1]
            val = 0.0
            if is_bnd[p] == 0:
                for q in range(q0, q1):
                    val += H_val[q] * mark[ids[q]]
            else:
                for q in range(q0, q1):
                    val += H_val[q] * mark_wor[ids[q]]
            out_D[p] = val
        for p in range(p0, p1):
            j = ids[p]
            mark[j] = 0.0
            mark_wor[j] = 0.0


def _shared_shell_union(ip, ids, H_val, K_val, P_val, is_bnd, sizes, ic, bc):
    """Exact comonotone symmetrized contact matrix W over uniform tie-shell couplings:
        W_ij = p_ij K_ij + p_ji K_ji + min(p_ij, p_ji) max(D_ij, D_ji)
               + (p_ij - p_ji)_+ D_ij + (p_ji - p_ij)_+ D_ji.
    Reduces algebraically to max(S, S.T) when all p_ij in {0, 1}.
    """
    n = len(ip) - 1
    out_D = np.empty_like(H_val)
    t_arr = np.maximum(0.0, sizes - ic).astype(np.float64)
    corr = np.ones(n, dtype=np.float64)
    mc = (bc > 1) & (t_arr > 0)
    corr[mc] = ((t_arr[mc] - 1.0) / (bc[mc] - 1.0)) / (t_arr[mc] / bc[mc])
    row_sum = np.add.reduceat(H_val, np.minimum(ip[:-1], len(H_val) - 1)) if len(H_val) else np.zeros(n)
    row_sum[ip[:-1] == ip[1:]] = 0.0
    avg_k = len(ids) / max(1, n)
    jobs = min(get_num_threads(), max(1, math.ceil(n * avg_k * avg_k / 2**20)))
    block = math.ceil(n / jobs)
    if jobs == 1:
        _shared_shell_block(ip, ids, H_val, is_bnd, ic, corr, row_sum, out_D, 0, n)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for f in [pool.submit(_shared_shell_block, ip, ids, H_val, is_bnd, ic, corr, row_sum, out_D, j, min(n, j + block))
                      for j in range(0, n, block)]:
                f.result()
    # Combine directed (P, K, D) and transpose (P.T, K.T, D.T) cleanly on the symmetric edge union!
    P = sp.csr_matrix((P_val, ids, ip), shape=(n, n))
    H = sp.csr_matrix((H_val, ids, ip), shape=(n, n))  # H = P * K
    D = sp.csr_matrix((out_D, ids, ip), shape=(n, n))
    Pt = P.T.tocsr()
    Ht = H.T.tocsr()
    Dt = D.T.tocsr()
    # Exact comonotone symmetric tie-coupling expectation (limit of symmetric U_ij = U_ji ~ Unif(0, 1)):
    #   W_ij = p_ij K_ij + p_ji K_ji + min(p_ij, p_ji) max(D_ij, D_ji) + (p_ij - p_ji)_+ D_ij + (p_ji - p_ij)_+ D_ji
    P_min = P.minimum(Pt).tocsr()
    D_max = D.maximum(Dt).tocsr()
    P_diff = (P - Pt).tocsr()
    P_pos = P_diff.copy()
    P_pos.data = np.maximum(P_pos.data, 0.0)
    P_pos.eliminate_zeros()
    P_neg = P_pos.T.tocsr()
    w = (H + Ht + P_min.multiply(D_max) + P_pos.multiply(D) + P_neg.multiply(Dt)).tocsr()
    w.eliminate_zeros()
    w.sort_indices()
    return w


@njit(cache=True, nogil=True)
def _shell_weights(ip, d2_vals, is_bnd, d0, scale, tol, sizes, ic, bc):
    """Compute exact per-edge kernel K, boundary inclusion probability P, and expected weight H = P * K."""
    n = len(ip) - 1
    nnz = len(d2_vals)
    H_val = np.empty(nnz, np.float64)
    K_val = np.empty(nnz, np.float64)
    P_val = np.empty(nnz, np.float64)
    for i in range(n):
        sc = scale[i]
        d0i = d0[i]
        ti = tol[i]
        rem = sizes[i] - ic[i]
        pb = (rem / bc[i]) if (bc[i] > 0 and rem > 0) else 0.0
        for p in range(ip[i], ip[i + 1]):
            ex = d2_vals[p] - d0i
            if ex <= ti:
                ex = 0.0
            if sc > 0.0:
                kv = math.exp(-0.5 * ex / sc)
            else:
                kv = 1.0 if ex == 0.0 else 0.0
            pr = pb if is_bnd[p] else 1.0
            K_val[p] = kv
            P_val[p] = pr
            H_val[p] = kv * pr
    return H_val, K_val, P_val


def _shared(idx, kernel):
    n, k = idx.shape
    values = np.empty_like(kernel)
    # Rows are independent. Keep each thread's scatter table private and
    # preserve the same arithmetic order regardless of thread count.
    jobs = min(get_num_threads(), math.ceil(n * k**2 / 2**20))
    block = math.ceil(n / jobs)
    if jobs == 1:
        _shared_block(idx, kernel, values, 0, n)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for f in [pool.submit(_shared_block, idx, kernel, values, j, min(n, j + block))
                      for j in range(0, n, block)]:
                f.result()
    return values


@njit(cache=True, nogil=True)
def _jumps(x, ip, ids, weights, count):
    n = len(x)
    variance = np.zeros(n)
    deg_arr = np.zeros(n)
    ratio = np.ones(n)
    active = 0
    for i in range(n):
        degree = 0.0
        fourth = 0.0
        for p in range(ip[i], ip[i + 1]):
            j = ids[p]
            weights[p] *= 0.5 * (count[i] + count[j])
            d2 = 0.0
            for h in range(x.shape[1]):
                dx = x[i, h] - x[j, h]
                d2 += dx * dx
            degree += weights[p]
            variance[i] += weights[p] * d2
            fourth += weights[p] * d2 * d2
        elapsed_i = variance[i]
        if degree > 0.0:
            variance[i] = elapsed_i / degree
        if elapsed_i > 0.0 and variance[i] > 0.0:
            r = (fourth / variance[i]) / elapsed_i
            ratio[active] = r if r > 1.0 else 1.0
            deg_arr[active] = elapsed_i
            active += 1
    # In a clock that advances by squared displacement, a site's length-biased
    # jump duration relative to its local mean is E[d⁴ | i] / E[d² | i]² >= 1.
    # Take the exact tie-invariant elapsed-time-weighted median across active sites
    # so a sparse starburst tip cannot inflate the global clock by orders of magnitude.
    if active == 0:
        return variance, 1.0
    order = np.argsort(ratio[:active], kind="stable")
    total = 0.0
    for t in range(active):
        total += deg_arr[order[t]]
    half = 0.5 * total
    acc = 0.0
    lo = ratio[order[active - 1]]
    for t in range(active):
        acc += deg_arr[order[t]]
        if acc >= half:
            lo = ratio[order[t]]
            break
    acc = 0.0
    hi = ratio[order[0]]
    for t in range(active - 1, -1, -1):
        acc += deg_arr[order[t]]
        if acc >= half:
            hi = ratio[order[t]]
            break
    return variance, 0.5 * (lo + hi)


def _contacts(x, device, dimension, spread=None):
    """Run biconnected pilot scope and k-NN search (GPU-capable stage)."""
    return contacts(x, device, dimension, _width, spread=spread)


def _build_graph(x, count, idx, dist, width, population, inverse, state, frozen, return_state=False, spread=None, has_ties=None):
    """Assemble reversible contact measure W, energy E, variation T, frozen radii and clock."""
    n, k = idx.shape
    rows = np.arange(n)
    sizes = np.ceil(width).astype(np.int64)
    max_sz = int(sizes.max())
    d2 = dist * dist
    dk = d2[rows, sizes - 1]
    tol = wilkinson_tol(x, dk)
    if has_ties is None:
        if k > 1:
            hi_adj = d2[:, :-1] + tol[:, None]
            has_ties = bool(
                np.any(
                    (d2[:, 1:] <= hi_adj + 2.0 * np.spacing(hi_adj))
                    & (np.arange(k - 1)[None, :] < sizes[:, None])
                )
            )
        else:
            has_ties = False
    if has_ties:
        ip, ids, d2_vals, is_bnd, ic, bc = tie_shells(x, dk, tol, spread=spread)
        d0 = d2[:, 0]
        cap = resolution_shell(x, count, ip, ids, d2_vals, d0, tol, width, population, inverse, state)
        excess = d2 - d2[:, :1]
        middle = 0.5 * (excess[rows, (sizes - 1) // 2] + excess[rows, sizes // 2])
        middle = np.where(middle <= tol, 0.0, middle)
        scale = np.minimum(middle, cap)
        H_val, K_val, P_val = _shell_weights(ip, d2_vals, is_bnd, d0, scale, tol, sizes, ic, bc)
        w = _shared_shell_union(ip, ids, H_val, K_val, P_val, is_bnd, sizes, ic, bc)
    else:
        idx_u = np.ascontiguousarray(idx[:, :max_sz])
        d2_u = d2[:, :max_sz]
        cap = resolution(x, count, idx_u[:, 0], d2_u[:, 0], width, population, inverse, state)
        excess = d2_u - d2_u[:, :1]
        # Exact median within each sorted prefix, not the padded rectangle.
        middle = 0.5 * (excess[rows, (sizes - 1) // 2] + excess[rows, sizes // 2])
        scale = np.minimum(middle, cap)[:, None]
        ratio = np.divide(excess, scale, out=np.where(excess == 0.0, 0.0, np.inf), where=scale > 0)
        kernel = np.exp(-0.5 * ratio)
        inactive = np.arange(max_sz)[None, :] >= sizes[:, None]
        kernel[inactive] = 0.0
        shared = _shared(idx_u, kernel)
        shared[inactive] = 0.0
        directed = sp.csr_matrix((shared.ravel(), idx_u.ravel(), np.arange(n + 1) * max_sz), shape=(n, n))
        w = directed.maximum(directed.T).tocsr()
        w.eliminate_zeros()
        w.sort_indices()
    v, clock = _jumps(x, w.indptr, w.indices, w.data, count)
    # A coincident-only neighbourhood carries no length information. Give it
    # the empirical unit of squared length; changing units cancels in c² tau.
    positive = v > 0
    if positive.any():
        v /= v[positive].mean()
    v[~positive] = 1.0
    squared = 0.5 * (np.repeat(v, np.diff(w.indptr)) + v[w.indices])
    energy = sp.csr_matrix((w.data / squared, w.indices, w.indptr), shape=w.shape)
    variation = sp.csr_matrix((w.data / np.sqrt(squared), w.indices, w.indptr), shape=w.shape)
    if return_state:
        return w, energy, variation, frozen, clock, state
    return w, energy, variation, frozen, clock


def graph(x, count, device, dimension, return_state=False, spread=None):
    """Return the reversible contact measure W, energy E, variation T, frozen radii, clock and pilot state."""
    idx, dist, width, population, inverse, state, frozen = _contacts(x, device, dimension, spread=spread)
    return _build_graph(
        x, count, idx, dist, width, population, inverse, state, frozen, return_state=return_state, spread=spread
    )


def shell(dist, sites=None):
    """Frozen local scale for prediction; it plays no role in selecting groups."""
    rho = dist[:, 0]
    shell2 = np.median((dist - rho[:, None]) * (dist + rho[:, None]), axis=1)
    if sites is not None:
        shell2 = np.where(shell2 <= wilkinson_tol(sites, rho * rho), 0.0, shell2)
    # At an exact point mass, use one unit of floating point resolution.
    eps = np.finfo(np.float64).eps
    return rho.copy(), np.maximum(shell2, eps * (rho**2 + eps))
