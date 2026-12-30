"""Generate connected proposals; none of their boundaries is a final decision.

One-step Markov stability (modularity) supplies a coarse tiling, with smart
local moving (Waltman & van Eck, 2013) and spectral sweep proposals. A local
information gain then resolves detail below modularity's global scale. The
same diffusion comparison in _stats is responsible for every reported leaf.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from ._jit import njit
from scipy.sparse.linalg import LinearOperator, eigsh


@njit(cache=True, nogil=True)
def _components(ip, ids, z):
    """Separating disconnected parts always improves modularity."""
    labels = np.full(len(z), -1, np.int32)
    stack = np.empty(len(z), np.int32)
    group = 0
    for start in range(len(z)):
        if labels[start] >= 0:
            continue
        labels[start] = group
        stack[0] = start
        end = 1
        while end:
            end -= 1
            i = stack[end]
            for p in range(ip[i], ip[i + 1]):
                j = ids[p]
                if z[i] == z[j] and labels[j] < 0:
                    labels[j] = group
                    stack[end] = j
                    end += 1
        group += 1
    return labels


@njit(cache=True, nogil=True)
def _move(ip, ids, weight, degree, z, vol, order, parent):
    """Positive-gain coordinate ascent, restricted to the supplied parents.

    The gain of joining C after removing i is proportional to
    W(i,C)*volume - degree(i)*volume(C). A fresh singleton scores zero.
    Volume changes can alter distant scores, hence the final full pass even
    after the queue of direct neighbours is empty.
    """
    n = len(z)
    total = degree.sum()
    seen = np.zeros(n, np.int64)
    score = np.empty(n)
    groups = np.empty(n, np.int32)
    size = np.zeros(n, np.int32)
    free = np.empty(n, np.int32)
    queued = np.empty(n, np.uint8)
    queue = np.empty(n, np.int32)
    for g in z:
        size[g] += 1
    vacant = 0
    for g in range(n - 1, -1, -1):
        if size[g] == 0:
            free[vacant] = g
            vacant += 1

    # If i has not moved since its last check, any two contacts can change
    # by at most twice the incident weight whose endpoint moved. Likewise,
    # two candidate volumes change by at most twice all volume moved since
    # then. Cache a lower bound on the previous winning margin. A strictly
    # positive remainder proves this visit would change nothing; the order
    # and every actual move are exactly those of the full sweep.
    margins = np.zeros(n)
    changed_weight = np.zeros(n)
    at_check = np.zeros(n)
    moved_mass = 0.0
    turn = 0
    changed = True
    while changed:
        changed = False
        head, count = 0, n
        queued[:] = 1
        queue[:] = order
        while count:
            i = queue[head]
            head = (head + 1) % n
            count -= 1
            queued[i] = 0
            turn += 1
            old, di = z[i], degree[i]
            if margins[i] > 0.0:
                mass = np.nextafter(moved_mass - at_check[i], np.inf)
                uncertainty = np.nextafter(changed_weight[i] * total, np.inf)
                uncertainty += np.nextafter(di * mass, np.inf)
                if 2.0 * np.nextafter(uncertainty, np.inf) < margins[i]:
                    continue
            vol[old] -= di
            seen[old], score[old] = turn, 0.0
            groups[0] = old
            length = 1
            for p in range(ip[i], ip[i + 1]):
                j = ids[p]
                if i == j or parent[i] != parent[j]:
                    continue
                g = z[j]
                if seen[g] != turn:
                    score[g] = 0.0
                    seen[g] = turn
                    groups[length] = g
                    length += 1
                score[g] += weight[p]

            dest = old
            best = score[old] * total - di * vol[old]
            runner = 0.0
            for t in range(1, length):
                g = groups[t]
                value = score[g] * total - di * vol[g]
                runner = max(runner, value)
                if value > best:
                    dest, best = g, value
            if best < 0 and size[old] > 1:
                dest = free[vacant - 1]
                score[dest], vol[dest] = 0.0, 0.0
            # Compare differences before multiplying by total. In particular,
            # never move for a numerical or exact tie in the gain.
            if (score[dest] - score[old]) * total <= di * (vol[dest] - vol[old]):
                # Contact and degree are bounded by di, and every volume
                # by total. Each product rounds by at most eps*di*total,
                # and their difference by at most that again. Deflate both
                # stay and runner-up margins for all six rounding errors.
                error = (6.0 * np.finfo(np.float64).eps) * (di * total)
                margins[i] = np.nextafter(best - runner - error, -np.inf)
                at_check[i] = moved_mass
                changed_weight[i] = 0.0
                vol[old] += di
                continue
            changed = True
            if size[dest] == 0:
                vacant -= 1
            z[i] = dest
            margins[i] = 0.0
            moved_mass = np.nextafter(moved_mass + di, np.inf)
            vol[dest] += di
            size[dest] += 1
            size[old] -= 1
            if size[old] == 0:
                free[vacant] = old
                vacant += 1
                vol[old] = 0.0
            for p in range(ip[i], ip[i + 1]):
                j = ids[p]
                changed_weight[j] = min(degree[j], changed_weight[j] + weight[p])
                if not queued[j] and parent[j] == parent[i] and z[j] != dest:
                    queue[(head + count) % n] = j
                    count += 1
                    queued[j] = 1


def contract(w, z):
    n = len(z)
    incidence = sp.csr_matrix(
        (np.ones(n), (z, np.arange(n))), shape=(int(z.max()) + 1, n)
    )
    return (incidence @ w @ incidence.T).tocsr()


def _relax(w, labels=None, parent=None):
    degree = np.asarray(w.sum(axis=1)).ravel()
    order = np.argsort(degree, kind="stable").astype(np.int32)
    z = np.arange(len(order), dtype=np.int32) if labels is None else labels.copy()
    if parent is None:
        parent = np.zeros_like(z)
    vol = np.bincount(z, weights=degree, minlength=len(z))
    _move(w.indptr, w.indices, w.data, degree, z, vol, order, parent)
    return _components(w.indptr, w.indices, z)


def _multilevel(w, labels):
    """Make smaller movable pieces inside each parent, then lift and polish."""
    layers = []
    while True:
        z = _relax(w, labels)
        pieces = _relax(w, parent=z)
        k = int(pieces.max()) + 1
        if k == len(pieces):
            break
        layers.append((w, pieces))
        labels = np.empty(k, np.int32)
        labels[pieces] = z
        w = contract(w, pieces)
    for w, pieces in reversed(layers):
        z = _relax(w, z[pieces])
    return z


@njit(cache=True, nogil=True)
def _best_split(ip, ids, weights, degree, volume, order):
    inside = np.zeros(len(order), np.uint8)
    left, right, cut = 0.0, degree.sum(), 0.0
    best, end = 0.0, 0
    for t in range(len(order) - 1):
        i = order[t]
        left += degree[i]
        right -= degree[i]
        inside[i] = 1
        for p in range(ip[i], ip[i + 1]):
            j = ids[p]
            if i != j:
                cut += -weights[p] if inside[j] else weights[p]
        gain = left * right - volume * cut
        if gain > best:
            best, end = gain, t + 1
    return end


@njit(cache=True, nogil=True)
def _refine_cut(ip, ids, weights, degree, total, order, local):
    """Return the best positive gain in conditional information per visit.

    p, q are fractions of parent volume. Of the variance p q of the
    child label, part can be predicted from whether a step stays in the
    parent. Count it once. Of the remaining variance, reward information
    in the child address on a retained step. A crossing loses a unit
    visit and the information in the parent address.
    """
    volume = degree.sum()
    retained = local.sum() / volume
    variability = retained * (1.0 - retained)
    difference = 0.0
    address = 1.0 + math.log(total / volume)
    inside = np.zeros(len(order), np.uint8)
    left, right, cut = 0.0, volume, 0.0
    best, end = 0.0, 0
    for t in range(len(order) - 1):
        i = order[t]
        left += degree[i]
        right -= degree[i]
        difference += local[i] - retained * degree[i]
        inside[i] = 1
        for pos in range(ip[i], ip[i + 1]):
            j = ids[pos]
            if i != j:
                cut += -weights[pos] if inside[j] else weights[pos]
        if right <= 0.0:  # residual below floating-point resolution
            continue
        p, q = left / volume, right / volume
        info = -p * math.log(p) - q * math.log(q)
        # Cov(child, returned) = difference / volume. Square and divide
        # by Var(returned); for a constant outcome there is no information.
        predicted = (difference / volume)**2 / variability if variability > 0.0 else 0.0
        gain = predicted + (p * q - predicted) * (retained * info)
        gain -= address * cut / volume
        if gain > best:
            best, end = gain, t + 1
    return end


def _sweep(a, d, total, split):
    # The relaxation of cut(A,B) / (vol(A) vol(B)) uses the induced
    # Laplacian but the *original* degrees. Deflate its constant direction
    # to 2, the top of the normalized Laplacian's spectral interval.
    local = np.asarray(a.sum(axis=1)).ravel()
    diag = local / d
    root = np.sqrt(d / d.sum())
    inv = 1.0 / np.sqrt(d)

    r = local.sum() / d.sum()
    address = 1.0 + math.log(total / d.sum())
    variance = r * (1.0 - r)
    predictor = np.zeros(len(d))
    if split is _refine_cut and variance > 0.0:
        # For the spectral search only, relax binary entropy to its
        # supremum log 2; score every resulting threshold at its own
        # entropy. The explained variance contributes a rank-one term.
        coefficient = (1.0 - r * math.log(2.0)) / (address * variance)
        predictor = root * (diag - r) * math.sqrt(coefficient)

    def apply(x):
        proj = root @ x
        y = diag * x - inv * (a @ (inv * x)) + 2.0 * root * proj
        y -= predictor * (predictor @ x)
        return y

    # Permutation-equivariant starting vector: measured 2-step return probability.
    # Constant on vertex-transitive graphs (e.g. homogeneous cycles) -> skip refinement.
    inv_d = 1.0 / d
    p2 = (a.multiply(a) @ inv_d) * inv_d
    raw = root * p2
    initial = raw - root * (root @ raw)
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm == 0.0 or float(np.linalg.norm(initial)) <= math.sqrt(np.finfo(np.float64).eps) * raw_norm:
        return np.empty(0, dtype=np.int64), np.arange(len(d), dtype=np.int64)
    op = LinearOperator(a.shape, matvec=apply, dtype=np.float64)
    _, vectors = eigsh(
        op, k=1, which="SA", v0=initial, tol=np.sqrt(np.finfo(np.float64).eps)
    )
    order = np.argsort(inv * vectors[:, 0], kind="stable")
    extra = (local,) if split is _refine_cut else ()
    end = split(a.indptr, a.indices, a.data, d, total, order, *extra)
    return order[:end], order[end:]


def _tiling(w, degree, total):
    """Stop at a fixed point for both block moves and spectral sweep moves."""
    z = _multilevel(w, None)
    while True:
        new = _multilevel(w, z)
        if not np.array_equal(new, z):
            z = new
            continue
        next_id = int(z.max()) + 1
        for rows in _groups(z):
            if len(rows) == 1:  # there is no bipartition of one vertex
                continue
            side, _ = _sweep(w[rows][:, rows], degree[rows], total, _best_split)
            if len(side):
                new[rows[side]] = next_id
                next_id += 1
        if np.array_equal(new, z):
            return z
        z = new


def _groups(z):
    order = np.argsort(z, kind="stable")
    return np.split(order, np.cumsum(np.bincount(z))[:-1])


def _state_tiles(w, state):
    """Optimize the modularity null on each supported connected subgraph.

    The full measure, including contacts *between* states, remains intact
    for every split refinement, contact comparison and hierarchy operation.
    """
    labels = np.empty(len(state), np.int32)
    offset = 0
    for rows in _groups(state):
        subgraph = w[rows][:, rows]
        _, pieces = sp.csgraph.connected_components(subgraph, directed=False)
        for part in _groups(pieces):
            ids = rows[part]
            if len(ids) == 1:
                labels[ids] = offset
                offset += 1
                continue
            mesh = subgraph[part][:, part].tocsr()
            mesh.sort_indices()
            units = float(1 << np.finfo(np.float64).nmant)
            mesh.data = np.ceil(mesh.data * (units / mesh.data.sum()))
            mass = np.asarray(mesh.sum(axis=1)).ravel()
            local = _tiling(mesh, mass, mass.sum())
            labels[ids] = local + offset
            offset += int(local.max()) + 1
    return labels


def propose(w, state=None):
    """Refine connected pieces until no conditional split pays for its cut."""
    degree = np.asarray(w.sum(axis=1)).ravel()
    total = degree.sum()
    if state is None:
        mesh = w.copy()
        units = float(1 << np.finfo(np.float64).nmant)
        mesh.data = np.ceil(mesh.data * (units / total))
        mass = np.asarray(mesh.sum(axis=1)).ravel()
        pending = list(_groups(_tiling(mesh, mass, mass.sum())))
    else:
        pending = list(_groups(_state_tiles(w, state)))
    labels = np.empty(len(degree), dtype=np.int32)
    group = 0
    while pending:
        rows = pending.pop()
        if len(rows) > 1:
            subgraph = w[rows][:, rows]
            # A sweep can leave multiple pieces on one side. A zero cut
            # costs nothing, and each subsequent spectral problem must be
            # connected for its deflated eigenvector to be meaningful.
            k, ids = sp.csgraph.connected_components(subgraph)
            if k > 1:
                pending.extend(rows[block] for block in _groups(ids))
                continue
            left, right = _sweep(subgraph, degree[rows], total, _refine_cut)
            if len(left):
                pending.extend((np.sort(rows[left]), np.sort(rows[right])))
                continue
        labels[rows] = group
        group += 1
    return _components(w.indptr, w.indices, labels)


_GL_T = np.array([
    0.009219682876640374, 0.047941371814762570, 0.115048662902847644, 0.206341022856691287,
    0.316084250500909887, 0.437383295744265549, 0.562616704255734451, 0.683915749499090113,
    0.793658977143308713, 0.884951337097152356, 0.952058628185237430, 0.990780317123359626,
], dtype=np.float64)
_GL_W = np.array([
    0.023587668193255914, 0.053469662997659215, 0.080039164271673114, 0.101583713361532961,
    0.116746268269177401, 0.124573522906701395, 0.124573522906701395, 0.116746268269177401,
    0.101583713361532961, 0.080039164271673114, 0.053469662997659215, 0.023587668193255914,
], dtype=np.float64)


def _copula_binary_corr(p, rho):
    """Exact Gaussian-copula lag-1 correlation of 1_{Z < Phi^{-1}(p)} at correlation rho."""
    from scipy.special import ndtri
    p_c = np.clip(p, 1e-12, 1.0 - 1e-12)
    z = ndtri(p_c)
    alpha = math.asin(min(1.0 - 1e-12, max(0.0, rho)))
    inv_1pu = 1.0 / (1.0 + np.sin(alpha * _GL_T))
    wt = (alpha / (2.0 * math.pi)) * _GL_W
    cov = np.exp(-(z * z)[:, None] * inv_1pu[None, :]) @ wt
    return cov / (p_c * (1.0 - p_c))


def _sweep_copy_risk(a, d):
    """Sweep lowest mode of I - D^{-1/2} W_sub D^{-1/2} (deflated) against Gaussian-copula risk."""
    m = len(d)
    if m < 4:
        return np.empty(0, dtype=np.int64), np.arange(m, dtype=np.int64)
    local = np.asarray(a.sum(axis=1)).ravel()
    volume = float(d.sum())
    root = np.sqrt(d / volume)
    inv = 1.0 / np.sqrt(d)

    inv_d = 1.0 / d
    p2 = (a.multiply(a) @ inv_d) * inv_d
    raw = root * p2
    initial = raw - root * (root @ raw)
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm == 0.0 or float(np.linalg.norm(initial)) <= math.sqrt(np.finfo(np.float64).eps) * raw_norm:
        return np.empty(0, dtype=np.int64), np.arange(m, dtype=np.int64)

    def apply(x):
        return x - inv * (a @ (inv * x)) + 2.0 * root * (root @ x)

    op = LinearOperator(a.shape, matvec=apply, dtype=np.float64)
    vals, vecs = eigsh(op, k=1, which="SA", v0=initial, tol=np.sqrt(np.finfo(np.float64).eps))
    rho = 1.0 - float(vals[0])
    if not (0.5 < rho < 1.0 + 1e-9):
        return np.empty(0, dtype=np.int64), np.arange(m, dtype=np.int64)

    mode = inv * vecs[:, 0]
    if float(np.sum(d * (mode ** 3))) < 0.0:
        mode = -mode
    order = np.argsort(mode, kind="stable")
    rank = np.empty(m, dtype=np.int32)
    rank[order] = np.arange(m, dtype=np.int32)

    rows_s = np.repeat(np.arange(m, dtype=np.int32), np.diff(a.indptr))
    r_src, r_dst = rank[rows_s], rank[a.indices]
    delta_cut = np.zeros(m, dtype=np.float64)
    np.add.at(delta_cut, rows_s, np.where(r_dst > r_src, a.data, np.where(r_dst < r_src, -a.data, 0.0)))

    d_ord = d[order]
    l_ord = local[order]
    left_v = np.cumsum(d_ord)[:-1]
    right_v = volume - left_v
    left_l = np.cumsum(l_ord)[:-1]
    right_l = float(local.sum()) - left_l
    cut_v = np.cumsum(delta_cut[order])[:-1]

    valid = (left_v > 0.0) & (right_v > 0.0)
    valid[0] = False
    valid[-1] = False
    if not np.any(valid):
        return np.empty(0, dtype=np.int64), np.arange(m, dtype=np.int64)

    p = left_v / volume
    q = right_v / volume
    pq = p * q
    r_emp = q * (left_l / left_v) + p * (right_l / right_v) - cut_v / (volume * pq)
    r_cop = _copula_binary_corr(p, min(rho, 1.0 - 1e-12))
    gain = np.where(valid & (r_emp > 0.5) & (r_emp > r_cop), pq * (r_emp - r_cop), 0.0)
    best_t = int(np.argmax(gain))
    if gain[best_t] > 0.0:
        return order[:best_t + 1], order[best_t + 1:]
    return np.empty(0, dtype=np.int64), np.arange(m, dtype=np.int64)


def refine(w, pilot):
    """Self-stopping scale-free neighbor-copy risk refinement of a pilot partition."""
    degree = np.asarray(w.sum(axis=1)).ravel()
    z = _components(w.indptr, w.indices, np.asarray(pilot, dtype=np.int32).copy())
    k_cur = int(z.max()) + 1
    active = np.ones(k_cur, dtype=bool)
    while np.any(active):
        groups = _groups(z)
        splits = []
        for c, rows in enumerate(groups):
            if not active[c] or len(rows) < 4:
                continue
            sub = w[rows][:, rows].tocsr()
            left, _ = _sweep_copy_risk(sub, degree[rows])
            if len(left):
                splits.append((c, rows[left]))
        if not splits:
            return z
        z_next = z.copy()
        fresh = k_cur
        split_parents = set()
        for c, side in splits:
            z_next[side] = fresh
            fresh += 1
            split_parents.add(c)
        z_new = _components(w.indptr, w.indices, z_next)
        k_new = int(z_new.max()) + 1
        was_split = np.isin(z, list(split_parents))
        active = np.zeros(k_new, dtype=bool)
        active[np.unique(z_new[was_split])] = True
        z = z_new
        k_cur = k_new
    return z
