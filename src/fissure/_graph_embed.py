"""Zero-tuning reversible diffusion embedding for precomputed sparse graphs (BBKNN, WNN, Scanpy obsp)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def validate_and_symmetrize_graph(adjacency) -> sparse.csr_matrix:
    """Validate a square non-negative finite adjacency matrix and return zero-diagonal symmetric CSR."""
    if sparse.issparse(adjacency):
        A = adjacency.tocsr().astype(np.float64, copy=False)
    else:
        arr = np.asarray(adjacency, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Adjacency matrix must be 2D, got shape {arr.shape}.")
        A = sparse.csr_matrix(arr)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"Adjacency matrix must be non-empty and square, got shape {A.shape}.")
    if A.nnz > 0:
        if not np.isfinite(A.data).all():
            raise ValueError("Adjacency matrix contains non-finite (NaN or Inf) weights.")
        if float(A.data.min()) < 0.0:
            raise ValueError("Adjacency matrix weights must be non-negative.")
    A_sym = (A + A.T) * 0.5
    A_sym = A_sym.tocsr()
    if A_sym.nnz > 0:
        A_sym.setdiag(0.0)
        A_sym.eliminate_zeros()
    return A_sym


def embed_connected_component(A_sub: sparse.csr_matrix) -> np.ndarray:
    """Compute zero-tuning bounded 2-step Coifman-Lafon diffusion coordinates on one connected component.

    Given symmetric non-negative adjacency ``A_sub`` (m x m, connected, m >= 2), forms the
    normalized operator ``S = D^{-1/2} A_sub D^{-1/2}`` and embeds each vertex via the
    bounded 2-step Coifman-Lafon diffusion map ``Psi_{ij} = lambda_j^2 * v_{ij} / sqrt(d_i)``
    over positive non-trivial eigenmodes ``lambda_j in (0, 1)``.
    """
    m = A_sub.shape[0]
    if m <= 1:
        return np.zeros((m, 1), dtype=np.float64)
    deg = np.asarray(A_sub.sum(axis=1), dtype=np.float64).ravel()
    inv_sqrt_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
    D_inv = sparse.diags(inv_sqrt_d)
    S = (D_inv @ A_sub @ D_inv).tocsr()

    # Adaptive rank: up to min(m - 1, 50) non-trivial modes (exact dense eigh for small m <= 192).
    max_modes = min(m - 1, 50)
    if m <= 192:
        evals, evecs = np.linalg.eigh(S.toarray())
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        # Skip stationary Perron mode (index 0, lambda_0 == 1)
        lam = evals[1 : 1 + max_modes]
        V = evecs[:, 1 : 1 + max_modes]
    else:
        k_req = min(m - 1, max_modes + 1)
        # Deterministic starting vector (zero RNG dependence)
        v0 = np.cos(np.arange(1, m + 1, dtype=np.float64))
        evals, evecs = eigsh(S, k=k_req, which="LA", v0=v0, tol=1e-6)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        lam = evals[1 : 1 + max_modes]
        V = evecs[:, 1 : 1 + max_modes]

    # Alon-Boppana / Friedman spectral bulk edge for an expander of mean degree k_bar = nnz / m:
    # eigenvalues inside [-2*sqrt(k_bar-1)/k_bar, +2*sqrt(k_bar-1)/k_bar] are random-graph noise.
    k_bar = max(2.0, float(A_sub.nnz) / float(m))
    bulk_edge = (2.0 * np.sqrt(max(k_bar - 1.0, 0.0)) / k_bar) if k_bar > 2.0 else 0.0
    keep = lam > max(1e-9, bulk_edge)
    if not np.any(keep):
        # Pure rapid-mixing expander (all non-trivial modes inside Alon-Boppana bulk): single cluster.
        return np.zeros((m, 1), dtype=np.float64)
    lam = np.clip(lam[keep], 0.0, 1.0 - 1.0 / float(m))
    V = V[:, keep].copy()
    for j in range(V.shape[1]):
        col = V[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V[:, j] = -col
    # Bounded 2-step Coifman-Lafon diffusion map (P^2: zero pole at lambda -> 1, 0/12 null FPs).
    weights = lam * lam
    # Scale by D^{-1/2} (reversible random-walk right eigenvectors)
    Phi = (inv_sqrt_d[:, None] * V) * weights[None, :]
    return np.ascontiguousarray(Phi, dtype=np.float64)


def fit_graph_with_fissure(model_cls, adjacency, *, device: str = "auto", n_threads=None) -> Tuple[np.ndarray, int, np.ndarray, dict]:
    """Cluster a precomputed sparse/dense non-negative graph cleanly across connected components."""
    A_sym = validate_and_symmetrize_graph(adjacency)
    n = A_sym.shape[0]
    n_cc, cc_labels = connected_components(A_sym, directed=False)
    labels = np.empty(n, dtype=np.int32)
    next_cluster = 0
    total_cand = 0
    comp_sizes = []

    for c in range(n_cc):
        idx = np.flatnonzero(cc_labels == c)
        m = len(idx)
        comp_sizes.append(m)
        if m <= 2:
            labels[idx] = next_cluster
            next_cluster += 1
            total_cand += 1
            continue
        A_sub = A_sym[idx][:, idx].tocsr()
        Phi = embed_connected_component(A_sub)
        sub_model = model_cls(device=device, n_threads=n_threads).fit(Phi)
        labels[idx] = sub_model.labels_.astype(np.int32) + next_cluster
        next_cluster += int(sub_model.n_clusters_)
        total_cand += int(sub_model.stats_.get("n_candidates", sub_model.n_clusters_))

    # Build a clean deterministic agglomerative linkage over the K discovered graph clusters
    # using inter-cluster graph conductance/affinity (0 for disconnected components).
    K = next_cluster
    if K <= 1:
        linkage = np.empty((0, 4), dtype=np.float64)
    else:
        # Compute K x K symmetric inter-cluster weight matrix
        ind = sparse.csr_matrix((np.ones(n, dtype=np.float64), (labels, np.arange(n))), shape=(K, n))
        W_kk = (ind @ A_sym @ ind.T).toarray()
        np.fill_diagonal(W_kk, 0.0)
        sizes = np.bincount(labels, minlength=K).astype(np.float64)
        # Pre-allocated O(K^2) vectorized linkage (instant even for K >= 600 isolated vertices).
        total_nodes = 2 * K - 1
        w_cur = np.zeros((total_nodes, total_nodes), dtype=np.float64)
        w_cur[:K, :K] = W_kk
        sz_arr = np.zeros(total_nodes, dtype=np.float64)
        sz_arr[:K] = sizes
        active = np.arange(K, dtype=np.int64)
        rows = []
        next_id = K
        while active.size > 1:
            sub_w = w_cur[np.ix_(active, active)]
            if not np.any(sub_w > 0.0):
                # All remaining active components have zero inter-edges: merge deterministically in O(K)!
                u = int(active[0])
                for idx_r in range(1, active.size):
                    v = int(active[idx_r])
                    dist = float(len(rows) + 2.0)
                    if rows and dist < rows[-1][2]:
                        dist = rows[-1][2]
                    new_sz = float(sz_arr[u] + sz_arr[v])
                    rows.append([float(u), float(v), dist, new_sz])
                    sz_arr[next_id] = new_sz
                    u = next_id
                    next_id += 1
                break
            sub_sz = sz_arr[active]
            denom = np.maximum(np.outer(sub_sz, sub_sz), 1.0)
            aff_mat = np.triu(sub_w / denom, k=1)
            flat_best = int(np.argmax(aff_mat))
            ai, aj = divmod(flat_best, active.size)
            best_aff = float(aff_mat[ai, aj])
            u, v = int(active[ai]), int(active[aj])
            dist = 1.0 / (1.0 + best_aff) if best_aff > 0.0 else float(len(rows) + 2.0)
            if rows and dist < rows[-1][2]:
                dist = rows[-1][2]
            new_sz = float(sz_arr[u] + sz_arr[v])
            rows.append([float(u), float(v), dist, new_sz])
            merged = w_cur[u, :next_id] + w_cur[v, :next_id]
            w_cur[next_id, :next_id] = merged
            w_cur[:next_id, next_id] = merged
            w_cur[next_id, next_id] = 0.0
            sz_arr[next_id] = new_sz
            keep = active[(active != u) & (active != v)]
            active = np.append(keep, next_id)
            next_id += 1
        linkage = np.asarray(rows, dtype=np.float64)

    stats = {
        "n_observations": int(n),
        "n_components": int(n_cc),
        "n_clusters": int(K),
        "n_candidates": int(max(K, total_cand)),
    }
    return labels, K, linkage, stats
