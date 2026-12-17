"""Deterministic exact and Voronoi-IVF k-nearest-neighbor backends for CPU and PyTorch CUDA GPU."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto', 'cuda', or 'cpu' cleanly without hard torch dependency."""
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not _HAS_TORCH or not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but PyTorch with CUDA is not available.")
        return "cuda"
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    raise ValueError(f"Unsupported device '{device}'. Expected 'auto', 'cpu', or 'cuda'.")


@njit(parallel=True, cache=True)
def _topk_rows_numba(
    d2: np.ndarray, cand_orig: np.ndarray, q_orig: np.ndarray, k: int, mask_self: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel deterministic top-k extraction on CPU."""
    B, C = d2.shape
    out_idx = np.empty((B, k), dtype=np.int32)
    out_dist = np.empty((B, k), dtype=np.float32)
    for i in prange(B):
        qi = q_orig[i]
        best_d = np.full(k, np.inf, dtype=np.float64)
        best_id = np.full(k, -1, dtype=np.int32)
        max_d = np.float64(np.inf)
        for j in range(C):
            cid = cand_orig[j]
            if mask_self and cid == qi:
                continue
            val = float(d2[i, j])
            if val < 0.0:
                val = 0.0
            if val < max_d or (val == max_d and cid < best_id[k - 1]):
                pos = k - 1
                while pos > 0 and (
                    val < best_d[pos - 1] or (val == best_d[pos - 1] and cid < best_id[pos - 1])
                ):
                    best_d[pos] = best_d[pos - 1]
                    best_id[pos] = best_id[pos - 1]
                    pos -= 1
                best_d[pos] = val
                best_id[pos] = cid
                max_d = best_d[k - 1]
        for t in range(k):
            out_idx[i, t] = best_id[t]
            out_dist[i, t] = np.float32(math.sqrt(best_d[t])) if best_d[t] > 0.0 else np.float32(0.0)
    return out_idx, out_dist


def _exact_knn_gpu(X: np.ndarray, k: int, batch_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Exact deterministic Euclidean k-NN on CUDA GPU (excluding self)."""
    device = torch.device("cuda")
    X_t = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=device)
    X_t = X_t - X_t.mean(dim=0, keepdim=True)
    N = X_t.shape[0]
    k = min(k, N - 1)
    x_norm2 = (X_t * X_t).sum(dim=1)
    idx_out = torch.empty((N, k), dtype=torch.int32, device=device)
    dist_out = torch.empty((N, k), dtype=torch.float32, device=device)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = X_t[start:end]
        d2 = x_norm2[start:end, None] + x_norm2[None, :] - 2.0 * (xb @ X_t.T)
        d2.clamp_(min=0.0)
        rows = torch.arange(end - start, device=device)
        cols = torch.arange(start, end, device=device)
        d2[rows, cols] = float("inf")
        vals, inds = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
        idx_out[start:end] = inds.to(torch.int32)
        dist_out[start:end] = torch.sqrt(vals)
    return idx_out.cpu().numpy(), dist_out.cpu().numpy()


def _exact_knn_query_gpu(
    X_ref: np.ndarray, X_query: np.ndarray, k: int, batch_size: int = 4096
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact deterministic Euclidean k-NN from X_query into X_ref on CUDA GPU."""
    device = torch.device("cuda")
    Xr = torch.as_tensor(np.ascontiguousarray(X_ref, dtype=np.float32), device=device)
    Xq = torch.as_tensor(np.ascontiguousarray(X_query, dtype=np.float32), device=device)
    mu = Xr.mean(dim=0, keepdim=True)
    Xr = Xr - mu
    Xq = Xq - mu
    Nq = Xq.shape[0]
    k = min(k, Xr.shape[0])
    r_norm2 = (Xr * Xr).sum(dim=1)
    q_norm2 = (Xq * Xq).sum(dim=1)
    idx_out = torch.empty((Nq, k), dtype=torch.int32, device=device)
    dist_out = torch.empty((Nq, k), dtype=torch.float32, device=device)
    for start in range(0, Nq, batch_size):
        end = min(start + batch_size, Nq)
        xb = Xq[start:end]
        d2 = q_norm2[start:end, None] + r_norm2[None, :] - 2.0 * (xb @ Xr.T)
        d2.clamp_(min=0.0)
        vals, inds = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
        idx_out[start:end] = inds.to(torch.int32)
        dist_out[start:end] = torch.sqrt(vals)
    return idx_out.cpu().numpy(), dist_out.cpu().numpy()


def _exact_knn_cpu(X: np.ndarray, k: int, batch_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic exact Euclidean k-NN on CPU (cKDTree for D <= 8, parallel BLAS+Numba for D > 8)."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    N, D = X32.shape
    k = min(k, N - 1)
    if D <= 8:
        tree = cKDTree(X32)
        dists, inds = tree.query(X32, k=k + 1, workers=-1)
        if k == 0:
            return np.empty((N, 0), dtype=np.int32), np.empty((N, 0), dtype=np.float32)
        inds = np.atleast_2d(inds)
        dists = np.atleast_2d(dists)
        # Explicitly exclude self even when exact duplicate rows exist
        out_i = np.empty((N, k), dtype=np.int32)
        out_d = np.empty((N, k), dtype=np.float32)
        self_mask = (inds == np.arange(N)[:, None])
        has_self = self_mask.any(axis=1)
        if np.all(has_self) and np.all(inds[:, 0] == np.arange(N)):
            return inds[:, 1:].astype(np.int32), dists[:, 1:].astype(np.float32)
        for i in range(N):
            c = 0
            for j in range(k + 1):
                if inds[i, j] == i:
                    continue
                if c < k:
                    out_i[i, c] = inds[i, j]
                    out_d[i, c] = dists[i, j]
                    c += 1
        return out_i, out_d

    X64 = X32.astype(np.float64)
    X64 -= X64.mean(axis=0, keepdims=True)
    x_norm2 = np.einsum("ij,ij->i", X64, X64)
    idx_out = np.empty((N, k), dtype=np.int32)
    dist_out = np.empty((N, k), dtype=np.float32)
    all_ids = np.arange(N, dtype=np.int32)
    XT = X64.T
    step = min(batch_size, 512)
    for start in range(0, N, step):
        end = min(start + step, N)
        xb = X64[start:end]
        d2 = x_norm2[start:end, None] + x_norm2[None, :] - 2.0 * (xb @ XT)
        q_ids = np.arange(start, end, dtype=np.int32)
        bi, bd = _topk_rows_numba(d2, all_ids, q_ids, k, True)
        idx_out[start:end] = bi
        dist_out[start:end] = bd
    return idx_out, dist_out


def _build_cpu_voronoi(
    X32: np.ndarray, M: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic BLAS Voronoi partition on CPU (3 Lloyd iterations)."""
    N, D = X32.shape
    step = max(1, N // 32768)
    Xs = X32[::step]
    mu = Xs.mean(axis=0, keepdims=True)
    Xc = (Xs - mu).astype(np.float64)
    _, evecs = np.linalg.eigh((Xc.T @ Xc) / len(Xs))
    v = evecs[:, -1].astype(np.float32)
    if v[int(np.argmax(np.abs(v)))] < 0:
        v = -v
    proj = (X32 - mu) @ v
    ord_p = np.argsort(proj, kind="mergesort")
    centroids = X32[ord_p[np.linspace(0, N - 1, M, dtype=np.int32)]].copy()

    X64 = X32.astype(np.float64)
    x_norm2 = np.einsum("ij,ij->i", X64, X64)
    assign = np.empty(N, dtype=np.int32)
    for _ in range(3):
        c64 = centroids.astype(np.float64)
        c_norm2 = np.einsum("ij,ij->i", c64, c64)
        new_sum = np.zeros((M, D), dtype=np.float64)
        new_cnt = np.zeros(M, dtype=np.int64)
        CT = c64.T
        for s in range(0, N, 4096):
            e = min(s + 4096, N)
            d2 = x_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (X64[s:e] @ CT)
            lbl = np.argmin(d2, axis=1).astype(np.int32)
            assign[s:e] = lbl
            np.add.at(new_sum, lbl, X64[s:e])
            np.add.at(new_cnt, lbl, 1)
        ne = new_cnt > 0
        centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).astype(np.float32)

    ord_c = np.argsort(assign, kind="mergesort").astype(np.int32)
    counts = np.bincount(assign, minlength=M)
    offsets = np.zeros(M + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts)
    return centroids, ord_c, offsets, X32[ord_c], np.einsum("ij,ij->i", X32[ord_c], X32[ord_c])


def _ivf_knn_cpu(X: np.ndarray, k: int, n_probe: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Voronoi-IVF CPU k-NN for N > 75,000, D > 8."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    N, D = X32.shape
    k = min(k, N - 1)
    M = max(32, min(int(math.ceil(math.sqrt(N))), N // max(k + 1, 16)))
    centroids, ord_c, offsets, X_sorted, n2_sorted = _build_cpu_voronoi(X32, M)

    c_norm2 = np.einsum("ij,ij->i", centroids, centroids)
    cd2 = c_norm2[:, None] + c_norm2[None, :] - 2.0 * (centroids @ centroids.T)
    n_probe_use = min(n_probe, M)
    probe_buckets = np.argpartition(cd2, n_probe_use - 1, axis=1)[:, :n_probe_use]

    idx_out = np.empty((N, k), dtype=np.int32)
    dist_out = np.empty((N, k), dtype=np.float32)

    for b in range(M):
        lo, hi = int(offsets[b]), int(offsets[b + 1])
        if hi <= lo:
            continue
        q_X = X_sorted[lo:hi]
        q_n2 = n2_sorted[lo:hi]
        q_orig = ord_c[lo:hi]

        pb = probe_buckets[b]
        cs, co, cn = [], [], []
        tot_c = 0
        for nb in pb:
            nlo, nhi = int(offsets[nb]), int(offsets[nb + 1])
            if nhi > nlo:
                cs.append(X_sorted[nlo:nhi])
                co.append(ord_c[nlo:nhi])
                cn.append(n2_sorted[nlo:nhi])
                tot_c += nhi - nlo
        if tot_c <= k:
            extra = np.argsort(cd2[b])
            cs, co, cn = [], [], []
            tot_c = 0
            for nb in extra:
                nlo, nhi = int(offsets[nb]), int(offsets[nb + 1])
                if nhi > nlo:
                    cs.append(X_sorted[nlo:nhi])
                    co.append(ord_c[nlo:nhi])
                    cn.append(n2_sorted[nlo:nhi])
                    tot_c += nhi - nlo
                    if tot_c > k:
                        break
        cand_X = np.vstack(cs)
        cand_orig = np.concatenate(co)

        shift = centroids[b].astype(np.float64)
        q_s = q_X.astype(np.float64) - shift[None, :]
        c_s = cand_X.astype(np.float64) - shift[None, :]
        q_sn2 = np.einsum("ij,ij->i", q_s, q_s)
        c_sn2 = np.einsum("ij,ij->i", c_s, c_s)
        d2 = q_sn2[:, None] + c_sn2[None, :] - 2.0 * (q_s @ c_s.T)
        bi, bd = _topk_rows_numba(d2, cand_orig, q_orig, k, True)
        idx_out[q_orig] = bi
        dist_out[q_orig] = bd

    return idx_out, dist_out


def _exact_knn_query_cpu(
    X_ref: np.ndarray, X_query: np.ndarray, k: int, batch_size: int = 1024
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic exact Euclidean k-NN query on CPU."""
    Xr = np.ascontiguousarray(X_ref, dtype=np.float32)
    Xq = np.ascontiguousarray(X_query, dtype=np.float32)
    Nq, D = Xq.shape
    Nr = Xr.shape[0]
    k = min(k, Nr)
    if D <= 8:
        tree = cKDTree(Xr)
        dists, inds = tree.query(Xq, k=k, workers=-1)
        if k == 1:
            return inds.reshape(-1, 1).astype(np.int32), dists.reshape(-1, 1).astype(np.float32)
        return inds.astype(np.int32), dists.astype(np.float32)

    mu = Xr.mean(axis=0, dtype=np.float64)
    Xr64 = Xr.astype(np.float64) - mu[None, :]
    Xq64 = Xq.astype(np.float64) - mu[None, :]
    r_norm2 = np.einsum("ij,ij->i", Xr64, Xr64)
    q_norm2 = np.einsum("ij,ij->i", Xq64, Xq64)
    idx_out = np.empty((Nq, k), dtype=np.int32)
    dist_out = np.empty((Nq, k), dtype=np.float32)
    all_r = np.arange(Nr, dtype=np.int32)
    step = min(batch_size, 512)
    dummy_q = np.full(step, -1, dtype=np.int32)
    XrT = Xr64.T
    for start in range(0, Nq, step):
        end = min(start + step, Nq)
        xb = Xq64[start:end]
        d2 = q_norm2[start:end, None] + r_norm2[None, :] - 2.0 * (xb @ XrT)
        b_len = end - start
        if k == 1:
            inds = np.argmin(d2, axis=1)
            idx_out[start:end, 0] = inds.astype(np.int32)
            dist_out[start:end, 0] = np.sqrt(np.maximum(d2[np.arange(b_len), inds], 0.0)).astype(np.float32)
        else:
            bi, bd = _topk_rows_numba(d2, all_r, dummy_q[:b_len], k, False)
            idx_out[start:end] = bi
            dist_out[start:end] = bd
    return idx_out, dist_out


def _ivf_knn_query_cpu(
    X_ref: np.ndarray, X_query: np.ndarray, k: int, n_probe: int = 28
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Voronoi-IVF CPU query for large X_ref (> 75,000, D > 8)."""
    Xr = np.ascontiguousarray(X_ref, dtype=np.float32)
    Xq = np.ascontiguousarray(X_query, dtype=np.float32)
    Nr, D = Xr.shape
    Nq = Xq.shape[0]
    k = min(k, Nr)
    M = max(32, min(int(math.ceil(math.sqrt(Nr))), Nr // max(k + 1, 16)))
    centroids, ord_r, off_r, Xr_s, rn2_s = _build_cpu_voronoi(Xr, M)

    c_norm2 = np.einsum("ij,ij->i", centroids, centroids)
    q_norm2 = np.einsum("ij,ij->i", Xq, Xq)
    assign_q = np.empty(Nq, dtype=np.int32)
    CT = centroids.T
    for s in range(0, Nq, 4096):
        e = min(s + 4096, Nq)
        d2 = q_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (Xq[s:e] @ CT)
        assign_q[s:e] = np.argmin(d2, axis=1).astype(np.int32)
    ord_q = np.argsort(assign_q, kind="mergesort").astype(np.int32)
    off_q = np.zeros(M + 1, dtype=np.int32)
    off_q[1:] = np.cumsum(np.bincount(assign_q, minlength=M))
    Xq_s = Xq[ord_q]
    qn2_s = q_norm2[ord_q]

    cd2 = c_norm2[:, None] + c_norm2[None, :] - 2.0 * (centroids @ centroids.T)
    n_probe_use = min(n_probe, M)
    probe_buckets = np.argpartition(cd2, n_probe_use - 1, axis=1)[:, :n_probe_use]

    idx_out = np.empty((Nq, k), dtype=np.int32)
    dist_out = np.empty((Nq, k), dtype=np.float32)
    for b in range(M):
        qlo, qhi = int(off_q[b]), int(off_q[b + 1])
        if qhi <= qlo:
            continue
        q_X = Xq_s[qlo:qhi]
        q_n2 = qn2_s[qlo:qhi]
        q_orig = ord_q[qlo:qhi]
        cs, co, cn = [], [], []
        tot_c = 0
        for nb in probe_buckets[b]:
            nlo, nhi = int(off_r[nb]), int(off_r[nb + 1])
            if nhi > nlo:
                cs.append(Xr_s[nlo:nhi])
                co.append(ord_r[nlo:nhi])
                cn.append(rn2_s[nlo:nhi])
                tot_c += nhi - nlo
        if tot_c < k:
            # Reset lists cleanly before expanded fallback to prevent duplicate candidates
            cs, co, cn = [], [], []
            tot_c = 0
            for nb in np.argsort(cd2[b]):
                nlo, nhi = int(off_r[nb]), int(off_r[nb + 1])
                if nhi > nlo:
                    cs.append(Xr_s[nlo:nhi])
                    co.append(ord_r[nlo:nhi])
                    cn.append(rn2_s[nlo:nhi])
                    tot_c += nhi - nlo
                    if tot_c >= k:
                        break
        cand_X = np.vstack(cs)
        cand_orig = np.concatenate(co)
        shift = centroids[b].astype(np.float64)
        q_s = q_X.astype(np.float64) - shift[None, :]
        c_s = cand_X.astype(np.float64) - shift[None, :]
        q_sn2 = np.einsum("ij,ij->i", q_s, q_s)
        c_sn2 = np.einsum("ij,ij->i", c_s, c_s)
        d2 = q_sn2[:, None] + c_sn2[None, :] - 2.0 * (q_s @ c_s.T)
        if k == 1:
            inds = np.argmin(d2, axis=1)
            idx_out[q_orig, 0] = cand_orig[inds]
            dist_out[q_orig, 0] = np.sqrt(np.maximum(d2[np.arange(qhi - qlo), inds], 0.0)).astype(np.float32)
        else:
            dummy = np.full(qhi - qlo, -1, dtype=np.int32)
            bi, bd = _topk_rows_numba(d2, cand_orig, dummy, k, False)
            idx_out[q_orig] = bi
            dist_out[q_orig] = bd
    return idx_out, dist_out


def _ivf_knn_gpu(X: np.ndarray, k: int, n_probe: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Voronoi-IVF Euclidean k-NN on CUDA GPU for N > 100,000."""
    device = torch.device("cuda")
    X_t = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=device)
    N, D = X_t.shape
    M = max(32, min(int(math.ceil(math.sqrt(N))), N // max(k + 1, 16)))

    mean = X_t.mean(dim=0, keepdim=True)
    v = torch.ones((D, 1), dtype=torch.float32, device=device)
    v /= torch.linalg.norm(v)
    Xs = X_t[:: max(1, N // 65536)] - mean
    for _ in range(8):
        v = Xs.T @ (Xs @ v)
        v /= torch.linalg.norm(v).clamp_min(1e-12)
    order_p = torch.argsort((X_t - mean) @ v[:, 0])
    centroids = X_t[order_p[torch.linspace(0, N - 1, M, device=device).long()]].clone()

    x_norm2 = (X_t * X_t).sum(dim=1)
    assign = torch.empty(N, dtype=torch.int64, device=device)
    batch = 65536
    for _ in range(3):
        c_norm2 = (centroids * centroids).sum(dim=1)
        new_sum = torch.zeros((M, D), dtype=torch.float64, device=device)
        new_cnt = torch.zeros(M, dtype=torch.float64, device=device)
        for s in range(0, N, batch):
            e = min(s + batch, N)
            d2 = x_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (X_t[s:e] @ centroids.T)
            lbl = torch.argmin(d2, dim=1)
            assign[s:e] = lbl
            new_sum.index_add_(0, lbl, X_t[s:e].to(torch.float64))
            new_cnt.index_add_(0, lbl, torch.ones(e - s, dtype=torch.float64, device=device))
        ne = new_cnt > 0
        centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).to(torch.float32)

    ord_c = torch.argsort(assign)
    counts = torch.bincount(assign[ord_c], minlength=M)
    offsets = torch.zeros(M + 1, dtype=torch.int64, device=device)
    offsets[1:] = torch.cumsum(counts, dim=0)
    X_sorted = X_t[ord_c]
    n2_sorted = x_norm2[ord_c]

    c_norm2 = (centroids * centroids).sum(dim=1)
    cd2 = c_norm2[:, None] + c_norm2[None, :] - 2.0 * (centroids @ centroids.T)
    n_probe_use = min(n_probe, M)
    _, probe_buckets = torch.topk(cd2, k=n_probe_use, dim=1, largest=False, sorted=True)

    idx_out = torch.empty((N, k), dtype=torch.int32, device=device)
    dist_out = torch.empty((N, k), dtype=torch.float32, device=device)
    offsets_cpu = offsets.cpu().numpy()
    probe_cpu = probe_buckets.cpu().numpy()

    for b in range(M):
        lo, hi = int(offsets_cpu[b]), int(offsets_cpu[b + 1])
        if hi <= lo:
            continue
        q_X = X_sorted[lo:hi]; q_n2 = n2_sorted[lo:hi]; q_orig = ord_c[lo:hi]
        cs, co = [], []
        tot_c = 0
        for nb in probe_cpu[b]:
            nlo, nhi = int(offsets_cpu[nb]), int(offsets_cpu[nb + 1])
            if nhi > nlo:
                cs.append(X_sorted[nlo:nhi]); co.append(ord_c[nlo:nhi])
                tot_c += nhi - nlo
        if tot_c <= k:
            extra_p = torch.argsort(cd2[b]).cpu().numpy()
            cs, co = [], []
            tot_c = 0
            for nb in extra_p:
                nlo, nhi = int(offsets_cpu[nb]), int(offsets_cpu[nb + 1])
                if nhi > nlo:
                    cs.append(X_sorted[nlo:nhi]); co.append(ord_c[nlo:nhi])
                    tot_c += nhi - nlo
                    if tot_c > k:
                        break
        cand_X = torch.cat(cs, dim=0); cand_orig = torch.cat(co, dim=0)
        shift = centroids[b : b + 1]
        q_s = q_X - shift
        c_s = cand_X - shift
        q_sn2 = (q_s * q_s).sum(dim=1)
        c_sn2 = (c_s * c_s).sum(dim=1)
        q_len = hi - lo
        q_step = max(512, min(q_len, 4096))
        for qs in range(0, q_len, q_step):
            qe = min(qs + q_step, q_len)
            d2 = q_sn2[qs:qe, None] + c_sn2[None, :] - 2.0 * (q_s[qs:qe] @ c_s.T)
            d2.clamp_(min=0.0)
            d2.masked_fill_(q_orig[qs:qe, None] == cand_orig[None, :], float("inf"))
            vals, inds = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
            idx_out[q_orig[qs:qe]] = cand_orig[inds].to(torch.int32)
            dist_out[q_orig[qs:qe]] = torch.sqrt(vals)

    return idx_out.cpu().numpy(), dist_out.cpu().numpy()


def _ivf_knn_query_gpu(
    X_ref: np.ndarray, X_query: np.ndarray, k: int, n_probe: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Voronoi-IVF query on CUDA GPU with sparse-bucket fallback."""
    device = torch.device("cuda")
    Xr = torch.as_tensor(np.ascontiguousarray(X_ref, dtype=np.float32), device=device)
    Xq = torch.as_tensor(np.ascontiguousarray(X_query, dtype=np.float32), device=device)
    mu = Xr.mean(dim=0, keepdim=True)
    Xr = Xr - mu
    Xq = Xq - mu
    Nr, D = Xr.shape
    Nq = Xq.shape[0]
    k = min(k, Nr)
    M = max(32, min(int(math.ceil(math.sqrt(Nr))), Nr // max(k + 1, 16)))

    mean = Xr.mean(dim=0, keepdim=True)
    v = torch.ones((D, 1), dtype=torch.float32, device=device)
    v /= torch.linalg.norm(v)
    Xs = Xr[:: max(1, Nr // 65536)] - mean
    for _ in range(8):
        v = Xs.T @ (Xs @ v)
        v /= torch.linalg.norm(v).clamp_min(1e-12)
    order_p = torch.argsort((Xr - mean) @ v[:, 0])
    centroids = Xr[order_p[torch.linspace(0, Nr - 1, M, device=device).long()]].clone()

    r_norm2 = (Xr * Xr).sum(dim=1)
    q_norm2 = (Xq * Xq).sum(dim=1)
    assign_r = torch.empty(Nr, dtype=torch.int64, device=device)
    batch = 65536
    for _ in range(3):
        c_norm2 = (centroids * centroids).sum(dim=1)
        new_sum = torch.zeros((M, D), dtype=torch.float64, device=device)
        new_cnt = torch.zeros(M, dtype=torch.float64, device=device)
        for s in range(0, Nr, batch):
            e = min(s + batch, Nr)
            d2 = r_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (Xr[s:e] @ centroids.T)
            lbl = torch.argmin(d2, dim=1)
            assign_r[s:e] = lbl
            new_sum.index_add_(0, lbl, Xr[s:e].to(torch.float64))
            new_cnt.index_add_(0, lbl, torch.ones(e - s, dtype=torch.float64, device=device))
        ne = new_cnt > 0
        centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).to(torch.float32)

    ord_r = torch.argsort(assign_r)
    off_r = torch.zeros(M + 1, dtype=torch.int64, device=device)
    off_r[1:] = torch.cumsum(torch.bincount(assign_r[ord_r], minlength=M), dim=0)
    Xr_s = Xr[ord_r]

    c_norm2 = (centroids * centroids).sum(dim=1)
    assign_q = torch.empty(Nq, dtype=torch.int64, device=device)
    for s in range(0, Nq, batch):
        e = min(s + batch, Nq)
        assign_q[s:e] = torch.argmin(
            q_norm2[s:e, None] + c_norm2[None, :] - 2.0 * (Xq[s:e] @ centroids.T), dim=1
        )
    ord_q = torch.argsort(assign_q)
    off_q = torch.zeros(M + 1, dtype=torch.int64, device=device)
    off_q[1:] = torch.cumsum(torch.bincount(assign_q[ord_q], minlength=M), dim=0)
    Xq_s = Xq[ord_q]; qn2_s = q_norm2[ord_q]

    cd2 = c_norm2[:, None] + c_norm2[None, :] - 2.0 * (centroids @ centroids.T)
    n_probe_use = min(n_probe, M)
    _, probe_buckets = torch.topk(cd2, k=n_probe_use, dim=1, largest=False, sorted=True)

    idx_out = torch.empty((Nq, k), dtype=torch.int32, device=device)
    dist_out = torch.empty((Nq, k), dtype=torch.float32, device=device)
    off_r_cpu = off_r.cpu().numpy(); off_q_cpu = off_q.cpu().numpy(); probe_cpu = probe_buckets.cpu().numpy()

    for b in range(M):
        qlo, qhi = int(off_q_cpu[b]), int(off_q_cpu[b + 1])
        if qhi <= qlo:
            continue
        q_X = Xq_s[qlo:qhi]; q_n2 = qn2_s[qlo:qhi]; q_orig = ord_q[qlo:qhi]
        cs, co = [], []
        tot_c = 0
        for nb in probe_cpu[b]:
            nlo, nhi = int(off_r_cpu[nb]), int(off_r_cpu[nb + 1])
            if nhi > nlo:
                cs.append(Xr_s[nlo:nhi]); co.append(ord_r[nlo:nhi])
                tot_c += nhi - nlo
        if tot_c < k:
            extra_p = torch.argsort(cd2[b]).cpu().numpy()
            cs, co = [], []
            tot_c = 0
            for nb in extra_p:
                nlo, nhi = int(off_r_cpu[nb]), int(off_r_cpu[nb + 1])
                if nhi > nlo:
                    cs.append(Xr_s[nlo:nhi]); co.append(ord_r[nlo:nhi])
                    tot_c += nhi - nlo
                    if tot_c >= k:
                        break
        cand_X = torch.cat(cs, dim=0); cand_orig = torch.cat(co, dim=0)
        shift = centroids[b : b + 1]
        q_s = q_X - shift
        c_s = cand_X - shift
        q_sn2 = (q_s * q_s).sum(dim=1)
        c_sn2 = (c_s * c_s).sum(dim=1)
        q_len = qhi - qlo
        q_step = max(512, min(q_len, 4096))
        for qs in range(0, q_len, q_step):
            qe = min(qs + q_step, q_len)
            d2 = q_sn2[qs:qe, None] + c_sn2[None, :] - 2.0 * (q_s[qs:qe] @ c_s.T)
            d2.clamp_(min=0.0)
            vals, inds = torch.topk(d2, k=k, dim=1, largest=False, sorted=True)
            idx_out[q_orig[qs:qe]] = cand_orig[inds].to(torch.int32)
            dist_out[q_orig[qs:qe]] = torch.sqrt(vals)

    return idx_out.cpu().numpy(), dist_out.cpu().numpy()


def compute_knn(X: np.ndarray, k: int, device: str = "auto") -> Tuple[np.ndarray, np.ndarray]:
    """Compute k nearest neighbors (excluding self) using exact or Voronoi-IVF backend."""
    dev = resolve_device(device)
    N, D = X.shape
    if dev == "cuda":
        if N <= 100_000:
            return _exact_knn_gpu(X, k)
        return _ivf_knn_gpu(X, k)
    if D > 8 and N > 75_000:
        return _ivf_knn_cpu(X, k)
    return _exact_knn_cpu(X, k)


def query_knn(
    X_ref: np.ndarray, X_query: np.ndarray, k: int, device: str = "auto"
) -> Tuple[np.ndarray, np.ndarray]:
    """Query k nearest neighbors in X_ref for every row of X_query."""
    dev = resolve_device(device)
    Nr, D = X_ref.shape
    if dev == "cuda":
        if Nr <= 100_000:
            return _exact_knn_query_gpu(X_ref, X_query, k)
        return _ivf_knn_query_gpu(X_ref, X_query, k)
    if D > 8 and Nr > 75_000 and X_query.shape[0] > 2_000:
        return _ivf_knn_query_cpu(X_ref, X_query, k)
    return _exact_knn_query_cpu(X_ref, X_query, k)
