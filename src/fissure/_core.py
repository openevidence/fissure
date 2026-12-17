"""Core FISSURE estimator: zero-tuning multiscale statistical-flow hierarchical clustering."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster

from ._graph import (
    build_exact_flow_tree,
    build_fermat_cost_graph,
    build_median_shell_graph,
    canonical_k_graph,
    canonical_row_order,
    extract_leaves_per_node,
)
from ._knn import query_knn, resolve_device
from ._stats import (
    GeodesicWorkspace,
    eval_s2_valley_pval,
    fermat_principal_curve_arclength,
    fit_s1_valley_triple,
    schaefer_strimmer_fisher_axis,
)

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


def _build_certified_linkage(
    W_full: sp.csr_matrix, X: np.ndarray, labels: np.ndarray, K: int
) -> np.ndarray:
    """
    Build a strictly monotone SciPy-compatible (K - 1, 4) linkage matrix over the K certified
    leaf clusters via greedy Paris modularity-resolution linkage gamma*(A, B) = V*W/(v_A*v_B)
    (with Ward-weighted centroid fallback for disconnected clusters), ensuring `cut(k)` returns
    exactly k clusters for every 1 <= k <= K.
    """
    if K <= 1:
        return np.empty((0, 4), dtype=np.float64)
    N, D = X.shape
    deg = np.asarray(W_full.sum(axis=1)).ravel().astype(np.float64)
    R = sp.csr_matrix((np.ones(N, dtype=np.float64), (labels, np.arange(N))), shape=(K, N))
    W_c = (R @ W_full @ R.T).toarray()
    np.fill_diagonal(W_c, 0.0)
    vol = np.bincount(labels, weights=deg, minlength=K).astype(np.float64)
    tot_vol = float(vol.sum())
    sz = np.bincount(labels, minlength=K).astype(np.int64)
    sums = np.zeros((K, D), dtype=np.float64)
    np.add.at(sums, labels, X.astype(np.float64))
    cents = sums / np.maximum(sz[:, None], 1)

    active = np.ones(K, dtype=bool)
    comp_node = np.arange(K, dtype=np.int64)
    leaf_cnt = np.ones(K, dtype=np.int64)
    linkage = np.empty((K - 1, 4), dtype=np.float64)
    last_height = 0.0
    eps_step = 1e-6

    for step in range(K - 1):
        act = np.where(active)[0]
        W_sub = W_c[np.ix_(act, act)]
        v_sub = vol[act]
        if tot_vol > 0.0:
            denom = v_sub[:, None] * v_sub[None, :]
            S_sub = np.where(denom > 0.0, (tot_vol * W_sub) / np.maximum(denom, 1e-300), -1.0)
        else:
            S_sub = np.full_like(W_sub, -1.0)
        np.fill_diagonal(S_sub, -1.0)
        fb = int(np.argmax(S_sub))
        ia_l, ib_l = fb // len(act), fb % len(act)
        best_sc = float(S_sub[ia_l, ib_l])
        a, b = int(act[ia_l]), int(act[ib_l])
        if best_sc > 0.0:
            raw_h = math.log1p(1.0 / max(best_sc, 1e-300))
            h = max(last_height + eps_step, raw_h)
        else:
            C_sub = cents[act]
            sz_sub = sz[act].astype(np.float64)
            n2 = np.sum(C_sub * C_sub, axis=1)
            d2 = np.maximum(0.0, n2[:, None] + n2[None, :] - 2.0 * (C_sub @ C_sub.T))
            w_fac = (sz_sub[:, None] * sz_sub[None, :]) / np.maximum(sz_sub[:, None] + sz_sub[None, :], 1.0)
            ward_d = np.sqrt(d2 * w_fac)
            np.fill_diagonal(ward_d, np.inf)
            fb2 = int(np.argmin(ward_d))
            ia_l, ib_l = fb2 // len(act), fb2 % len(act)
            a, b = int(act[ia_l]), int(act[ib_l])
            raw_h = max(last_height, math.log1p(1e12)) + float(ward_d[ia_l, ib_l])
            h = max(last_height + eps_step, raw_h)

        if a > b:
            a, b = b, a
        last_height = h
        new_leaves = leaf_cnt[a] + leaf_cnt[b]
        linkage[step, 0] = float(comp_node[a])
        linkage[step, 1] = float(comp_node[b])
        linkage[step, 2] = h
        linkage[step, 3] = float(new_leaves)

        W_c[a, :] += W_c[b, :]
        W_c[:, a] += W_c[:, b]
        W_c[a, a] = 0.0
        vol[a] += vol[b]
        sums[a] += sums[b]
        sz[a] += sz[b]
        cents[a] = sums[a] / float(sz[a])
        leaf_cnt[a] = new_leaves
        comp_node[a] = K + step
        active[b] = False

    return linkage


def _megascale_voronoi_coarsen(
    X: np.ndarray, n_micro: int, device: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic Voronoi micro-quantization (3 GPU / 2 CPU Lloyd passes) used solely for megascale VRAM/runtime scaling
    (N > 150,000), reducing N rows to M <= 65,536 centroids with float64 centroid accumulation.
    Returns (centroids_f32 [M_nonempty, D], cell_to_micro [N]).
    """
    N, D = X.shape
    M = min(n_micro, N)
    if device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
        dev = torch.device("cuda")
        seed_idx = np.linspace(0, N - 1, M, dtype=np.int64)
        centroids = torch.from_numpy(np.ascontiguousarray(X[seed_idx], dtype=np.float32)).to(dev)
        blk = 4096
        assign = np.empty(N, dtype=np.int32)
        for _ in range(3):
            c_n2 = (centroids * centroids).sum(dim=1)
            new_sum = torch.zeros((M, D), dtype=torch.float64, device=dev)
            new_cnt = torch.zeros(M, dtype=torch.float64, device=dev)
            for s in range(0, N, blk):
                e = min(s + blk, N)
                xb = torch.from_numpy(np.ascontiguousarray(X[s:e], dtype=np.float32)).to(dev)
                x_n2 = (xb * xb).sum(dim=1)
                d2 = x_n2[:, None] + c_n2[None, :] - 2.0 * (xb @ centroids.T)
                best_lbl = torch.argmin(d2, dim=1)
                assign[s:e] = best_lbl.cpu().numpy().astype(np.int32)
                new_sum.index_add_(0, best_lbl, xb.to(torch.float64))
                new_cnt.index_add_(0, best_lbl, torch.ones(e - s, dtype=torch.float64, device=dev))
            ne = new_cnt > 0
            centroids[ne] = (new_sum[ne] / new_cnt[ne, None]).to(torch.float32)

        c_n2 = (centroids * centroids).sum(dim=1)
        for s in range(0, N, blk):
            e = min(s + blk, N)
            xb = torch.from_numpy(np.ascontiguousarray(X[s:e], dtype=np.float32)).to(dev)
            x_n2 = (xb * xb).sum(dim=1)
            d2 = x_n2[:, None] + c_n2[None, :] - 2.0 * (xb @ centroids.T)
            assign[s:e] = torch.argmin(d2, dim=1).cpu().numpy().astype(np.int32)
        cents_np = centroids.cpu().numpy()
    else:
        seed_idx = np.linspace(0, N - 1, M, dtype=np.int64)
        cents_np = np.ascontiguousarray(X[seed_idx], dtype=np.float32).copy()
        assign = np.empty(N, dtype=np.int32)
        blk = 16384
        for _ in range(2):
            c_n2 = np.sum(cents_np * cents_np, axis=1)
            new_sum = np.zeros((M, D), dtype=np.float64)
            new_cnt = np.zeros(M, dtype=np.int64)
            for s in range(0, N, blk):
                e = min(s + blk, N)
                xb = X[s:e]
                d2 = np.sum(xb * xb, axis=1)[:, None] + c_n2[None, :] - 2.0 * (xb @ cents_np.T)
                lbl = np.argmin(d2, axis=1).astype(np.int32)
                assign[s:e] = lbl
                np.add.at(new_sum, lbl, xb.astype(np.float64))
                np.add.at(new_cnt, lbl, 1)
            ne = new_cnt > 0
            cents_np[ne] = (new_sum[ne] / new_cnt[ne, None]).astype(np.float32)
        c_n2 = np.sum(cents_np * cents_np, axis=1)
        for s in range(0, N, blk):
            e = min(s + blk, N)
            xb = X[s:e]
            d2 = np.sum(xb * xb, axis=1)[:, None] + c_n2[None, :] - 2.0 * (xb @ cents_np.T)
            assign[s:e] = np.argmin(d2, axis=1).astype(np.int32)

    uniq, inv = np.unique(assign, return_inverse=True)
    return np.ascontiguousarray(cents_np[uniq], dtype=np.float32), inv.astype(np.int32)


class Fissure:
    """
    FISSURE: Zero-tuning multiscale statistical-flow hierarchical clustering.

    Constructs a deterministic canonical local-shell affinity graph on S1, builds a complete
    exact Paris modularity-resolution binary hierarchy over all S1 nodes via Nearest-Neighbor
    Chain, and certifies every cluster boundary on held-out S2 using ONE unified exact
    finite-sample 3-interval binomial valley test along both the closed-form Schäfer-Strimmer
    Fisher discriminant and the Fermat-geodesic-initialized Hastie-Stuetzle principal-curve
    arc-length coordinate.

    Zero dataset-specific clustering knobs (no user-facing resolution, min_cluster_size, or bandwidth).

    Parameters
    ----------
    device : {"auto", "cpu", "cuda"}, default="auto"
        Compute device for k-NN and megascale Voronoi scaling.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.labels_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self.linkage_: Optional[np.ndarray] = None
        self.stats_: Dict[str, int] = {}
        self._X_ref: Optional[np.ndarray] = None
        self._labels_ref: Optional[np.ndarray] = None
        self._rho_ref: Optional[np.ndarray] = None
        self._tau2_ref: Optional[np.ndarray] = None
        self._k_ref: int = 0
        self._mean_: Optional[np.ndarray] = None
        self._device_resolved_: str = "cpu"
        self._is_megascale: bool = False

    def _fit_core(
        self, X32: np.ndarray, dev: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Dict[str, int]]:
        """Run the unified FISSURE algorithm on centered, canonically ordered rows X32."""
        N, D = X32.shape
        if N <= 1:
            return (
                np.zeros(N, dtype=np.int32),
                np.empty((0, 4), dtype=np.float64),
                np.zeros(N, dtype=np.float64),
                np.ones(N, dtype=np.float64),
                0,
                {"K": N, "n_merges_tested": 0, "n_certified_splits": 0},
            )

        # 1. Deterministic, row-order-invariant, spatially independent 50/50 split via SplitMix32 over canonical rank
        rank_u64 = np.arange(N, dtype=np.uint64)
        h = ((rank_u64 ^ (rank_u64 >> np.uint64(16))) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
        h = ((h ^ (h >> np.uint64(16))) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
        h = h ^ (h >> np.uint64(16))
        perm_rank = np.argsort(h, kind="mergesort")
        half = (N + 1) // 2
        s1_idx = np.sort(perm_rank[:half]).astype(np.int32)
        s2_idx = np.sort(perm_rank[half:]).astype(np.int32)
        X1, X2 = X32[s1_idx], X32[s2_idx]
        N1 = len(s1_idx)

        # 2. Canonical local-shell graph on S1 + exact Paris modularity-resolution hierarchy
        k_g = canonical_k_graph(N1)
        W1, _, _, _, tau2_1 = build_median_shell_graph(X1, k_graph=k_g, device=dev)
        C1 = build_fermat_cost_graph(W1, X1, tau2_1)
        merges = build_exact_flow_tree(W1, X1)
        geo_ws = GeodesicWorkspace(N1, int(C1.nnz))
        X1_64 = np.ascontiguousarray(X1, dtype=np.float64)
        X2_64 = np.ascontiguousarray(X2, dtype=np.float64)

        # 3. Frozen S2 -> S1 1-NN assignment map (zero S2 -> S1 feedback)
        s2_knn, _ = query_knn(X1, X2, k=1, device=dev)
        s2_to_s1 = s2_knn[:, 0]

        ord_m, tin_m, tout_m, _, _, root_m = extract_leaves_per_node(N1, merges)
        pos_m = np.empty(N1, dtype=np.int32)
        pos_m[ord_m] = np.arange(N1, dtype=np.int32)
        s1_ord = ord_m
        s2_mp = pos_m[s2_to_s1]
        s2_ord = np.argsort(s2_mp, kind="mergesort")
        s2_es = s2_mp[s2_ord]
        tin2 = np.searchsorted(s2_es, tin_m, side="left")
        tout2 = np.searchsorted(s2_es, tout_m, side="left")

        # Natural neighborhood-ball minimum size: a cluster must span at least half a k-NN ball
        min_sz = max(4, k_g // 2)
        M_cand = max(
            1,
            sum(
                1
                for m in range(len(merges))
                if min(
                    int(tout_m[merges[m, 0]] - tin_m[merges[m, 0]]),
                    int(tout_m[merges[m, 1]] - tin_m[merges[m, 1]]),
                )
                >= min_sz
            ),
        )
        alpha = (1.0 / (math.log(max(N, 10)) ** 2)) / float(M_cand)

        n_tested = 0
        n_splits = 0

        def test_pair_unified(
            ia1: np.ndarray, ib1: np.ndarray, ia2: np.ndarray, ib2: np.ndarray
        ) -> bool:
            """
            ONE unified, size-invariant statistical certification law applied identically to
            every candidate merge across all cluster sizes and dimensions:
              1. Fit closed-form Schäfer-Strimmer Fisher axis w* strictly on S1.
              2. Evaluate exact S1-frozen 3-interval Binomial Valley p-value p_lin on held-out S2.
              3. If connected in W1[A_1 U B_1], evaluate the identical 3-interval Binomial Valley
                 p-value p_arc along the central quartile tube of the Fermat-geodesic-initialized
                 Hastie-Stuetzle principal curve fitted strictly on S1 and projected onto S2.
              4. Certify separation iff max(p_lin, p_arc) <= alpha.
            """
            nonlocal n_tested
            na1, nb1, na2, nb2 = len(ia1), len(ib1), len(ia2), len(ib2)
            if min(na1, nb1, na2, nb2) < min_sz:
                return False
            n_tested += 1

            w = schaefer_strimmer_fisher_axis(
                X1[ia1[:: max(1, na1 // 1024)]], X1[ib1[:: max(1, nb1 // 1024)]]
            )
            if w is None:
                return False
            z1_a = X1_64[ia1] @ w
            z1_b = X1_64[ib1] @ w
            if float(np.median(z1_b)) < float(np.median(z1_a)):
                w = -w
                z1_a, z1_b = -z1_a, -z1_b
            q_lin = fit_s1_valley_triple(z1_a, z1_b)
            if q_lin is None:
                return False
            z2_lin = np.sort(np.concatenate([X2_64[ia2] @ w, X2_64[ib2] @ w]))
            p_lin = eval_s2_valley_pval(z2_lin, q_lin)
            if p_lin > alpha:
                return False

            X2_sub64 = np.ascontiguousarray(X2_64[np.concatenate([ia2, ib2])], dtype=np.float64)
            arc = fermat_principal_curve_arclength(W1, C1, X1_64, ia1, ib1, X2_sub64, geo_ws)
            if arc is None:
                return True
            s1_a, s1_b, s2_tube = arc
            if len(s1_a) < 3 or len(s1_b) < 3:
                return False
            if float(np.median(s1_b)) < float(np.median(s1_a)):
                s1_a, s1_b, s2_tube = -s1_a, -s1_b, -s2_tube
            q_s = fit_s1_valley_triple(s1_a, s1_b)
            p_s = eval_s2_valley_pval(np.sort(s2_tube), q_s)
            return p_s <= alpha

        def get1(cl: List[int]) -> np.ndarray:
            if len(cl) == 1:
                return s1_ord[tin_m[cl[0]] : tout_m[cl[0]]]
            return np.concatenate([s1_ord[tin_m[u] : tout_m[u]] for u in cl])

        def get2(cl: List[int]) -> np.ndarray:
            if len(cl) == 1:
                return s2_ord[tin2[cl[0]] : tout2[cl[0]]]
            return np.concatenate([s2_ord[tin2[u] : tout2[u]] for u in cl])

        # 4. Uniform bottom-up certification across all binary merges (no ranked[:3] cap, no early break)
        active: Dict[int, List[List[int]]] = {}
        for m in range(len(merges)):
            a, b = int(merges[m, 0]), int(merges[m, 1])
            v = N1 + m
            ca = active.pop(a, [[a]])
            cb = active.pop(b, [[b]])
            sa_tot = sum(int(tout_m[u] - tin_m[u]) for cl in ca for u in cl)
            sb_tot = sum(int(tout_m[u] - tin_m[u]) for cl in cb for u in cl)

            if sa_tot < min_sz and sb_tot < min_sz:
                active[v] = [[v]]
                continue
            if sa_tot < min_sz:
                ia1 = get1(ca[0])
                best_j = max(range(len(cb)), key=lambda j: float(W1[ia1][:, get1(cb[j])].sum()))
                cb[best_j] = cb[best_j] + ca[0]
                active[v] = cb
                continue
            if sb_tot < min_sz:
                ib1 = get1(cb[0])
                best_i = max(range(len(ca)), key=lambda i: float(W1[get1(ca[i])][:, ib1].sum()))
                ca[best_i] = ca[best_i] + cb[0]
                active[v] = ca
                continue

            c1_a = [get1(cl) for cl in ca]
            c1_b = [get1(cl) for cl in cb]
            pairs: List[Tuple[float, int, int]] = []
            for ia, ia1 in enumerate(c1_a):
                for ib, ib1 in enumerate(c1_b):
                    wab = float(W1[ia1][:, ib1].sum())
                    pairs.append((wab, ia, ib))
            pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

            merged_a, merged_b = set(), set()
            new_cls: List[List[int]] = []
            for _, ia, ib in pairs:
                if ia in merged_a or ib in merged_b:
                    continue
                if test_pair_unified(c1_a[ia], c1_b[ib], get2(ca[ia]), get2(cb[ib])):
                    n_splits += 1
                else:
                    new_cls.append(ca[ia] + cb[ib])
                    merged_a.add(ia)
                    merged_b.add(ib)
            for ia in range(len(ca)):
                if ia not in merged_a:
                    new_cls.append(ca[ia])
            for ib in range(len(cb)):
                if ib not in merged_b:
                    new_cls.append(cb[ib])
            active[v] = [[v]] if len(new_cls) == 1 else new_cls

        leaves = active.get(root_m, [[root_m]])
        K = len(leaves)
        labels1 = np.empty(N1, dtype=np.int32)
        for cid, cl in enumerate(leaves):
            labels1[get1(cl)] = cid
        labels_full = np.empty(N, dtype=np.int32)
        labels_full[s1_idx] = labels1
        labels_full[s2_idx] = labels1[s2_to_s1]

        # 5. Full-N local-shell graph & 3-step soft harmonic boundary polish + monotone linkage
        k_full = canonical_k_graph(N)
        W_full, _, _, rho_f, tau2_f = build_median_shell_graph(X32, k_graph=k_full, device=dev)
        if K > 1:
            deg_f = np.asarray(W_full.sum(axis=1)).ravel()
            iso = deg_f <= 1e-15
            inv_d = np.where(iso, 0.0, 1.0 / np.maximum(deg_f, 1e-15))
            P_f = sp.diags(inv_d) @ W_full
            if np.any(iso):
                P_f = (P_f + sp.diags(iso.astype(np.float64))).tocsr()
            if K <= 512:
                Y = np.zeros((N, K), dtype=np.float32)
                Y[np.arange(N), labels_full] = 1.0
                for _ in range(3):
                    Y = P_f @ Y
                labels_full = np.argmax(Y, axis=1).astype(np.int32)
            else:
                Y_sp = sp.csr_matrix(
                    (np.ones(N, dtype=np.float32), (np.arange(N), labels_full)), shape=(N, K)
                )
                for _ in range(3):
                    Y_sp = P_f @ Y_sp
                labels_full = np.asarray(Y_sp.argmax(axis=1)).ravel().astype(np.int32)
            _, inv = np.unique(labels_full, return_inverse=True)
            labels_full = inv.astype(np.int32)
            K = int(labels_full.max()) + 1

        linkage = _build_certified_linkage(W_full, X32, labels_full, K)
        stats = {"K": K, "n_merges_tested": n_tested, "n_certified_splits": n_splits}
        return labels_full, linkage, rho_f, tau2_f, k_full, stats

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit FISSURE on a 2D array X of shape (N, D)."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
            raise ValueError(f"X must be a non-empty 2D array, got shape {X_arr.shape}.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X contains NaN or infinite values.")

        N = X_arr.shape[0]
        dev = resolve_device(self.device)
        self._device_resolved_ = dev

        # Center input in float64 for exact shift invariance up to >= 1e5
        mean64 = X_arr.mean(axis=0, dtype=np.float64)
        self._mean_ = mean64
        Xc = np.ascontiguousarray((X_arr.astype(np.float64) - mean64[None, :]).astype(np.float32))

        if N == 1:
            self.labels_ = np.zeros(1, dtype=np.int32)
            self.n_clusters_ = 1
            self.linkage_ = np.empty((0, 4), dtype=np.float64)
            self.stats_ = {"K": 1, "n_merges_tested": 0, "n_certified_splits": 0}
            self._X_ref = Xc
            self._labels_ref = self.labels_.copy()
            self._rho_ref = np.zeros(1, dtype=np.float64)
            self._tau2_ref = np.ones(1, dtype=np.float64)
            self._k_ref = 0
            self._is_megascale = False
            return self

        # Runtime/VRAM megascale scaling switch: exact up to 150k, deterministic Voronoi coarsening above
        if N <= 150_000:
            canon_ord = canonical_row_order(Xc)
            Xc_ord = np.ascontiguousarray(Xc[canon_ord], dtype=np.float32)
            lbl_ord, linkage, rho_ord, tau2_ord, k_ref, stats = self._fit_core(Xc_ord, dev)

            labels = np.empty(N, dtype=np.int32)
            labels[canon_ord] = lbl_ord

            self.labels_ = labels
            self.n_clusters_ = int(stats["K"])
            self.linkage_ = linkage
            self.stats_ = stats
            self._X_ref = Xc_ord
            self._labels_ref = lbl_ord
            self._rho_ref = rho_ord
            self._tau2_ref = tau2_ord
            self._k_ref = k_ref
            self._is_megascale = False
        else:
            canon_ord = canonical_row_order(Xc)
            Xc_ord = np.ascontiguousarray(Xc[canon_ord], dtype=np.float32)
            n_micro = 65_536
            cents, cell_to_micro_ord = _megascale_voronoi_coarsen(Xc_ord, n_micro=n_micro, device=dev)
            canon_m = canonical_row_order(cents)
            cents_ord = np.ascontiguousarray(cents[canon_m], dtype=np.float32)
            m_lbl_ord, linkage, rho_m_ord, tau2_m_ord, k_m, stats = self._fit_core(cents_ord, dev)

            m_lbl = np.empty(len(cents), dtype=np.int32)
            m_lbl[canon_m] = m_lbl_ord
            rho_m = np.empty(len(cents), dtype=np.float64)
            rho_m[canon_m] = rho_m_ord
            tau2_m = np.empty(len(cents), dtype=np.float64)
            tau2_m[canon_m] = tau2_m_ord

            labels = np.empty(N, dtype=np.int32)
            labels[canon_ord] = m_lbl[cell_to_micro_ord]
            self.labels_ = labels
            self.n_clusters_ = int(stats["K"])
            self.linkage_ = linkage
            self.stats_ = stats
            self._X_ref = cents
            self._labels_ref = m_lbl
            self._rho_ref = rho_m
            self._tau2_ref = tau2_m
            self._k_ref = k_m
            self._is_megascale = True

        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit FISSURE on X and return flat cluster labels."""
        return self.fit(X).labels_

    def _leaf_to_coarse_map(self, n_clusters: int) -> np.ndarray:
        """Canonical map from leaf cluster ID 0..K-1 to coarse cluster ID 0..k-1."""
        K = self.n_clusters_
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if n_clusters >= K or K <= 1:
            return np.arange(K, dtype=np.int32)
        if n_clusters == 1:
            return np.zeros(K, dtype=np.int32)
        leaf_map = fcluster(self.linkage_, t=n_clusters, criterion="maxclust") - 1
        _, inv = np.unique(leaf_map, return_inverse=True)
        return inv.astype(np.int32)

    def cut(self, n_clusters: int) -> np.ndarray:
        """Cut the certified FISSURE hierarchy `linkage_` at exactly `n_clusters` clusters."""
        if self.labels_ is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        leaf_map = self._leaf_to_coarse_map(n_clusters)
        return leaf_map[self.labels_]

    def predict_proba(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Online transfer to unseen points X_new without mutating fitted reference labels.
        Returns (probs [Nq, K], novelty [Nq]).
        """
        if self.labels_ is None or self._X_ref is None or self._mean_ is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        Xq_raw = np.asarray(X_new)
        if Xq_raw.ndim != 2 or Xq_raw.shape[1] != self._X_ref.shape[1]:
            raise ValueError(
                f"X_new must have shape (Nq, {self._X_ref.shape[1]}), got {Xq_raw.shape}."
            )
        if not np.all(np.isfinite(Xq_raw)):
            raise ValueError("X_new contains NaN or infinite values.")

        Xq = np.ascontiguousarray(
            (Xq_raw.astype(np.float64) - self._mean_[None, :]).astype(np.float32)
        )
        Nq = Xq.shape[0]
        K = self.n_clusters_
        if Nq == 0:
            return np.empty((0, K), dtype=np.float32), np.empty(0, dtype=np.float32)
        if self._X_ref.shape[0] == 1 or self._k_ref == 0:
            d0 = np.linalg.norm(Xq.astype(np.float64) - self._X_ref[0].astype(np.float64), axis=1)
            return np.ones((Nq, 1), dtype=np.float32), d0.astype(np.float32)

        k_q = min(self._k_ref, self._X_ref.shape[0])
        idx, dist = query_knn(self._X_ref, Xq, k=k_q, device=self._device_resolved_)
        d2 = dist.astype(np.float64) ** 2
        rho_q = np.maximum(dist[:, 0].astype(np.float64), 0.0)
        pos_ref = self._tau2_ref[self._tau2_ref > 0.0]
        tau_floor = float(np.median(pos_ref)) * 1e-6 if len(pos_ref) > 0 else 1e-30
        inner_end = max(2, min(k_q, max(3, k_q // 2)))
        if k_q == 1:
            tau2_q = np.maximum(d2[:, 0], tau_floor)
        else:
            tau2_q = np.maximum(
                np.median(d2[:, 1:inner_end] - (rho_q * rho_q)[:, None], axis=1), tau_floor
            )

        rho_nb = self._rho_ref[idx]
        tau2_nb = self._tau2_ref[idx]
        expon = np.maximum(0.0, d2 - (rho_q * rho_q)[:, None]) / (
            2.0 * tau2_q[:, None]
        ) + np.maximum(0.0, d2 - rho_nb * rho_nb) / (2.0 * tau2_nb)
        w = np.where(expon <= 50.0, np.exp(-np.minimum(expon, 50.0)), 0.0)

        probs = np.zeros((Nq, K), dtype=np.float64)
        nb_lbls = self._labels_ref[idx]
        row_idx = np.repeat(np.arange(Nq), k_q)
        np.add.at(probs, (row_idx, nb_lbls.ravel()), w.ravel())
        row_sums = probs.sum(axis=1, keepdims=True)
        zero_rows = row_sums[:, 0] <= 1e-15
        if np.any(zero_rows):
            probs[zero_rows, nb_lbls[zero_rows, 0]] = 1.0
            row_sums[zero_rows, 0] = 1.0
        probs /= row_sums

        d_nb1 = np.maximum(0.0, d2[:, 0] - rho_nb[:, 0] ** 2)
        novelty = np.sqrt(d_nb1 / np.maximum(tau2_nb[:, 0], tau_floor))
        return probs.astype(np.float32), novelty.astype(np.float32)

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Predict cluster labels for unseen points X_new (canonical coarse IDs matching cut(k))."""
        probs, _ = self.predict_proba(X_new)
        leaf_pred = np.argmax(probs, axis=1).astype(np.int32)
        if n_clusters is not None:
            leaf_map = self._leaf_to_coarse_map(n_clusters)
            return leaf_map[leaf_pred]
        return leaf_pred


def fissure(X: np.ndarray, device: str = "auto") -> np.ndarray:
    """Convenience functional API: run zero-tuning FISSURE and return cluster labels."""
    return Fissure(device=device).fit_predict(X)
