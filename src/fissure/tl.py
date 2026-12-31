"""Drop-in Scanpy-style AnnData interface for FISSURE (HDF5/h5ad-safe, zero hard scanpy/anndata dependency)."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Optional

import numpy as np

from . import _BACKEND, Fissure
from ._pbx import (
    _PBX_PCA_DIM_THRESHOLD,
    check_pbx_latent_compatibility,
    counts_of,
    fit_pbx_counts_pca,
    is_pbx_source,
    read_pbx,
    read_pbx_identity,
    align_pbx_counts_raw,
    in_gene_order,
    is_logged,
    transform_pbx_counts_pca,
    values_of,
)
from ._provenance import build_provenance

if _BACKEND == "native":
    from ._native._device import resolve_device
else:
    from ._knn import resolve_device


def _representation(adata: Any, use_rep: Optional[str]) -> dict:
    """Describe the matrix once; the same choice applies to future queries."""
    if use_rep is not None:
        return {"use_rep": use_rep}
    params = getattr(adata, "uns", {}).get("neighbors", {}).get("params", {})
    if params.get("layer") is not None:
        return {"layer": params["layer"]}
    rep = params.get("use_rep")
    n_pcs = params.get("n_pcs")
    if rep is None:
        obsm = getattr(adata, "obsm", {})
        uns = getattr(adata, "uns", {})
        for cand in ("X_ventris", "X_scVI", "X_pca_harmony", "X_meniscus", "X_integrated"):
            if cand in obsm:
                rep = cand
                break
        if rep is None:
            if n_pcs != 0 and "X_pca" in obsm:
                rep = "X_pca"
            elif "X_latent" in obsm and ("pbx" in uns or "panbiota" in uns):
                rep = "X_latent"
            else:
                rep = "X"
    source = {"use_rep": rep}
    if rep != "X" and n_pcs is not None:
        source["n_pcs"] = int(n_pcs)
    return source


def _extract_matrix(adata: Any, source: dict):
    if "layer" in source:
        return adata.layers[source["layer"]]
    rep = source["use_rep"]
    if rep == "X":
        return adata.X
    if rep not in getattr(adata, "obsm", {}):
        raise KeyError(f"Representation '{rep}' not found in adata.obsm.")
    x = adata.obsm[rep]
    if "n_pcs" not in source:
        return x
    n = source["n_pcs"]
    if not 0 < n <= x.shape[1]:
        raise ValueError(f"Cannot select the first {n} components of '{rep}' with {x.shape[1]} columns.")
    return x.iloc[:, :n] if hasattr(x, "iloc") else x[:, :n]


def _categorical(values, n):
    try:
        import pandas as pd
    except ImportError:
        return values.astype(str)
    return pd.Categorical.from_codes(values, categories=[str(i) for i in range(n)])


def _row_sums_if_integer_counts(mat):
    """Return per-cell library sizes only if ``mat`` is an in-memory integer count matrix.

    Operates chunk-wise without copying dense matrices into float64 and skips
    backed on-disk HDF5/Zarr datasets so large or backed AnnData files incur
    negligible memory overhead.
    """
    if hasattr(mat, "nnz") and hasattr(mat, "tocsr"):
        if mat.nnz == 0:
            return None, False
        data = mat.tocsr().data if getattr(mat, "format", None) == "lil" else mat.data
        if np.issubdtype(data.dtype, np.integer):
            if int(data.min()) < 0:
                return None, True
        elif np.issubdtype(data.dtype, np.floating):
            if not np.isfinite(data).all() or float(data.min()) < 0.0:
                return None, True
            if not np.array_equal(data, np.trunc(data)):
                return None, True
        else:
            return None, True
        vals = np.asarray(mat.sum(axis=1), dtype=np.float64).ravel()
    elif isinstance(mat, np.ndarray):
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            return None, False
        is_int_dtype = np.issubdtype(mat.dtype, np.integer)
        if not (is_int_dtype or np.issubdtype(mat.dtype, np.floating)):
            return None, True
        n_rows = mat.shape[0]
        vals = np.empty(n_rows, dtype=np.float64)
        chunk = 4096
        for start in range(0, n_rows, chunk):
            sub = mat[start : min(n_rows, start + chunk)]
            if is_int_dtype:
                if int(sub.min()) < 0:
                    return None, True
            else:
                if not np.isfinite(sub).all() or float(sub.min()) < 0.0:
                    return None, True
                if not np.array_equal(sub, np.trunc(sub)):
                    return None, True
            vals[start : start + len(sub)] = sub.sum(axis=1, dtype=np.float64)
    else:
        # Backed HDF5/Zarr sparse or dense dataset: do not pull into RAM.
        return None, "backed"
    if np.allclose(vals, vals[0]):
        return None, False
    return vals, False


def _obs_numeric_counts(col, n_obs: int) -> Optional[np.ndarray]:
    """Extract a finite, non-negative, non-constant 1D float64 array from an obs column.

    Categorical columns (including numeric categories) are intentionally
    rejected because ``obs`` categoricals represent discrete group labels
    rather than continuous sequencing depth.
    """
    raw = col if hasattr(col, "dtype") else np.asarray(col)
    if raw.ndim != 1 or len(raw) != n_obs or n_obs == 0:
        return None
    dt = raw.dtype
    if dt.name == "category":
        return None
    if dt.kind in ("i", "u", "f"):
        vals = (
            np.asarray(raw, dtype=np.float64)
            if isinstance(dt, np.dtype)
            else raw.to_numpy(dtype=np.float64, na_value=np.nan)
        )
    elif dt.kind == "O":
        arr = raw.to_numpy(copy=False) if hasattr(raw, "to_numpy") else raw
        types = set(map(type, arr))
        if not all(issubclass(t, numbers.Real) and not issubclass(t, (bool, np.bool_)) for t in types):
            return None
        try:
            vals = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        return None
    if not np.isfinite(vals).all() or float(vals.min()) < 0.0:
        return None
    if np.allclose(vals, vals[0]):
        return None
    return vals


def _extract_library_sizes(adata):
    """Extract per-cell sequencing depth from integer counts or library-size obs columns.

    Diagnostic only; never alters fitted labels or linkage. Rejects non-integer
    floats in ``layers['counts']``, ``raw.X``, and ``adata.X``.
    """
    bad_counts_layer = False
    saw_backed = bool(getattr(adata, "isbacked", False))
    layers = getattr(adata, "layers", None)
    if layers is not None and "counts" in layers:
        vals, status = _row_sums_if_integer_counts(layers["counts"])
        if vals is not None:
            return vals, "layers['counts']", False, False
        if status == "backed":
            saw_backed = True
        elif status:
            bad_counts_layer = True

    obs = getattr(adata, "obs", None)
    if obs is not None:
        for col in ("total_counts", "n_counts", "nCount_RNA"):
            if col in obs:
                vals = _obs_numeric_counts(obs[col], adata.n_obs)
                if vals is not None:
                    return vals, f"obs[{col!r}]", False, False

    raw = getattr(adata, "raw", None)
    if raw is not None and getattr(raw, "X", None) is not None:
        vals, status = _row_sums_if_integer_counts(raw.X)
        if vals is not None:
            return vals, "raw.X", False, False
        if status == "backed":
            saw_backed = True

    x_mat = getattr(adata, "X", None)
    if x_mat is not None:
        vals, status = _row_sums_if_integer_counts(x_mat)
        if vals is not None:
            return vals, "X", False, False
        if status == "backed":
            saw_backed = True

    return None, None, bad_counts_layer, saw_backed


def _average_ranks(values):
    """Ranks from one; equal values share their mean rank."""
    _, place, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 0.5 * (counts - 1))[place]


def _depth_association(model: Fissure, lib: np.ndarray, source: str) -> dict:
    """Measure continuous Spearman association between sequencing depth and every split."""
    log_lib = np.log1p(np.maximum(lib, 0.0))
    n = len(log_lib)
    labels = model.labels_
    k = model.n_clusters_
    if k <= 1 or n < 2:
        return {
            "source": str(source),
            "split_spearman_r": np.empty(0, dtype=np.float64),
            "cluster_eta2": 0.0,
        }
    total_ss = float(np.sum((log_lib - log_lib.mean()) ** 2))
    if total_ss > 0.0:
        between_ss = 0.0
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                between_ss += float(mask.sum()) * (float(log_lib[mask].mean()) - float(log_lib.mean())) ** 2
        eta2 = float(between_ss / total_ss)
    else:
        eta2 = 0.0

    tree = model.linkage_
    members = {c: np.flatnonzero(labels == c) for c in range(k)}
    split_r = np.empty(len(tree), dtype=np.float64)
    for step in range(len(tree)):
        left_id = int(tree[step, 0])
        right_id = int(tree[step, 1])
        li = members[left_id]
        ri = members[right_id]
        both = np.concatenate((li, ri))
        members[k + step] = both
        if len(li) == 0 or len(ri) == 0:
            split_r[step] = 0.0
            continue
        vals = log_lib[both]
        if np.allclose(vals, vals[0]):
            split_r[step] = 0.0
            continue
        ranks = _average_ranks(vals)
        side = np.empty(len(both), dtype=np.float64)
        side[:len(li)] = 0.0
        side[len(li):] = 1.0
        r_c = ranks - ranks.mean()
        s_c = side - side.mean()
        denom = float(np.linalg.norm(r_c) * np.linalg.norm(s_c))
        split_r[step] = abs(float((r_c @ s_c) / denom)) if denom > 0.0 else 0.0
    return {
        "source": str(source),
        "split_spearman_r": split_r,
        "cluster_eta2": eta2,
    }


def _is_count_table(mat: Any) -> bool:
    """Whether every value is a non-negative whole number, read in slabs up to the first one that is not."""
    for part in values_of(mat):
        if part.size and not (np.isfinite(part).all() and part.min() >= 0 and np.array_equal(part, np.trunc(part))):
            return False
    return True


def _reads_counts(adata: Any, use_rep: Optional[str]) -> bool:
    """Whether the matrix to cluster is a wide table of genes that first needs its principal components.

    A table that is only the fallback always does. One that ``use_rep="X"`` names
    is taken as it is, unless it holds raw counts: their distances mostly tell
    how deeply each cell was sequenced. In memory and on disk alike.
    """
    if getattr(adata, "n_vars", 0) <= _PBX_PCA_DIM_THRESHOLD or getattr(adata, "n_obs", 0) <= 2:
        return False
    return _representation(adata, use_rep).get("use_rep") == "X" and (use_rep is None or _is_count_table(adata.X))


def _counts_pca(adata: Any):
    """Principal components of the genes of ``adata.X``, and what it takes to place other cells among them."""
    ids = [str(v) for v in adata.var_names]
    return fit_pbx_counts_pca(counts_of(adata), list(adata.var["gene_name"].astype(str)) if "gene_name" in adata.var else ids, ids)


def _is_backed_readonly(adata: Any) -> bool:
    if is_pbx_source(adata) or not getattr(adata, "isbacked", False):
        return False
    fobj = getattr(adata, "file", None)
    mode = getattr(fobj, "_filemode", None) or getattr(fobj, "mode", None) or ""
    return str(mode).lower() == "r"


def _guard_backed_readonly(adata: Any, copy: bool, *, matrix: Any = None, force: bool = False) -> None:
    if copy or not _is_backed_readonly(adata):
        return
    from scipy import sparse as _sp
    needs_guard = force or (matrix is not None and not isinstance(matrix, np.ndarray) and not _sp.issparse(matrix))
    if needs_guard:
        raise ValueError(
            "Cannot modify or fit a backed='r' AnnData without an in-memory representation; "
            "pass copy=True or reopen with backed='r+'."
        )


def _linkage_cut_codes(codes: np.ndarray, linkage: np.ndarray, n_clusters: int, k_leaf: int) -> np.ndarray:
    """Slice a coarser cut 1 <= n_clusters <= k_leaf directly from stored linkage matrix."""
    k_req = int(n_clusters)
    if k_req < 1 or k_req > k_leaf:
        raise ValueError(f"n_clusters must be between 1 and {k_leaf}, got {k_req}.")
    if k_req == k_leaf:
        return np.asarray(codes, dtype=np.int32).copy()
    n_merges = k_leaf - k_req
    parent = list(range(k_leaf + len(linkage)))
    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for step in range(min(n_merges, len(linkage))):
        u = int(linkage[step, 0])
        v = int(linkage[step, 1])
        new_id = k_leaf + step
        parent[find(u)] = new_id
        parent[find(v)] = new_id
    roots = [find(i) for i in range(k_leaf)]
    uniq = {}
    leaf_map = np.empty(k_leaf, dtype=np.int32)
    for i, r in enumerate(roots):
        if r not in uniq:
            uniq[r] = len(uniq)
        leaf_map[i] = uniq[r]
    return leaf_map[np.asarray(codes, dtype=np.int32)]


def cut(
    adata: Any,
    n_clusters: int,
    *,
    key: str = "fissure",
    key_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[Any]:
    """Slice a coarser hierarchy level directly from ``adata.uns[key]['linkage']`` without refitting."""
    target = (adata.to_memory() if getattr(adata, "isbacked", False) else adata.copy()) if copy else adata
    if key not in target.obs or key not in target.uns:
        raise KeyError(f"FISSURE results for key {key!r} not found in adata.obs/adata.uns.")
    meta = target.uns[key]
    if "restrict_to_key" in meta.get("params", {}):
        raise ValueError(f"tl.cut() requires a full-atlas hierarchy, not a restrict_to subclustering ({key!r}).")
    linkage = np.asarray(meta["linkage"], dtype=np.float64)
    k_leaf = int(meta["n_clusters"])
    obs_col = target.obs[key]
    if hasattr(obs_col, "cat"):
        codes = np.asarray(obs_col.cat.codes, dtype=np.int32)
    else:
        codes = np.asarray([int(x) for x in obs_col], dtype=np.int32)
    if (codes < 0).any() or int(codes.max(initial=-1)) >= k_leaf:
        raise ValueError(f"obs[{key!r}] labels are not integer cluster codes in 0..{k_leaf - 1}.")
    cut_codes = _linkage_cut_codes(codes, linkage, n_clusters, k_leaf)
    out_key = key_added or f"{key}_{int(n_clusters)}"
    target.obs[out_key] = _categorical(cut_codes, int(n_clusters))
    return target if copy else None


def dendrogram(
    adata: Any,
    *,
    key: str = "fissure",
    key_added: Optional[str] = None,
    copy: bool = False,
) -> Optional[Any]:
    """Export FISSURE's stored linkage into Scanpy's ``uns['dendrogram_<key>']`` schema."""
    target = (adata.to_memory() if getattr(adata, "isbacked", False) else adata.copy()) if copy else adata
    if key not in target.uns or "linkage" not in target.uns[key]:
        raise KeyError(f"FISSURE linkage for key {key!r} not found in adata.uns.")
    from scipy.cluster.hierarchy import dendrogram as _scipy_dendrogram

    meta = target.uns[key]
    if "restrict_to_key" in meta.get("params", {}):
        raise ValueError(f"tl.dendrogram() requires a full-atlas hierarchy, not a restrict_to subclustering ({key!r}).")
    Z = np.asarray(meta["linkage"], dtype=np.float64)
    k_leaf = int(meta["n_clusters"])
    cats = [str(i) for i in range(k_leaf)]
    if k_leaf <= 1 or len(Z) == 0:
        idx_order = list(range(k_leaf))
        dinfo = {"icoord": [], "dcoord": [], "ivl": cats, "leaves": idx_order}
    else:
        Z_sc = Z.copy()
        leaf_cnt = {i: 1.0 for i in range(k_leaf)}
        for step in range(len(Z_sc)):
            u, v = int(Z_sc[step, 0]), int(Z_sc[step, 1])
            c_new = leaf_cnt.get(u, 1.0) + leaf_cnt.get(v, 1.0)
            leaf_cnt[k_leaf + step] = c_new
            Z_sc[step, 3] = c_new
            if step > 0 and Z_sc[step, 2] < Z_sc[step - 1, 2]:
                Z_sc[step, 2] = Z_sc[step - 1, 2]
        dinfo = _scipy_dendrogram(Z_sc, labels=cats, no_plot=True)
        idx_order = [int(i) for i in dinfo["leaves"]]
    out_key = key_added or f"dendrogram_{key}"
    target.uns[out_key] = {
        "linkage": Z,
        "groupby": [key],
        "categories_ordered": [cats[i] for i in idx_order],
        "categories_idx_ordered": np.asarray(idx_order, dtype=np.int32),
        "dendrogram_info": {
            "icoord": np.asarray(dinfo["icoord"], dtype=np.float64),
            "dcoord": np.asarray(dinfo["dcoord"], dtype=np.float64),
            "ivl": np.asarray(dinfo["ivl"], dtype=str),
            "leaves": np.asarray(idx_order, dtype=np.int32),
        },
    }
    return target if copy else None


def fissure(
    adata: Any,
    *,
    use_rep: Optional[str] = None,
    obsp: Optional[str] = None,
    adjacency: Optional[Any] = None,
    restrict_to: Optional[tuple] = None,
    key_added: str = "fissure",
    device: str = "auto",
    n_threads: Optional[int] = None,
    copy: bool = False,
) -> Optional[Any]:
    """
    Cluster an AnnData matrix without choosing a resolution.

    An explicit ``use_rep`` selects ``X`` or an ``obsm`` entry in full. Where
    ``X`` holds raw counts of many genes, its normalized principal components
    are clustered instead, whether it is in memory or on disk.
    Otherwise use the layer or embedding and component count recorded by
    Scanpy's neighbors, then ``X_pca`` or ``X``. Fit a new graph from the
    matrix; no Scanpy distances or connectivities enter the fit.

    Stores strictly HDF5/h5ad-serializable data:
      - ``adata.obs[key_added]``: categorical cluster labels (``"0"``, ``"1"``, ...)
      - ``adata.uns[key_added]``: dict containing ``params``, ``n_clusters``, ``linkage``, ``stats``,
        compact frozen reference arrays, and (when ``n_candidates > n_clusters``) the site-level sub-canonical merge tree needed for ``fissure.tl.predict()`` after ``write_h5ad()``.
    """
    if obsp is not None and adjacency is not None:
        raise ValueError("Pass at most one of 'obsp' or 'adjacency'.")
    if (obsp is not None or adjacency is not None) and use_rep is not None:
        raise ValueError("Cannot combine 'use_rep' with 'obsp' or 'adjacency'.")
    _guard_backed_readonly(adata, copy)
    from_pbx = is_pbx_source(adata)
    pbx_ref_spec = None
    if from_pbx:
        pbx_file_id, pbx_shared_id = read_pbx_identity(adata)
        target = read_pbx(adata, as_anndata=True, load_counts=True)
        if ((use_rep is None and "X_latent" not in target.obsm) or use_rep == "X") and target.n_vars > _PBX_PCA_DIM_THRESHOLD and target.n_obs > 2:
            g_names = list(target.var["gene_name"].astype(str)) if "gene_name" in target.var else [str(v) for v in target.var_names]
            g_ids = [str(v) for v in target.var_names]
            Z_pca, pbx_ref_spec = fit_pbx_counts_pca(target.X, g_names, g_ids, file_id=pbx_file_id)
            target.obsm["X_pca"] = Z_pca
            source = _representation(target, "X_pca")
        else:
            source = _representation(target, use_rep)
            if source["use_rep"] == "X_latent":
                pbx_ref_spec = {
                    "rep": "latent",
                    "file_id": pbx_file_id,
                    "shared_latent_id": pbx_shared_id,
                    "n_features": int(target.obsm["X_latent"].shape[1]),
                }
            elif source["use_rep"] == "X":
                g_names = list(target.var["gene_name"].astype(str)) if "gene_name" in target.var else [str(v) for v in target.var_names]
                g_ids = [str(v) for v in target.var_names]
                from scipy import sparse

                X_cur = target.X
                impute_raw = None
                if sparse.issparse(X_cur) and X_cur.data.size and not np.isfinite(X_cur.data).all():
                    M = X_cur.toarray().astype(np.float64)
                    impute_raw = np.zeros(M.shape[1], dtype=np.float64)
                    for j in range(M.shape[1]):
                        fm = np.isfinite(M[:, j])
                        mu_j = float(M[fm, j].mean()) if fm.any() else 0.0
                        impute_raw[j] = mu_j
                        M[~fm, j] = mu_j
                    target.X = sparse.csr_matrix(M.astype(np.float32))
                elif not sparse.issparse(X_cur) and not np.isfinite(np.asarray(X_cur)).all():
                    M = np.asarray(X_cur, dtype=np.float64).copy()
                    impute_raw = np.zeros(M.shape[1], dtype=np.float64)
                    for j in range(M.shape[1]):
                        fm = np.isfinite(M[:, j])
                        mu_j = float(M[fm, j].mean()) if fm.any() else 0.0
                        impute_raw[j] = mu_j
                        M[~fm, j] = mu_j
                    target.X = M.astype(np.float32)
                pbx_ref_spec = {
                    "rep": "counts_raw",
                    "file_id": pbx_file_id,
                    "shared_latent_id": "",
                    "gene_names": np.asarray(g_names, dtype=str),
                    "gene_ids": np.asarray(g_ids, dtype=str),
                    "n_features": int(target.n_vars),
                }
                if impute_raw is not None:
                    pbx_ref_spec["impute_mean"] = impute_raw
    else:
        if copy and getattr(adata, "isbacked", False) and obsp is None and adjacency is None and restrict_to is None:
            if _reads_counts(adata, use_rep):
                import anndata as _ad
                Z_pca, pbx_ref_spec = _counts_pca(adata)
                obsm_light = {k: np.asarray(adata.obsm[k]) for k in adata.obsm.keys()}
                use_rep = "X_pca" if "X_pca" not in obsm_light else "X_counts_pca"
                obsm_light[use_rep] = Z_pca
                target = _ad.AnnData(obs=adata.obs.copy(), var=adata.var.copy(), obsm=obsm_light)
            else:
                target = adata.to_memory()
        else:
            target = (adata.to_memory() if getattr(adata, "isbacked", False) else adata.copy()) if copy else adata
        if restrict_to is not None:
            if not isinstance(restrict_to, (tuple, list)) or len(restrict_to) != 2:
                raise ValueError("restrict_to must be a (obs_key, categories) 2-tuple.")
            r_key, r_cats = restrict_to
            if r_key not in target.obs:
                raise KeyError(f"restrict_to column {r_key!r} not found in adata.obs.")
            cat_set = {str(c) for c in ([r_cats] if isinstance(r_cats, str) else r_cats)}
            base_str = target.obs[r_key].astype(str).to_numpy()
            mask = np.asarray([s in cat_set for s in base_str], dtype=bool)
            if not np.any(mask):
                raise ValueError(f"restrict_to={restrict_to!r} matched 0 observations.")
            sub_idx = np.flatnonzero(mask)
            if obsp is not None or adjacency is not None:
                A_full = target.obsp[obsp] if obsp is not None else adjacency
                A_sub = A_full[sub_idx][:, sub_idx]
                sub_model = Fissure(device=device, n_threads=n_threads).fit_graph(A_sub)
                src_params = {"obsp": str(obsp)} if obsp is not None else {"adjacency": "custom"}
            else:
                sub_adata = target[mask].copy()
                src_sub = _representation(sub_adata, use_rep)
                if _reads_counts(sub_adata, use_rep):
                    X_sub, _ = _counts_pca(sub_adata)
                else:
                    X_sub = _extract_matrix(sub_adata, src_sub)
                sub_model = Fissure(device=device, n_threads=n_threads).fit(X_sub)
                src_params = src_sub
            out_labels = base_str.copy()
            for pos, lab in zip(sub_idx, sub_model.labels_):
                out_labels[pos] = f"{base_str[pos]},{int(lab)}"
            try:
                import pandas as pd
                cats_ordered = sorted(set(out_labels.tolist()))
                target.obs[key_added] = pd.Categorical(out_labels, categories=cats_ordered)
            except ImportError:
                target.obs[key_added] = out_labels
            target.uns[key_added] = {
                "n_clusters": int(len(set(out_labels.tolist()))),
                "sub_n_clusters": int(sub_model.n_clusters_),
                "linkage": np.asarray(sub_model.linkage_, dtype=np.float64),
                "stats": {str(k): int(v) for k, v in sub_model.stats_.items()},
                "params": {
                    "device": str(device),
                    "restrict_to_key": str(r_key),
                    "restrict_to_categories": np.asarray(sorted(cat_set), dtype=str),
                    **src_params,
                },
            }
            return target if copy else None

        if obsp is not None or adjacency is not None:
            if obsp is not None and obsp not in getattr(target, "obsp", {}):
                raise KeyError(f"Graph key {obsp!r} not found in adata.obsp.")
            A = target.obsp[obsp] if obsp is not None else adjacency
            if getattr(A, "shape", (0, 0))[0] != target.n_obs:
                raise ValueError(f"Adjacency shape {getattr(A, 'shape', None)} does not match adata.n_obs={target.n_obs}.")
            model = Fissure(device=device, n_threads=n_threads).fit_graph(A)
            target.obs[key_added] = _categorical(model.labels_, model.n_clusters_)
            target.uns[key_added] = {
                "n_clusters": int(model.n_clusters_),
                "linkage": np.asarray(model.linkage_, dtype=np.float64),
                "stats": {str(k): int(v) for k, v in model.stats_.items()},
                "params": {"device": str(device), **({"obsp": str(obsp)} if obsp is not None else {"adjacency": "custom"})},
            }
            return target if copy else None

        source = _representation(target, use_rep)
        if use_rep is None and source.get("use_rep") == "X":
            _guard_backed_readonly(target, copy, matrix=target.X)
        if _reads_counts(target, use_rep):
            source = {"use_rep": "X_pca" if "X_pca" not in target.obsm else "X_counts_pca"}
            target.obsm[source["use_rep"]], pbx_ref_spec = _counts_pca(target)
        pbx_uns = target.uns.get("pbx") if isinstance(target.uns, dict) else None
        if isinstance(pbx_uns, dict) and pbx_uns.get("file_id") and source["use_rep"] == "X_latent":
            pbx_ref_spec = {
                "rep": "latent",
                "file_id": str(pbx_uns["file_id"]),
                "shared_latent_id": str(pbx_uns.get("shared_latent_id", "")),
                "n_features": int(target.obsm["X_latent"].shape[1]),
            }
    X = _extract_matrix(target, source)
    _guard_backed_readonly(target, copy, matrix=X)
    model = Fissure(device=device, n_threads=n_threads).fit(X)
    x_in_dtype = np.float32 if getattr(X, "dtype", np.float64) == np.float32 else np.float64

    target.obs[key_added] = _categorical(model.labels_, model.n_clusters_)

    def _pack_model(m: Fissure) -> dict:
        payload = {
            "n_clusters": int(m.n_clusters_),
            "linkage": np.asarray(m.linkage_, dtype=np.float64),
            "stats": {str(k): int(v) for k, v in m.stats_.items()},
            "origin_ref": np.asarray(m._origin_, dtype=np.float64),
            "scale_ref": float(m._scale_),
            "mean_ref": np.asarray(m._mean_, dtype=np.float64),
            "labels_ref": np.asarray(m._labels_ref, dtype=np.int32),
            "rho_ref": np.asarray(m._rho_ref, dtype=np.float64),
            "tau2_ref": np.asarray(m._tau2_ref, dtype=np.float64),
            "k_ref": int(m._k_ref),
            "is_megascale": bool(m._is_megascale),
            "X_ref": np.asarray(m._X_ref, dtype=x_in_dtype),
            "counts_ref": m._counts_ref,
        }
        if m._candidate_joins is not None and len(m._candidate_joins):
            if m._candidate_labels_ref is not None:
                payload["candidate_labels_ref"] = np.asarray(m._candidate_labels_ref, dtype=np.int32)
            payload["candidate_joins"] = np.asarray(m._candidate_joins, dtype=np.int32)
        if m._children is not None:
            payload["cc_labels_ref"] = np.asarray(m._cc_labels_ref, dtype=np.int32)
            payload["cc_leaf_maps"] = {str(i): np.asarray(lm, dtype=np.int32) for i, lm in enumerate(m._cc_leaf_maps)}
            if m._cc_cand_maps is not None:
                payload["cc_cand_maps"] = {str(i): np.asarray(cm, dtype=np.int32) for i, cm in enumerate(m._cc_cand_maps)}
            payload["cc_children"] = {str(i): _pack_model(ch) for i, ch in enumerate(m._children)}
        return payload

    uns_payload = _pack_model(model)
    uns_payload["params"] = {"device": str(device), **source}
    if pbx_ref_spec is not None:
        uns_payload["pbx_ref"] = pbx_ref_spec

    lib, lib_source, bad_counts_layer, saw_backed = _extract_library_sizes(target)
    if lib is not None and lib_source is not None:
        uns_payload["depth_association"] = _depth_association(model, lib, lib_source)
    else:
        if bad_counts_layer:
            warnings.warn(
                "layers['counts'] contains non-integer values and was skipped for depth_association; "
                "recording source='none'.",
                UserWarning,
                stacklevel=2,
            )
        uns_payload["depth_association"] = {
            "source": "backed_skipped" if (saw_backed and not bad_counts_layer) else "none",
            "split_spearman_r": np.empty(0, dtype=np.float64),
            "cluster_eta2": 0.0,
        }

    prov = build_provenance(target, X, model.labels_, uns_payload["params"])
    uns_payload["provenance"] = prov
    uns_payload["provenance_sha256"] = prov["provenance_sha256"]
    target.uns[key_added] = uns_payload
    return target if (copy or from_pbx) else None


def _legacy_order(X: np.ndarray) -> np.ndarray:
    """Read v0.4 references in the precise order used to serialize them.

    Isolated for backwards compatibility only. New fits never run this
    historical three-coordinate PCA (or its wide-table power iteration).
    """
    N, D = X.shape
    if N <= 1:
        return np.arange(N, dtype=np.int32)
    X64 = X.astype(np.float64, copy=False)
    mean = X64.mean(axis=0)
    Xc = X64 - mean[None, :]
    n_pcs = min(3, D)
    if D <= 128:
        cov = (Xc.T @ Xc) / float(max(N, 1))
        evals, evecs = np.linalg.eigh(cov)
        V = evecs[:, ::-1][:, :n_pcs].copy()
    else:
        V = np.zeros((D, n_pcs), dtype=np.float64)
        for j in range(n_pcs):
            v = np.cos(np.arange(1, D + 1, dtype=np.float64) * float(j + 1))
            for k in range(j):
                v -= np.dot(v, V[:, k]) * V[:, k]
            nv = float(np.linalg.norm(v))
            v = v / nv if nv > 1e-12 else np.eye(D, dtype=np.float64)[j]
            for _ in range(12):
                v = Xc.T @ (Xc @ v)
                for k in range(j):
                    v -= np.dot(v, V[:, k]) * V[:, k]
                nv = float(np.linalg.norm(v))
                if nv <= 1e-15:
                    break
                v /= nv
            V[:, j] = v

    for j in range(n_pcs):
        col = V[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V[:, j] = -col

    proj = Xc @ V
    # Deterministic lexicographic sort (primary = PC1, tie-breakers = PC2, PC3, norm^2)
    n2 = np.sum(Xc * Xc, axis=1)
    keys = [n2] + [proj[:, j] for j in range(n_pcs - 1, -1, -1)]
    return np.lexsort(tuple(keys)).astype(np.int32)


def _reconstruct_predictor(ref: Any, key_ref: str, device: str = "auto") -> Fissure:
    """Reconstruct a frozen Fissure predictor from an AnnData object (works after h5ad round-trip)."""
    if isinstance(ref, Fissure):
        return ref
    if not (hasattr(ref, "uns") and key_ref in ref.uns):
        raise ValueError("`ref` must be a fitted Fissure instance or an AnnData fitted with fissure.tl.fissure.")
    meta = ref.uns[key_ref]
    if "mean_ref" not in meta:
        raise ValueError(f"adata.uns[{key_ref!r}] lacks feature reference coordinates (fitted via graph or restrict_to); tl.predict() requires a full feature-space fit.")
    model = Fissure(device=device)
    model._device_resolved_ = resolve_device(device)
    model.n_clusters_ = int(meta["n_clusters"])
    model.linkage_ = np.asarray(meta["linkage"], dtype=np.float64)
    model.stats_ = {str(k): int(v) for k, v in meta["stats"].items()}
    model._mean_ = np.asarray(meta["mean_ref"], dtype=np.float64)
    model._origin_ = np.asarray(meta.get("origin_ref", np.zeros_like(model._mean_)))
    model._scale_ = float(meta.get("scale_ref", 1.0))
    model._labels_ref = np.asarray(meta["labels_ref"], dtype=np.int32)
    model._counts_ref = np.asarray(meta.get("counts_ref", np.ones(len(model._labels_ref))), dtype=np.int64)
    model._rho_ref = np.asarray(meta["rho_ref"], dtype=np.float64)
    model._tau2_ref = np.asarray(meta["tau2_ref"], dtype=np.float64)
    model._k_ref = int(meta["k_ref"])
    model._is_megascale = bool(meta["is_megascale"])
    if "candidate_joins" in meta:
        model._candidate_joins = np.asarray(meta["candidate_joins"], dtype=np.int32)
        if "candidate_labels_ref" in meta:
            model._candidate_labels_ref = np.asarray(meta["candidate_labels_ref"], dtype=np.int32)
    if "cc_children" in meta:
        def _unpack_child(cm: dict) -> Fissure:
            ch = Fissure(device=device)
            ch._device_resolved_ = model._device_resolved_
            ch.n_clusters_ = int(cm["n_clusters"])
            ch.linkage_ = np.asarray(cm["linkage"], dtype=np.float64)
            ch.stats_ = {str(k): int(v) for k, v in cm["stats"].items()}
            ch._mean_ = np.asarray(cm["mean_ref"], dtype=np.float64)
            ch._origin_ = np.asarray(cm.get("origin_ref", np.zeros_like(ch._mean_)), dtype=np.float64)
            ch._scale_ = float(cm.get("scale_ref", 1.0))
            ch._labels_ref = np.asarray(cm["labels_ref"], dtype=np.int32)
            ch._counts_ref = np.asarray(cm.get("counts_ref", np.ones(len(ch._labels_ref))), dtype=np.int64)
            ch._rho_ref = np.asarray(cm["rho_ref"], dtype=np.float64)
            ch._tau2_ref = np.asarray(cm["tau2_ref"], dtype=np.float64)
            ch._k_ref = int(cm["k_ref"])
            ch._is_megascale = bool(cm["is_megascale"])
            ch._X_ref = np.ascontiguousarray(cm["X_ref"], dtype=np.float64)
            if "candidate_joins" in cm:
                ch._candidate_joins = np.asarray(cm["candidate_joins"], dtype=np.int32)
                if "candidate_labels_ref" in cm:
                    ch._candidate_labels_ref = np.asarray(cm["candidate_labels_ref"], dtype=np.int32)
            if "cc_children" in cm:
                n_ch = len(cm["cc_children"])
                ch._cc_labels_ref = np.asarray(cm["cc_labels_ref"], dtype=np.int32)
                ch._cc_leaf_maps = [np.asarray(cm["cc_leaf_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
                if "cc_cand_maps" in cm:
                    ch._cc_cand_maps = [np.asarray(cm["cc_cand_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
                ch._children = [_unpack_child(cm["cc_children"][str(i)]) for i in range(n_ch)]
            return ch

        n_ch = len(meta["cc_children"])
        model._cc_labels_ref = np.asarray(meta["cc_labels_ref"], dtype=np.int32)
        model._cc_leaf_maps = [np.asarray(meta["cc_leaf_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
        if "cc_cand_maps" in meta:
            model._cc_cand_maps = [np.asarray(meta["cc_cand_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
        model._children = [_unpack_child(meta["cc_children"][str(i)]) for i in range(n_ch)]
    if "X_ref" in meta:
        if len(ref.obs) != model.stats_.get("n_observations", len(ref.obs)):
            raise ValueError("Reference AnnData shape does not match fitted Fissure metadata; refit this subset.")
        model._X_ref = np.ascontiguousarray(meta["X_ref"], dtype=np.float64)
    else:
        X_raw = _extract_matrix(ref, meta["params"])
        if hasattr(X_raw, "toarray"):
            X_raw = X_raw.toarray()
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if X_raw.shape[0] != len(model._labels_ref) or X_raw.shape[1] != model._mean_.shape[0]:
            raise ValueError(
                f"Reference AnnData shape {X_raw.shape} does not match fitted Fissure metadata "
                f"in uns[{key_ref!r}] ({len(model._labels_ref)}, {model._mean_.shape[0]}); "
                "pass the full fitted reference or refit this subset."
            )
        # v0.4.x saved neither the small reference nor the row order.
        X_c = (X_raw.astype(np.float32) - model._mean_).astype(np.float32)
        canon_ord = _legacy_order(X_c)
        model._X_ref = np.ascontiguousarray(X_c[canon_ord], dtype=np.float64)
    # The display column in obs can be renamed, relabelled or removed.
    # The stored assignments, not display strings, define the reference.
    return model


def check_components(new: Any, ref: Any, values: np.ndarray) -> None:
    """Refuse principal components that the new cells computed for themselves.

    They have the name of the reference's but other axes. ``varm["PCs"]`` tells
    where both tables have it. It can be left over from before the cells were
    projected onto the reference: their own components have a mean of zero,
    which projected cells miss by about a standard error.
    """
    if "PCs" not in new.varm or "PCs" not in ref.varm:
        return
    genes, at_new, at_ref = np.intersect1d(np.asarray(new.var_names, str), np.asarray(ref.var_names, str), return_indices=True)
    values = np.asarray(values, np.float64)
    if not len(genes) or len(values) < 2:
        return
    own, theirs = np.asarray(new.varm["PCs"]), np.asarray(ref.varm["PCs"])
    k = min(own.shape[1], theirs.shape[1], values.shape[1])
    own, theirs = own[at_new, :k], theirs[at_ref, :k]
    rounding = float(np.sqrt(np.finfo(np.float32).eps))
    if np.abs(own - theirs).max() <= rounding * np.abs(theirs).max():
        return
    variance = values.var(axis=0)
    varies = variance > 0.0
    if varies.any() and np.mean(len(values) * values.mean(axis=0)[varies] ** 2 / variance[varies]) <= rounding:
        raise ValueError(
            "The new cells have principal components of their own: varm['PCs'] differs from the reference's. "
            "Project them onto the reference first, for example with scanpy.tl.ingest(new, ref, embedding_method='pca')."
        )


def predict(
    adata_new: Any,
    ref: Any,
    *,
    use_rep: Optional[str] = None,
    key_ref: str = "fissure",
    key_added: str = "fissure",
    n_clusters: Optional[int] = None,
    device: str = "auto",
    copy: bool = False,
) -> Optional[Any]:
    """
    Transfer labels from a fitted model or a saved AnnData reference.

    An AnnData reference fixes the query matrix and component count unless
    ``use_rep`` explicitly selects a different matrix in the same coordinates.
    A reference fitted on raw counts places the raw counts of the new cells,
    whatever components of their own these already have.

    Writes predicted labels to ``adata_new.obs[key_added]``, confidence (max normalized affinity) to
    ``adata_new.obs[f'{key_added}_confidence']``, and OOD novelty score to
    ``adata_new.obs[f'{key_added}_novelty']``.
    """
    from_pbx = is_pbx_source(adata_new)
    q_file_id, q_shared_id = read_pbx_identity(adata_new) if from_pbx else ("", "")
    if from_pbx:
        target = read_pbx(adata_new, as_anndata=True, load_counts=True)
    elif copy:
        target = adata_new.to_memory() if getattr(adata_new, "isbacked", False) else adata_new.copy()
    else:
        target = adata_new
    if not from_pbx and isinstance(getattr(target, "uns", None), dict):
        q_pbx = target.uns.get("pbx")
        if isinstance(q_pbx, dict) and q_pbx.get("file_id"):
            q_file_id = str(q_pbx["file_id"])
            q_shared_id = str(q_pbx.get("shared_latent_id", ""))
    model = _reconstruct_predictor(ref, key_ref=key_ref, device=device)

    ref_pbx = getattr(ref, "_pbx_ref", None) if isinstance(ref, Fissure) else ref.uns.get(key_ref, {}).get("pbx_ref")
    if use_rep is None and not isinstance(ref, Fissure):
        source = ref.uns[key_ref]["params"]
    else:
        source = _representation(target, use_rep)

    if ref_pbx is not None and str(ref_pbx.get("rep", "")) == "latent" and (source.get("use_rep") == "X_latent" or use_rep is None):
        if "X_latent" not in target.obsm:
            raise ValueError("Reference was fitted on PBX 'latent' coordinates, but query has no 'X_latent' representation.")
        check_pbx_latent_compatibility(q_file_id, q_shared_id, ref_pbx)
        X_new = _extract_matrix(target, source)
    elif ref_pbx is not None and use_rep is None and (
        from_pbx
        or str(ref_pbx.get("rep", "")) == "counts_raw"
        or str(ref_pbx.get("rep", "")) == "counts_pca"
        # Components that the query made from its own counts have the same name but other axes.
        and (source.get("use_rep") not in target.obsm or target.X is not None and (_is_count_table(target.X) or is_logged(target)))
    ):
        rrep = str(ref_pbx.get("rep", ""))
        if rrep == "latent":
            if "X_latent" not in target.obsm:
                raise ValueError("Reference was fitted on PBX 'latent' coordinates, but query .pbx has no 'latent' block.")
            check_pbx_latent_compatibility(q_file_id, q_shared_id, ref_pbx)
            X_new = _extract_matrix(target, source)
        elif rrep == "counts_pca":
            g_names = list(target.var["gene_name"].astype(str)) if "gene_name" in target.var else [str(v) for v in target.var_names]
            g_ids = [str(v) for v in target.var_names]
            X_new = transform_pbx_counts_pca(target.X if from_pbx else counts_of(target, ref_pbx), g_names, g_ids, ref_pbx, query_file_id=q_file_id)
            name = "X_counts_pca" if source.get("use_rep") == "X_counts_pca" else "X_pca"
            if name not in target.obsm:
                target.obsm[name] = X_new
        elif rrep == "counts_raw":
            g_names = list(target.var["gene_name"].astype(str)) if "gene_name" in target.var else [str(v) for v in target.var_names]
            g_ids = [str(v) for v in target.var_names]
            X_new = align_pbx_counts_raw(target.X, g_names, g_ids, ref_pbx, query_file_id=q_file_id)
        else:
            X_new = _extract_matrix(target, source)
    else:
        X_new = _extract_matrix(target, source)
        if not isinstance(ref, Fissure) and use_rep is None and ("layer" in source or source.get("use_rep") == "X"):
            X_new = in_gene_order(X_new, target.var_names, ref.var_names)
        if not isinstance(ref, Fissure) and source.get("use_rep") == ref.uns[key_ref]["params"].get("use_rep") == "X_pca":
            check_components(target, ref, X_new)
    pred, conf, novelty, n_cats = model._transfer_cut(X_new, n_clusters)
    target.obs[key_added] = _categorical(pred, n_cats)
    target.obs[f"{key_added}_confidence"] = conf.astype(np.float32)
    target.obs[f"{key_added}_novelty"] = novelty
    return target if (copy or from_pbx) else None
