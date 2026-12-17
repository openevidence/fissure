"""Drop-in Scanpy-style AnnData interface for FISSURE (HDF5/h5ad-safe, zero hard scanpy/anndata dependency)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._core import Fissure
from ._graph import canonical_row_order
from ._knn import resolve_device


def _extract_matrix(adata: Any, use_rep: Optional[str] = None) -> np.ndarray:
    """Extract dense float32 representation from an AnnData-like object without importing anndata."""
    if use_rep is not None:
        if use_rep == "X":
            X = adata.X
        elif hasattr(adata, "obsm") and use_rep in adata.obsm:
            X = adata.obsm[use_rep]
        else:
            raise KeyError(f"Representation '{use_rep}' not found in adata.obsm.")
    else:
        if hasattr(adata, "obsm") and "X_pca" in adata.obsm:
            X = adata.obsm["X_pca"]
        else:
            X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.ascontiguousarray(np.asarray(X), dtype=np.float32)


def fissure(
    adata: Any,
    *,
    use_rep: Optional[str] = None,
    key_added: str = "fissure",
    device: str = "auto",
    copy: bool = False,
) -> Optional[Any]:
    """
    Drop-in replacement for ``sc.tl.leiden(adata)`` with zero resolution parameter.

    Stores strictly HDF5/h5ad-serializable data:
      - ``adata.obs[key_added]``: categorical cluster labels (``"0"``, ``"1"``, ...)
      - ``adata.uns[key_added]``: dict containing ``params``, ``n_clusters``, ``linkage``, ``stats``,
        and compact frozen reference arrays needed for ``fissure.tl.predict()`` after ``write_h5ad()``.
    """
    target = adata.copy() if copy else adata
    rep_used = use_rep or ("X_pca" if (hasattr(target, "obsm") and "X_pca" in target.obsm) else "X")
    X = _extract_matrix(target, use_rep=rep_used)
    model = Fissure(device=device).fit(X)

    str_labels = np.array([str(int(c)) for c in model.labels_], dtype=object)
    try:
        import pandas as pd
        cats = [str(c) for c in range(model.n_clusters_)]
        target.obs[key_added] = pd.Categorical(str_labels, categories=cats)
    except Exception:
        target.obs[key_added] = str_labels

    uns_payload = {
        "params": {"device": str(device), "use_rep": str(rep_used)},
        "n_clusters": int(model.n_clusters_),
        "linkage": np.asarray(model.linkage_, dtype=np.float64),
        "stats": {str(k): int(v) for k, v in model.stats_.items()},
        "mean_ref": np.asarray(model._mean_, dtype=np.float64),
        "labels_ref": np.asarray(model._labels_ref, dtype=np.int32),
        "rho_ref": np.asarray(model._rho_ref, dtype=np.float64),
        "tau2_ref": np.asarray(model._tau2_ref, dtype=np.float64),
        "k_ref": int(model._k_ref),
        "is_megascale": bool(model._is_megascale),
    }
    if model._is_megascale:
        uns_payload["X_ref"] = np.asarray(model._X_ref, dtype=np.float32)

    target.uns[key_added] = uns_payload
    return target if copy else None


def _reconstruct_predictor(ref: Any, key_ref: str, device: str = "auto") -> Fissure:
    """Reconstruct a frozen Fissure predictor from an AnnData object (works after h5ad round-trip)."""
    if isinstance(ref, Fissure):
        return ref
    if not (hasattr(ref, "uns") and key_ref in ref.uns):
        raise ValueError("`ref` must be a fitted Fissure instance or an AnnData fitted with fissure.tl.fissure.")
    meta = ref.uns[key_ref]
    model = Fissure(device=device)
    model._device_resolved_ = resolve_device(device)
    model.n_clusters_ = int(meta["n_clusters"])
    model.linkage_ = np.asarray(meta["linkage"], dtype=np.float64)
    model.stats_ = {str(k): int(v) for k, v in meta["stats"].items()}
    model._mean_ = np.asarray(meta["mean_ref"], dtype=np.float64)
    model._labels_ref = np.asarray(meta["labels_ref"], dtype=np.int32)
    model._rho_ref = np.asarray(meta["rho_ref"], dtype=np.float64)
    model._tau2_ref = np.asarray(meta["tau2_ref"], dtype=np.float64)
    model._k_ref = int(meta["k_ref"])
    model._is_megascale = bool(meta["is_megascale"])
    if model._is_megascale:
        model._X_ref = np.ascontiguousarray(meta["X_ref"], dtype=np.float32)
        model.labels_ = np.asarray(ref.obs[key_ref]).astype(np.int32)
    else:
        rep_ref = str(meta["params"]["use_rep"])
        X_raw = _extract_matrix(ref, use_rep=rep_ref)
        if X_raw.shape[0] != len(model._labels_ref) or X_raw.shape[1] != model._mean_.shape[0]:
            raise ValueError(
                f"Reference AnnData shape {X_raw.shape} does not match fitted Fissure metadata "
                f"in uns[{key_ref!r}] ({len(model._labels_ref)}, {model._mean_.shape[0]}); "
                "pass the full fitted reference or refit this subset."
            )
        X_c = (X_raw.astype(np.float64) - model._mean_[None, :]).astype(np.float32)
        canon_ord = canonical_row_order(X_c)
        model._X_ref = np.ascontiguousarray(X_c[canon_ord], dtype=np.float32)
        model.labels_ = np.asarray(ref.obs[key_ref]).astype(np.int32)
    return model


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
    Online cluster transfer onto an unseen AnnData object (works before and after h5ad save/load).

    Writes predicted labels to ``adata_new.obs[key_added]``, confidence (max normalized affinity) to
    ``adata_new.obs[f'{key_added}_confidence']``, and OOD novelty score to
    ``adata_new.obs[f'{key_added}_novelty']``.
    """
    target = adata_new.copy() if copy else adata_new
    model = _reconstruct_predictor(ref, key_ref=key_ref, device=device)

    rep_q = use_rep
    if rep_q is None and not isinstance(ref, Fissure) and key_ref in ref.uns:
        rep_q = str(ref.uns[key_ref]["params"]["use_rep"])
    X_new = _extract_matrix(target, use_rep=rep_q)
    probs, novelty = model.predict_proba(X_new)
    leaf_pred = np.argmax(probs, axis=1).astype(np.int32)
    if n_clusters is not None and 1 <= n_clusters < model.n_clusters_:
        leaf_map = model._leaf_to_coarse_map(n_clusters)
        pred = leaf_map[leaf_pred]
        n_cats = n_clusters
    else:
        if n_clusters is not None and n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        pred = leaf_pred
        n_cats = model.n_clusters_
    conf = np.max(probs, axis=1)

    str_labels = np.array([str(int(c)) for c in pred], dtype=object)
    try:
        import pandas as pd
        cats = [str(c) for c in range(n_cats)]
        target.obs[key_added] = pd.Categorical(str_labels, categories=cats)
    except Exception:
        target.obs[key_added] = str_labels
    target.obs[f"{key_added}_confidence"] = conf.astype(np.float32)
    target.obs[f"{key_added}_novelty"] = novelty.astype(np.float32)
    return target if copy else None
