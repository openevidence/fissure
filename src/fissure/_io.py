"""Pickle-free .npz + JSON serialization for fitted Fissure models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _serialize_tree(m, prefix: str, arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "n_clusters": int(m.n_clusters_),
        "stats": {str(k): int(v) for k, v in (m.stats_ or {}).items()},
        "scale_ref": float(getattr(m, "_scale_", 1.0)),
        "k_ref": int(getattr(m, "_k_ref", 0)),
        "is_megascale": bool(getattr(m, "_is_megascale", False)),
        "device": str(getattr(m, "device", "auto")),
        "n_threads": None if getattr(m, "n_threads", None) is None else int(m.n_threads),
        "has_graph_only": bool(getattr(m, "_graph_only", False)),
    }
    def put(name: str, val, dtype=None):
        if val is None:
            return
        arr = np.asarray(val, dtype=dtype) if dtype is not None else np.asarray(val)
        key = f"{prefix}{name}"
        arrays[key] = arr
        meta[f"arr_{name}"] = key

    put("labels", m.labels_, np.int32)
    put("linkage", m.linkage_, np.float64)
    put("origin_ref", getattr(m, "_origin_", None), np.float64)
    put("mean_ref", getattr(m, "_mean_", None), np.float64)
    put("labels_ref", getattr(m, "_labels_ref", None), np.int32)
    put("rho_ref", getattr(m, "_rho_ref", None), np.float64)
    put("tau2_ref", getattr(m, "_tau2_ref", None), np.float64)
    put("counts_ref", getattr(m, "_counts_ref", None), np.int64)
    put("candidate_labels", getattr(m, "_candidate_labels", None), np.int32)
    put("candidate_labels_ref", getattr(m, "_candidate_labels_ref", None), np.int32)
    put("candidate_joins", getattr(m, "_candidate_joins", None), np.int32)
    put("cand_margins", getattr(m, "_cand_margins_", None), np.float64)
    put("leaf_mass", getattr(m, "_leaf_mass_", None), np.float64)
    put("leaf_centres_raw", getattr(m, "_leaf_centres_raw_", None), np.float64)
    put("cand_centres_raw", getattr(m, "_cand_centres_raw_", None), np.float64)
    put("join_scores", getattr(m, "_join_scores_", None), np.float64)

    x_ref = getattr(m, "_X_ref", None)
    if x_ref is not None:
        put("X_ref", x_ref, np.float64)

    pbx_ref = getattr(m, "_pbx_ref", None)
    if isinstance(pbx_ref, dict):
        pbx_meta = {}
        for k, v in pbx_ref.items():
            if isinstance(v, np.ndarray):
                if v.dtype.kind in ("U", "S", "O"):
                    pbx_meta[k] = [str(s) for s in v.tolist()]
                else:
                    key = f"{prefix}pbx_{k}"
                    arrays[key] = np.asarray(v)
                    pbx_meta[k] = {"__arr__": key}
            else:
                pbx_meta[k] = v
        meta["pbx_ref"] = pbx_meta

    children = getattr(m, "_children", None)
    if children is not None:
        put("cc_labels_ref", getattr(m, "_cc_labels_ref", None), np.int32)
        leaf_maps = getattr(m, "_cc_leaf_maps", None) or []
        cand_maps = getattr(m, "_cc_cand_maps", None)
        for i, lm in enumerate(leaf_maps):
            put(f"cc_leaf_map_{i}", lm, np.int32)
        meta["n_cc_leaf_maps"] = len(leaf_maps)
        if cand_maps is not None:
            for i, cm in enumerate(cand_maps):
                put(f"cc_cand_map_{i}", cm, np.int32)
            meta["n_cc_cand_maps"] = len(cand_maps)
        meta["children"] = [_serialize_tree(ch, f"{prefix}ch{i}_", arrays) for i, ch in enumerate(children)]
    return meta


def _deserialize_tree(cls, meta: Dict[str, Any], npz, *, device=None, n_threads=None):
    dev = meta.get("device", "auto") if device is None else device
    nt = meta.get("n_threads", None) if n_threads is None else n_threads
    m = cls(device=dev, n_threads=nt)
    try:
        from ._native._device import resolve_device
    except Exception:
        from ._knn import resolve_device
    m._device_resolved_ = resolve_device(dev)
    m.n_clusters_ = int(meta["n_clusters"])
    m.stats_ = {str(k): int(v) for k, v in meta.get("stats", {}).items()}
    m._scale_ = float(meta.get("scale_ref", 1.0))
    m._k_ref = int(meta.get("k_ref", 0))
    m._is_megascale = bool(meta.get("is_megascale", False))
    m._graph_only = bool(meta.get("has_graph_only", False))

    def get(name: str, dtype=None):
        key = meta.get(f"arr_{name}")
        if not key or key not in npz:
            return None
        arr = npz[key]
        return np.ascontiguousarray(arr, dtype=dtype) if dtype is not None else np.array(arr, copy=True)

    m.labels_ = get("labels", np.int32)
    m.linkage_ = get("linkage", np.float64)
    m._origin_ = get("origin_ref", np.float64)
    m._mean_ = get("mean_ref", np.float64)
    m._labels_ref = get("labels_ref", np.int32)
    m._rho_ref = get("rho_ref", np.float64)
    m._tau2_ref = get("tau2_ref", np.float64)
    m._counts_ref = get("counts_ref", np.int64)
    m._candidate_labels = get("candidate_labels", np.int32)
    m._candidate_labels_ref = get("candidate_labels_ref", np.int32)
    m._candidate_joins = get("candidate_joins", np.int32)
    m._cand_margins_ = get("cand_margins", np.float64)
    m._leaf_mass_ = get("leaf_mass", np.float64)
    m._leaf_centres_raw_ = get("leaf_centres_raw", np.float64)
    m._cand_centres_raw_ = get("cand_centres_raw", np.float64)
    m._join_scores_ = get("join_scores", np.float64)
    x_ref = get("X_ref", np.float64)
    if x_ref is not None:
        m._X_ref = x_ref

    pbx_meta = meta.get("pbx_ref")
    if isinstance(pbx_meta, dict):
        pbx_out = {}
        for k, v in pbx_meta.items():
            if isinstance(v, dict) and "__arr__" in v:
                pbx_out[k] = np.array(npz[v["__arr__"]], copy=True)
            elif k in ("gene_names", "gene_ids") and isinstance(v, list):
                pbx_out[k] = np.asarray(v, dtype=str)
            else:
                pbx_out[k] = v
        m._pbx_ref = pbx_out

    if "children" in meta:
        m._cc_labels_ref = get("cc_labels_ref", np.int32)
        n_lm = int(meta.get("n_cc_leaf_maps", 0))
        m._cc_leaf_maps = [get(f"cc_leaf_map_{i}", np.int32) for i in range(n_lm)]
        if "n_cc_cand_maps" in meta:
            n_cm = int(meta["n_cc_cand_maps"])
            m._cc_cand_maps = [get(f"cc_cand_map_{i}", np.int32) for i in range(n_cm)]
        m._children = [_deserialize_tree(cls, cm, npz, device=dev, n_threads=nt) for cm in meta["children"]]
    return m


def save_model(model, path) -> Path:
    """Save a fitted Fissure model to a pickle-free `.npz` archive with JSON metadata."""
    if model.labels_ is None:
        raise RuntimeError("Cannot save an unfitted Fissure model.")
    p = Path(path)
    if p.suffix.lower() != ".npz":
        p = p.with_suffix(p.suffix + ".npz") if p.suffix else p.with_suffix(".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    meta = {"format": "fissure_model_v1", "root": _serialize_tree(model, "r_", arrays)}
    meta_bytes = np.frombuffer(json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)
    arrays["__meta_json__"] = meta_bytes
    with open(p, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    return p


def load_model(cls, path, *, device=None, n_threads=None):
    """Load a Fissure model saved by `Fissure.save()` without pickle (`allow_pickle=False`)."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as npz:
        if "__meta_json__" not in npz:
            raise ValueError(f"{p} is not a valid Fissure model archive.")
        meta = json.loads(bytes(npz["__meta_json__"].tolist()).decode("utf-8"))
        if meta.get("format") != "fissure_model_v1":
            raise ValueError(f"Unsupported Fissure model archive format: {meta.get('format')!r}.")
        return _deserialize_tree(cls, meta["root"], npz, device=device, n_threads=n_threads)
