"""Command-line interface for FISSURE (`fissure input.pbx -o labels.tsv` / `fissure in.h5ad -o out.h5ad`)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import Fissure, __version__
from ._pbx import _PBX_PCA_DIM_THRESHOLD, PbxReader, fit_pbx_counts_pca, fit_streamed_counts_pca, is_pbx_source, load_pbx_matrix_with_ref

_AUTO_REPS = ("X_ventris", "X_scVI", "X_pca_harmony", "X_meniscus", "X_integrated", "X_pca")
_STREAM_CHUNK = 65536


def _select_anndata_matrix(adata: Any, rep: str):
    if rep == "auto":
        for cand in _AUTO_REPS:
            if cand in adata.obsm:
                return adata.obsm[cand]
        if "X_latent" in adata.obsm and ("pbx" in adata.uns or "panbiota" in adata.uns):
            return adata.obsm["X_latent"]
        if adata.n_vars > _PBX_PCA_DIM_THRESHOLD and adata.n_obs > 2:
            g_names = [str(v) for v in adata.var_names]
            Z_pca, _ = fit_pbx_counts_pca(adata.X, g_names, g_names)
            return Z_pca
        return adata.X
    if rep == "counts":
        if adata.n_vars > _PBX_PCA_DIM_THRESHOLD and adata.n_obs > 2:
            g_names = [str(v) for v in adata.var_names]
            Z_pca, _ = fit_pbx_counts_pca(adata.X, g_names, g_names)
            return Z_pca
        return adata.X
    if rep == "X":
        return adata.X
    if rep in adata.obsm:
        return adata.obsm[rep]
    raise KeyError(f"Representation {rep!r} not found in AnnData.")


def _load_cli_input(
    source: str, *, rep: str = "auto", pbx_ref: Optional[dict[str, Any]] = None
) -> tuple[Any, Optional[list[str]], Optional[dict[str, Any]], Any]:
    """Load matrix, optional cell barcodes, optional `.pbx` spec, and optional AnnData handle."""
    if is_pbx_source(source):
        with PbxReader(source) as reader:
            X, spec = load_pbx_matrix_with_ref(reader, rep=rep, pbx_ref=pbx_ref)
            barcodes = reader.barcodes()
        return X, barcodes, spec, None

    low = source.lower()
    if low.endswith(".npy"):
        return np.load(source, allow_pickle=False), None, None, None
    if low.endswith(".npz"):
        d = np.load(source, allow_pickle=False)
        try:
            key = rep if (rep != "auto" and rep in d) else ("X" if "X" in d else ("X_pca" if "X_pca" in d else d.files[0]))
            return d[key], None, None, None
        finally:
            d.close()
    if low.endswith(".h5ad"):
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "Reading .h5ad files via the CLI requires `anndata` (`pip install 'fissure-cluster[anndata]'`)."
            ) from exc
        adata_bk = ad.read_h5ad(source, backed="r")
        barcodes = [str(b) for b in adata_bk.obs_names]
        large_backed = (int(adata_bk.n_obs) * int(adata_bk.n_vars)) > 20_000_000
        if large_backed:
            try:
                X_sel = _select_anndata_matrix(adata_bk, rep)
                if isinstance(X_sel, np.ndarray):
                    X = X_sel
                elif hasattr(X_sel, "shape") and hasattr(X_sel, "__getitem__"):
                    # Materialize backed X slice cleanly BEFORE closing the HDF5 file handle!
                    X_mem = X_sel[:]
                    X = X_mem.toarray() if hasattr(X_mem, "toarray") and X_mem.shape[1] <= _PBX_PCA_DIM_THRESHOLD else X_mem
                else:
                    X = np.asarray(X_sel)
            finally:
                adata_bk.file.close()
            # Pass source path sentinel so `-o out.h5ad` preserves X, layers, uns, obsp in O(1) RAM!
            return X, barcodes, None, ("__backed_h5ad__", str(source))
        adata = adata_bk.to_memory()
        adata_bk.file.close()
        X = _select_anndata_matrix(adata, rep)
        return X, barcodes, None, adata
    raise ValueError(f"Unsupported input format for {source!r}; expected .pbx (path or URL), .npy, .npz, or .h5ad.")


def _write_h5ad_output(
    out_path: str,
    labels: np.ndarray,
    barcodes: Optional[list[str]],
    *,
    adata: Any = None,
    X: Any = None,
    confidence: Optional[np.ndarray] = None,
    novelty: Optional[np.ndarray] = None,
) -> None:
    try:
        import anndata as ad
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "Writing .h5ad output via the CLI requires `anndata` and `pandas` (`pip install 'fissure-cluster[anndata]'`)."
        ) from exc
    labs = np.asarray(labels, dtype=np.int32)
    n_cats = int(labs.max()) + 1 if len(labs) else 0
    cat = pd.Categorical.from_codes(labs, categories=[str(i) for i in range(n_cats)])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if isinstance(adata, tuple) and len(adata) == 2 and adata[0] == "__backed_h5ad__":
        src_h5 = Path(adata[1]).resolve()
        dst_h5 = Path(out_path).resolve()
        if src_h5 != dst_h5:
            shutil.copy2(src_h5, dst_h5)
        bk = ad.read_h5ad(dst_h5, backed="r+")
        try:
            bk.obs["fissure"] = cat
            if confidence is not None:
                bk.obs["fissure_confidence"] = np.asarray(confidence, dtype=np.float32)
            if novelty is not None:
                bk.obs["fissure_novelty"] = np.asarray(novelty, dtype=np.float64)
            bk.write()
        finally:
            bk.file.close()
        return
    if adata is None:
        obs = pd.DataFrame(index=barcodes if barcodes is not None else [str(i) for i in range(len(labs))])
        adata = ad.AnnData(X=np.empty((len(labs), 0), dtype=np.float32) if X is None else X, obs=obs)
    adata.obs["fissure"] = cat
    if confidence is not None:
        adata.obs["fissure_confidence"] = np.asarray(confidence, dtype=np.float32)
    if novelty is not None:
        adata.obs["fissure_novelty"] = np.asarray(novelty, dtype=np.float64)
    adata.write_h5ad(out_path)


def _stream_delimited(
    fh,
    sep: str,
    labels: np.ndarray,
    barcodes: Optional[list[str]],
    *,
    confidence: Optional[np.ndarray] = None,
    novelty: Optional[np.ndarray] = None,
) -> None:
    """Stream labels in bounded 65,536-row chunks (O(1) RAM even at 10M-150M rows)."""
    id_col = "barcode" if barcodes is not None else "index"
    cols = [id_col, "cluster"]
    if confidence is not None:
        cols.append("confidence")
    if novelty is not None:
        cols.append("novelty")
    fh.write(sep.join(cols) + "\n")
    n = len(labels)
    for start in range(0, n, _STREAM_CHUNK):
        end = min(n, start + _STREAM_CHUNK)
        lbl_slice = labels[start:end]
        if confidence is None and novelty is None:
            if barcodes is None:
                chunk = "\n".join(f"{i}{sep}{int(c)}" for i, c in zip(range(start, end), lbl_slice))
            else:
                chunk = "\n".join(f"{b}{sep}{int(c)}" for b, c in zip(barcodes[start:end], lbl_slice))
        else:
            rows = []
            for idx in range(start, end):
                parts = [barcodes[idx] if barcodes is not None else str(idx), str(int(labels[idx]))]
                if confidence is not None:
                    parts.append(f"{float(confidence[idx]):.6g}")
                if novelty is not None:
                    parts.append(f"{float(novelty[idx]):.6g}")
                rows.append(sep.join(parts))
            chunk = "\n".join(rows)
        fh.write(chunk + "\n")


def _write_output(
    out_path: Optional[str],
    labels: np.ndarray,
    barcodes: Optional[list[str]],
    *,
    adata: Any = None,
    X: Any = None,
    confidence: Optional[np.ndarray] = None,
    novelty: Optional[np.ndarray] = None,
) -> None:
    if out_path is not None:
        low = out_path.lower()
        if low.endswith(".npy"):
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, np.asarray(labels, dtype=np.int32))
            return
        if low.endswith(".h5ad"):
            _write_h5ad_output(out_path, labels, barcodes, adata=adata, X=X, confidence=confidence, novelty=novelty)
            return
    sep = "," if (out_path is not None and out_path.lower().endswith(".csv")) else "\t"
    if out_path is None or out_path == "-":
        _stream_delimited(sys.stdout, sep, labels, barcodes, confidence=confidence, novelty=novelty)
    else:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", buffering=1024 * 1024) as fh:
            _stream_delimited(fh, sep, labels, barcodes, confidence=confidence, novelty=novelty)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fissure",
        description="FISSURE: zero-tuning multiscale statistical-flow hierarchical clustering.",
    )
    p.add_argument("input", help="Input dataset (.pbx file or HTTP(S) URL, .npy, .npz, or .h5ad).")
    p.add_argument("-o", "--output", default=None, help="Output file (.h5ad, .tsv, .csv, or .npy; default stdout TSV).")
    p.add_argument(
        "--rep",
        default="auto",
        help="Matrix representation ('auto', 'latent', 'counts', or .h5ad obsm key; default: auto).",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"), help="Compute device (default: auto).")
    p.add_argument("--threads", type=int, default=None, help="Number of CPU threads to use (default: auto).")
    p.add_argument("--n-clusters", type=int, default=None, help="Optional target cluster count cut K.")
    p.add_argument(
        "--predict-ref",
        default=None,
        help="Optional reference dataset (.pbx/.npy/.npz/.h5ad); fit on reference and transfer labels to input.",
    )
    p.add_argument("--version", action="version", version=f"fissure {__version__}")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.predict_ref is not None:
        X_ref, _, ref_spec, _ = _load_cli_input(args.predict_ref, rep=args.rep)
        X, barcodes, _, adata = _load_cli_input(args.input, rep=args.rep, pbx_ref=ref_spec)
        model = Fissure(device=args.device, n_threads=args.threads).fit(X_ref)
        probs, novelty = model.predict_proba(X)
        if args.n_clusters is not None:
            labels = model.predict(X, n_clusters=args.n_clusters)
            conf = None
        else:
            labels = np.argmax(probs, axis=1).astype(np.int32)
            conf = np.max(probs, axis=1).astype(np.float32)
        _write_output(args.output, labels, barcodes, adata=adata, X=X, confidence=conf, novelty=novelty)
    else:
        X, barcodes, _, adata = _load_cli_input(args.input, rep=args.rep)
        model = Fissure(device=args.device, n_threads=args.threads).fit(X)
        labels = model.cut(args.n_clusters) if args.n_clusters is not None else model.labels_
        _write_output(args.output, labels, barcodes, adata=adata, X=X)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
