"""FISSURE: Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering."""

from __future__ import annotations

import os

__version__ = "0.26.0"


def _use_native() -> bool:
    mode = os.environ.get("FISSURE_BACKEND", "auto").strip().lower()
    if mode == "python":
        return False
    from ._native import available
    if mode == "native":
        if not available():
            raise ImportError(
                "FISSURE_BACKEND=native requested, but the compiled native library is unavailable."
            )
        return True
    return available()


if _use_native():
    from ._native._core import Fissure, fissure
    _BACKEND = "native"
else:
    try:
        from ._core import Fissure, fissure
    except ModuleNotFoundError as exc:
        if exc.name == "numba":
            raise ImportError(
                "The pure-Python FISSURE fallback requires numba. "
                "Install it with: pip install 'fissure-cluster[fallback]'"
            ) from exc
        raise
    _BACKEND = "python"

from . import tl
from ._pbx import PbxError, PbxReader, is_pbx_source, read_pbx

__all__ = ["Fissure", "fissure", "tl", "read_pbx", "is_pbx_source", "PbxReader", "PbxError", "__version__"]
