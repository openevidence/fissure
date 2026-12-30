"""Numba JIT wrapper with graceful cache=False fallback on read-only filesystems."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, TypeVar

from numba import njit as _numba_njit

F = TypeVar("F", bound=Callable)


def _cache_dir_writable(func: Callable) -> bool:
    env_dir = os.environ.get("NUMBA_CACHE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        return os.access(p if p.exists() else p.parent, os.W_OK)
    code = getattr(func, "__code__", None)
    fname = getattr(code, "co_filename", None)
    if not fname:
        return False
    parent = Path(fname).resolve().parent
    pycache = parent / "__pycache__"
    if pycache.exists():
        return os.access(pycache, os.W_OK)
    return os.access(parent, os.W_OK)


def njit(*args, cache: bool = True, **kwargs):
    """Drop-in replacement for numba.njit that disables disk caching on read-only paths."""
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        func = args[0]
        use_cache = bool(cache) and _cache_dir_writable(func)
        try:
            return _numba_njit(cache=use_cache)(func)
        except (RuntimeError, OSError, PermissionError):
            return _numba_njit(cache=False)(func)

    def _decorator(func: F) -> F:
        use_cache = bool(cache) and _cache_dir_writable(func)
        try:
            return _numba_njit(*args, cache=use_cache, **kwargs)(func)
        except (RuntimeError, OSError, PermissionError):
            return _numba_njit(*args, cache=False, **kwargs)(func)

    return _decorator
