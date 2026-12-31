"""Zero-dependency reference reader for PBX v1 (.pbx) cell files.

Implements the exact PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
(with optional `scipy.sparse`, `anndata`/`pandas`, and `zstandard`/`compression.zstd`
or `panbiota_atlas` when available).

Key guarantees:
- Works identically on local paths (`str | os.PathLike`) and HTTP(S) Range URLs.
- Verifies header, directory, and block CRC-32 checksums on every read.
- Streams cell chunks natively via Zstandard (`compression.zstd` on Python 3.14+
  or `zstandard`) when installed, and transparently falls back to deflate-raw
  gene shards (pure stdlib `zlib`, zero extra dependencies) for bit-identical counts.
- Safe to vendor directly into any package as `_pbx.py` (no new mandatory deps,
  zero external portal coupling).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_HELD_BACK_COLS = frozenset({
    "pseudotime", "flow", "branch", "fates",
    "fate_entropy", "cyclic_phase", "growth_rate",
})
HELD_BACK_BLOCKS = frozenset({*(f"cell/{c}" for c in _HELD_BACK_COLS), *_HELD_BACK_COLS})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative raw_size {raw_size} in PBX stream")
    if codec == CODEC_NONE:
        if len(data) != raw_size:
            raise PbxError(f"Uncompressed block length {len(data)} != directory size {raw_size}")
        return bytes(data)
    elif codec == CODEC_DEFLATE:
        # RFC 1951 theoretical maximum deflate expansion ratio is 1032:1; reject impossible
        # pre-allocation sizes before touching zlib and stream with an explicit output cap.
        if raw_size > 1032 * len(data) + 64:
            raise PbxError(
                f"Deflate raw_size {raw_size} exceeds RFC 1951 bound for {len(data)}-byte stream"
            )
        try:
            dobj = zlib.decompressobj(-15)
            out = dobj.decompress(data, raw_size + 1)
            if not dobj.eof or dobj.unconsumed_tail or dobj.unused_data:
                raise PbxError(f"Deflate stream exceeds declared raw_size {raw_size}")
            tail = dobj.flush()
            if tail:
                out += tail
        except zlib.error as exc:
            raise PbxError(f"Corrupt deflate stream in PBX: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            zd = _py_zstd.ZstdDecompressor()
            out = zd.decompress(data, max_length=raw_size + 1)
            if not zd.eof:
                raise PbxError(f"Zstd stream exceeds declared raw_size {raw_size}")
        except PbxError:
            raise
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            try:
                chunks = []
                total_read = 0
                with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data), read_across_frames=True) as zr:
                    while True:
                        chunk = zr.read(min(65536, raw_size + 1 - total_read))
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if total_read > raw_size:
                            raise PbxError(f"Zstd stream exceeds declared raw_size {raw_size}")
                        chunks.append(chunk)
                out = b"".join(chunks)
            except PbxError:
                raise
            except Exception as exc:
                raise PbxError(f"Zstd decompression failed for raw_size {raw_size}: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: array slice [{at}:{at + size}] out of bounds for block size {len(raw)}")
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        if n < 0:
            raise PbxError(f"{spec.get('name', '?')}: negative utf8 length {n}")
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec["dtype"] not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    shape = [int(x) for x in spec["shape"]]
    if any(x < 0 for x in shape):
        raise PbxError(f"{spec.get('name', '?')}: negative shape dimension in {shape}")
    expected_bytes = math.prod(shape) * dt.itemsize if shape else dt.itemsize
    if expected_bytes != size:
        raise PbxError(f"{spec.get('name', '?')}: byte size {size} != expected {expected_bytes} for shape {shape}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated PBX shard: need >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(np.sum(sizes, dtype=np.uint64)) != nnz:
        raise PbxError(f"PBX shard row-size sum {int(np.sum(sizes, dtype=np.uint64))} != declared nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if nnz > 1:
        indptr = np.empty(rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
        same_row = np.ones(nnz, dtype=bool)
        same_row[indptr[:-1][sizes > 0]] = False
        same_k = np.flatnonzero(same_row)
        if same_k.size and (np.any(gaps[same_k] == 0) or np.any(index[same_k] <= index[same_k - 1])):
            raise PbxError("PBX shard within-row index wraparound or non-increasing indices")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"PBX shard escape payload {rem} bytes != 4 * {n_esc} escapes")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if dir_offset < HEADER_LENGTH or dir_length <= 0 or dir_raw <= 0:
                raise PbxError(f"Invalid PBX directory geometry offset={dir_offset}, len={dir_length}, raw={dir_raw}")
            if self.data_offset < dir_offset + dir_length or (self.file_length > 0 and self.file_length < self.data_offset):
                raise PbxError(f"Invalid PBX data_offset={self.data_offset} for file_length={self.file_length}")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            dir_bytes = _decompress(packed, CODEC_DEFLATE, dir_raw)
            self.file_id: str = hashlib.sha256(self._front[:HEADER_LENGTH] + dir_bytes).hexdigest()
            self.directory: dict[str, Any] = json.loads(dir_bytes)
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict):
                tools_copy = dict(self.meta["tools"])
                tools_copy.pop("rheon", None)
                self.meta["tools"] = tools_copy
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"].removeprefix("cell/") not in _HELD_BACK_COLS and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                raw_dict = base64.b64decode(c["dictionary"])
                if len(raw_dict) % 4 != 0 or len(raw_dict) > 256 * 4:
                    raise PbxError(f"Invalid PBX count dictionary length {len(raw_dict)} bytes")
                d = np.frombuffer(raw_dict, "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    @property
    def shared_latent_id(self) -> str:
        """Non-empty shared embedding basis/model identifier if explicitly declared, else ''."""
        for container in (self.blocks.get("latent"), self.blocks.get("cell/latent"), self.meta):
            if not isinstance(container, dict):
                continue
            for key in ("shared_basis_id", "latent_model_id", "embedding_model_id", "embedding_model", "basis_id"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return ""

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or (self.file_length > 0 and offset + size > self.file_length):
            raise PbxError(
                f"PBX read [{offset}:{offset + size}] out of bounds for file_length={self.file_length}"
            )
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        b_off, b_size, b_raw = int(b["offset"]), int(b["size"]), int(b["raw"])
        if b_off < 0 or b_size < 0 or b_raw < 0:
            raise PbxError(f"Negative block geometry on {name!r}: offset={b_off}, size={b_size}, raw={b_raw}")
        packed = self._fetch(self.data_offset + b_off, b_size)
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    @staticmethod
    def _checked_categories(arr: np.ndarray, cats: list[Any], name: str) -> np.ndarray:
        if not cats:
            if arr.size:
                raise PbxError(f"PBX categorical {name!r} has empty categories for {arr.size} codes")
            return np.asarray(cats, dtype=object)
        if arr.size:
            mn, mx = int(arr.min()), int(arr.max())
            if mn < 0 or mx >= len(cats):
                raise PbxError(f"PBX categorical {name!r} code range [{mn}, {mx}] out of bounds for {len(cats)} categories")
        return np.asarray(cats, dtype=object)

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = self._checked_categories(arr, b["categories"], b["name"])
            return cats[arr]
        return arr

    @staticmethod
    def _validate_shard_table(t: dict[str, Any], expected_rows: int, kind: str) -> list[int]:
        starts = [int(x) for x in t["start"]]
        if len(starts) < (2 if expected_rows > 0 else 1) or starts[0] != 0 or starts[-1] != expected_rows:
            raise PbxError(f"Invalid PBX {kind} starts: expected 0..{expected_rows}, got {starts[:2]}..{starts[-1:]}")
        for i in range(len(starts) - 1):
            if starts[i + 1] < starts[i]:
                raise PbxError(f"Non-monotonic PBX {kind} starts at {i}: {starts[i]} > {starts[i + 1]}")
        n_sh = len(starts) - 1
        for k in ("offset", "size", "raw", "values", "crc"):
            if len(t[k]) != n_sh:
                raise PbxError(f"PBX {kind} table {k!r} length {len(t[k])} != {n_sh}")
        for k in ("offset", "size", "raw", "values"):
            if any(int(v) < 0 for v in t[k]):
                raise PbxError(f"Negative value in PBX {kind} table {k!r}")
        return starts

    @staticmethod
    def _checked_int32_indices(idx: np.ndarray, upper: int, kind: str) -> np.ndarray:
        if idx.size:
            mx = int(idx.max())
            if mx >= upper or mx >= (1 << 31):
                raise PbxError(f"PBX {kind} index {mx} out of bounds for axis length {upper}")
        return idx.astype(np.int32, copy=False)

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = self._validate_shard_table(t, self.n_cells, "cell")
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            idx32 = self._checked_int32_indices(idx, self.n_genes, "cell")
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx32, vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            self._validate_shard_table(t_cells, self.n_cells, "cell")
            c_vals = [int(v) for v in t_cells["values"]]
            if any(v < 0 for v in c_vals):
                raise PbxError("Negative nnz count in PBX cell chunk table")
            total_nnz = sum(c_vals)
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                if pos + nnz > total_nnz:
                    raise PbxError(f"PBX cell chunk nnz overflow: {pos + nnz} > {total_nnz}")
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            if pos != total_nnz:
                raise PbxError(f"PBX cell chunk total nnz {pos} != declared {total_nnz}")
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c.get("genes")
        if not isinstance(t_genes, dict):
            raise PbxError("PBX counts directory is missing 'genes' shard table")
        starts = self._validate_shard_table(t_genes, self.n_genes, "gene")
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        val_counts = [int(v) for v in t_genes["values"]]
        if any(v < 0 for v in val_counts):
            raise PbxError("Negative nnz count in PBX gene shard table")
        total_nnz = sum(val_counts)
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, val_counts[i], width, self._lut)
            idx32 = self._checked_int32_indices(idx, self.n_cells, "gene")
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx32
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return a plain dict `{X, obs, var, obsm, uns}` usable without `anndata` or `pandas`."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = self._checked_categories(arr, b["categories"], b["name"])[arr]
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            var["svg_category"] = self._checked_categories(svg["category"], cats, "gene/svg")[svg["category"]] if cats else svg["category"]
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an `anndata.AnnData` matching `panbiota_atlas.PbxFile.to_anndata()`."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                self._checked_categories(arr, b["categories"], b["name"]); obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr() if load_counts else None
        gnames_tmp = self.gene_names()
        gids_tmp = self.gene_ids()
        seen_gid: dict[str, int] = {}
        for gid in gids_tmp:
            seen_gid[gid] = seen_gid.get(gid, 0) + 1
        has_dup_gid = any(c > 1 for c in seen_gid.values())
        gids_dup = [seen_gid[gid] > 1 for gid in gids_tmp]
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame(
                {"gene_name": self.gene_names()},
                index=pd.Index(
                    [
                        f"{nm}_{gid}" if (gids_dup[idx] and nm != gid) else gid
                        for idx, (nm, gid) in enumerate(zip(gnames_tmp, gids_tmp))
                    ] if has_dup_gid else gids_tmp,
                    name="gene_id",
                ),
            ),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            a.var["svg_category"] = (
                (self._checked_categories(svg["category"], cats, "gene/svg"), pd.Categorical.from_codes(svg["category"], cats))[1] if cats else pd.Categorical(svg["category"])
            )
        pbx_uns = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        pbx_uns["file_id"] = self.file_id
        pbx_uns["shared_latent_id"] = self.shared_latent_id
        a.uns["pbx"] = pbx_uns
        return a


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = False,
    load_counts: bool = True,
) -> Any:
    """Open a `.pbx` file, URL, or `PbxReader` and return an `AnnData` (if `as_anndata=True`) or plain dict."""
    if isinstance(source, PbxReader):
        return source.to_anndata(load_counts=load_counts) if as_anndata else source.to_dict(load_counts=load_counts)
    if as_anndata and load_counts:
        pb = _open_panbiota_pbx(source)
        if pb is not None:
            try:
                if hasattr(pb, "to_anndata"):
                    ad = pb.to_anndata()
                    if "pbx" not in ad.uns or not isinstance(ad.uns.get("pbx"), dict):
                        meta = ad.uns.get("panbiota")
                        ad.uns["pbx"] = {
                            k: v for k, v in (meta.items() if isinstance(meta, dict) else ())
                            if isinstance(v, (str, int, float))
                        }
                    fid, sid = read_pbx_identity(source)
                    ad.uns["pbx"]["file_id"] = fid
                    ad.uns["pbx"]["shared_latent_id"] = sid
                    return ad
            except PbxError:
                raise
            except Exception as exc:
                raise PbxError(str(exc)) from exc
            finally:
                if hasattr(pb, "close"):
                    pb.close()
    with PbxReader(source) as r:
        return r.to_anndata(load_counts=load_counts) if as_anndata else r.to_dict(load_counts=load_counts)


def _open_panbiota_pbx(source: str | os.PathLike[str]):
    """Open a local `.pbx` path via optional `panbiota_pbx` / `panbiota_atlas` when installed, else None."""
    if isinstance(source, PbxReader):
        return None
    s = os.fspath(source)
    if s.lower().startswith(("http://", "https://")):
        return None
    for mod_name in ("panbiota_pbx", "panbiota_atlas"):
        try:
            mod = __import__(mod_name, fromlist=["open_pbx", "PbxFile"])
        except ImportError:
            continue
        opener = getattr(mod, "open_pbx", None)
        if opener is None:
            pbx_cls = getattr(mod, "PbxFile", None)
            opener = getattr(pbx_cls, "open", None) if pbx_cls is not None else None
        if opener is not None:
            try:
                return opener(s)
            except Exception as exc:
                raise PbxError(str(exc)) from exc
    return None


_PBX_PCA_DIM_THRESHOLD = 50
_PBX_MAX_HVGS = 2000
_PBX_MAX_PCS = 50


def _pbx_feature_keys(reader: PbxReader) -> tuple[list[str], list[str]]:
    """Return (gene_names, gene_ids) lists of length n_genes."""
    names = reader.gene_names()
    ids = reader.gene_ids()
    if len(names) != reader.n_genes:
        names = [f"gene_{i}" for i in range(reader.n_genes)]
    if len(ids) != reader.n_genes:
        ids = list(names)
    return names, ids


def _deterministic_pca_fit(
    M: np.ndarray,
    n_pcs: int = _PBX_MAX_PCS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact deterministic pure-numpy/scipy centered PCA (zero sklearn dep, canonical sign flip)."""
    from scipy.linalg import eigh

    M64 = np.asarray(M, dtype=np.float64)
    n_cells, n_feat = M64.shape
    mean = M64.mean(axis=0)
    M64 = M64 - mean
    k = min(int(n_pcs), n_cells - 1, n_feat)
    if k < 1:
        k = min(1, n_feat)
    if k <= 0:
        return np.zeros((n_cells, 0), dtype=np.float32), mean, np.zeros((0, n_feat), dtype=np.float64)

    if n_cells >= n_feat:
        gram = M64.T @ M64
        vals, vecs = eigh(gram, subset_by_index=(n_feat - k, n_feat - 1))
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        vecs = vecs[:, order]
        vmax = float(vals[0]) if vals.size else 0.0
        keep = vals > (1e-12 * vmax) if vmax > 0.0 else np.arange(vals.size) == 0
        if not np.any(keep):
            keep[0] = True
        comps = np.ascontiguousarray(vecs[:, keep].T, dtype=np.float64)
        for j in range(comps.shape[0]):
            idx_max = int(np.argmax(np.abs(comps[j])))
            if comps[j, idx_max] < 0.0:
                comps[j] = -comps[j]
        Z = (M64 @ comps.T).astype(np.float32, copy=False)
    else:
        gram = M64 @ M64.T
        vals, u = eigh(gram, subset_by_index=(n_cells - k, n_cells - 1))
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        u = u[:, order]
        vmax = float(vals[0]) if vals.size else 0.0
        keep = vals > (1e-12 * vmax) if vmax > 0.0 else np.arange(vals.size) == 0
        if not np.any(keep):
            keep[0] = True
        vals = vals[keep]
        u = u[:, keep]
        s = np.sqrt(vals)
        comps = np.zeros((s.size, n_feat), dtype=np.float64)
        for j in range(s.size):
            if s[j] > 0.0:
                v = (u[:, j] @ M64) / s[j]
                nrm = float(np.linalg.norm(v))
                if nrm > 0.0:
                    v /= nrm
                idx_max = int(np.argmax(np.abs(v)))
                if v[idx_max] < 0.0:
                    v = -v
                    u[:, j] = -u[:, j]
                comps[j] = v
        Z = (u * s[None, :]).astype(np.float32, copy=False)

    return np.ascontiguousarray(Z, dtype=np.float32), np.ascontiguousarray(mean, dtype=np.float64), comps


def _is_backed_matrix(mat: Any) -> bool:
    """True for on-disk backed HDF5/Zarr matrices (not in-memory ndarray or scipy sparse)."""
    from scipy import sparse
    return not isinstance(mat, np.ndarray) and not sparse.issparse(mat)


def _stored_by(mat: Any) -> Optional[str]:
    """How a table that AnnData keeps on disk is stored: ``csr``, ``csc`` or, where it is not sparse, None."""
    return getattr(mat, "format", None) or getattr(mat, "format_str", None)  # the second name is that of anndata 0.10


def values_of(mat: Any) -> Any:
    """The stored values of a table in memory or on disk, a slab of rows at a time."""
    held = getattr(mat, "data", None) if hasattr(mat, "tocsr") and hasattr(mat, "nnz") else None
    if isinstance(held, np.ndarray):
        mat = held[:, None]
    size = 4096 if held is None else 1 << 20
    for start in range(0, mat.shape[0], size):
        part = mat[start : start + size]
        yield part.data if hasattr(part, "tocsr") else np.asarray(part)


class _Unlogged:
    """A table on disk whose slabs are read as they were before their logarithm was taken."""

    def __init__(self, mat: Any, base: float):
        self.mat, self.base, self.shape = mat, base, mat.shape
        self.format = self.format_str = _stored_by(mat)

    def __getitem__(self, at: Any) -> Any:
        return _exp(self.mat[at], self.base)


def _exp(mat: Any, base: float) -> Any:
    """The inverse of a logarithm of 1 + x, given the natural logarithm of its base; zeros stay zeros."""
    if not hasattr(mat, "tocsr"):
        return np.expm1(np.asarray(mat, dtype=np.float32) * np.float32(base))
    out = mat.copy()
    out.data = np.expm1(out.data.astype(np.float32) * np.float32(base))
    return out


def is_logged(adata: Any) -> bool:
    """Whether scanpy took the logarithm of ``adata.X``, and nothing was done to it, such as scaling, since."""
    if adata.X is None or "log1p" not in adata.uns:
        return False
    fractions = False
    for part in values_of(adata.X):
        if part.size:
            if not np.isfinite(part).all() or part.min() < 0:
                return False
            fractions = fractions or not np.array_equal(part, np.trunc(part))
    return fractions  # whole numbers are counts that were put back


def counts_of(adata: Any, spec: Optional[dict[str, Any]] = None) -> Any:
    """``adata.X`` before its logarithm was taken: the components of counts take it themselves.

    ``spec`` is that of a reference, which may have been made from other values than counts.
    """
    if spec is not None and str(spec.get("mode", "")) != "counts_lognorm" or not is_logged(adata):
        return adata.X
    base = adata.uns["log1p"].get("base") if hasattr(adata.uns["log1p"], "get") else None
    base = 1.0 if base is None else float(np.log(float(base)))
    return _Unlogged(adata.X, base) if _is_backed_matrix(adata.X) else _exp(adata.X, base)


def rows_of(mat: Any) -> Any:
    """``mat`` as a table that gives up a few rows at a time; one that AnnData keeps on disk stays there."""
    if hasattr(mat, "tocsr"):
        return mat.tocsr()
    stored = _stored_by(mat)
    if stored == "csc":  # rows are scattered over the whole file
        return mat[:].tocsr()
    dense = hasattr(mat, "chunks") and isinstance(getattr(mat, "dtype", None), np.dtype)
    return mat if stored == "csr" or dense else np.asarray(mat)


def fit_streamed_counts_pca(
    X_like: Any,
    gene_names: Sequence[str],
    gene_ids: Optional[Sequence[str]] = None,
    *,
    file_id: str = "",
    max_hvgs: int = _PBX_MAX_HVGS,
    n_pcs: int = _PBX_MAX_PCS,
    slab_rows: int = 4096,
) -> tuple[np.ndarray, dict[str, Any]]:
    """3-pass out-of-core 4096-row streaming HVG + exact Gram PCA(50) (zero full-matrix copy).

    Works identically on backed='r' AnnData HDF5 SparseDataset/Dataset, scipy sparse CSR,
    and dense numpy arrays. Matches fit_pbx_counts_pca() to floating-point precision on
    non-negative count tables while keeping peak RAM O(slab_rows * max_hvgs).
    """
    from scipy import sparse

    n_cells, n_genes = int(X_like.shape[0]), int(X_like.shape[1])
    g_names = [str(g) for g in gene_names]
    g_ids = [str(g) for g in (gene_ids if gene_ids is not None else g_names)]
    if n_cells == 0 or n_genes == 0:
        Z = np.zeros((n_cells, 0), dtype=np.float32)
        return Z, {"rep": "counts_pca", "mode": "counts_lognorm", "file_id": str(file_id), "shared_latent_id": "", "n_features": 0}

    def _read_slab(i0: int, i1: int):
        raw = X_like[i0:i1]
        if sparse.issparse(raw):
            return raw.tocsr().astype(np.float32, copy=True)
        return np.asarray(raw, dtype=np.float32)

    def _norm_log1p_slab(slab):
        if sparse.issparse(slab):
            rs = np.asarray(slab.sum(axis=1), dtype=np.float64).ravel()
            scale = (1e4 / np.maximum(rs, 1.0)).astype(np.float32)
            # In-place row scaling on owned slab copy (zero extra sparse matrix!)
            counts = np.diff(slab.indptr)
            if slab.data.size:
                slab.data *= np.repeat(scale, counts)
                np.log1p(slab.data, out=slab.data)
            return slab
        rs = slab.astype(np.float64, copy=False).sum(axis=1)
        scale = (1e4 / np.maximum(rs, 1.0)).astype(np.float32)
        out = slab * scale[:, None]
        np.log1p(out, out=out)
        return out

    # Fast sequential column-slab path for backed HDF5 CSC matrices (avoids HDF5 row-slice decompression storms!).
    is_backed_csc = _is_backed_matrix(X_like) and getattr(X_like, "format_str", None) == "csc"
    if is_backed_csc:
        col_slab = 2048
        rs_all = np.zeros(n_cells, dtype=np.float64)
        has_bad_csc = False
        for j0 in range(0, n_genes, col_slab):
            j1 = min(n_genes, j0 + col_slab)
            blk = X_like[:, j0:j1].tocsc().astype(np.float32, copy=True)
            if blk.data.size:
                if not np.isfinite(blk.data).all() or float(blk.data.min()) < 0.0:
                    has_bad_csc = True
                    break
                rs_all += np.asarray(blk.sum(axis=1), dtype=np.float64).ravel()
        if has_bad_csc:
            return fit_pbx_counts_pca(X_like[:], g_names, g_ids, file_id=file_id, max_hvgs=max_hvgs, n_pcs=n_pcs, _allow_stream=False)
        scale_all = (1e4 / np.maximum(rs_all, 1.0)).astype(np.float32)
        sum_g = np.zeros(n_genes, dtype=np.float64)
        sum2_g = np.zeros(n_genes, dtype=np.float64)
        for j0 in range(0, n_genes, col_slab):
            j1 = min(n_genes, j0 + col_slab)
            blk = X_like[:, j0:j1].tocsc().astype(np.float32, copy=True)
            if blk.data.size:
                blk.data *= scale_all[blk.indices]
                np.log1p(blk.data, out=blk.data)
                sum_g[j0:j1] = np.asarray(blk.sum(axis=0), dtype=np.float64).ravel()
                blk_sq = blk.copy()
                blk_sq.data = blk_sq.data.astype(np.float64) ** 2
                sum2_g[j0:j1] = np.asarray(blk_sq.sum(axis=0), dtype=np.float64).ravel()
        mu = sum_g / float(n_cells)
        var = np.maximum(sum2_g / float(n_cells) - mu * mu, 0.0)
        n_hvg = min(int(max_hvgs), n_genes)
        order = np.lexsort((np.arange(n_genes, dtype=np.int64), -var))
        hvg_idx = np.sort(order[:n_hvg])
        # Extract ONLY the <=2000 HVG columns sequentially (compact CSR) and stream exact Gram + projection!
        hvg_csc = X_like[:, hvg_idx].tocsc().astype(np.float32, copy=True)
        if hvg_csc.data.size:
            hvg_csc.data *= scale_all[hvg_csc.indices]
            np.log1p(hvg_csc.data, out=hvg_csc.data)
        hvg_csr = hvg_csc.tocsr()
        del hvg_csc
        G = np.zeros((n_hvg, n_hvg), dtype=np.float64)
        hvg_sum = np.zeros(n_hvg, dtype=np.float64)
        for i0 in range(0, n_cells, slab_rows):
            i1 = min(n_cells, i0 + slab_rows)
            M_blk = hvg_csr[i0:i1].toarray().astype(np.float64, copy=False)
            hvg_sum += M_blk.sum(axis=0)
            G += M_blk.T @ M_blk
        ref_mean = hvg_sum / float(n_cells)
        G -= float(n_cells) * np.outer(ref_mean, ref_mean)
        G = 0.5 * (G + G.T)
        evals, evecs = np.linalg.eigh(G)
        k = min(int(n_pcs), n_hvg, max(1, n_cells - 1))
        top_idx = np.argsort(evals)[::-1][:k]
        comps = evecs[:, top_idx].copy()
        for j in range(comps.shape[1]):
            col = comps[:, j]
            if col[int(np.argmax(np.abs(col)))] < 0.0:
                comps[:, j] = -col
        Z = np.empty((n_cells, k), dtype=np.float32)
        for i0 in range(0, n_cells, slab_rows):
            i1 = min(n_cells, i0 + slab_rows)
            M_blk = hvg_csr[i0:i1].toarray().astype(np.float64, copy=False)
            M_blk -= ref_mean[None, :]
            Z[i0:i1] = (M_blk @ comps).astype(np.float32)
        return Z, {
            "rep": "counts_pca", "mode": "counts_lognorm", "file_id": str(file_id),
            "shared_latent_id": "", "hvg_idx": np.asarray(hvg_idx, dtype=np.int64),
            "hvg_names": np.asarray([g_names[int(i)] for i in hvg_idx], dtype=str),
            "hvg_ids": np.asarray([g_ids[int(i)] for i in hvg_idx], dtype=str),
            "impute_mean": np.zeros(hvg_idx.size, dtype=np.float64),
            "mean": ref_mean, "components": comps.T.copy(), "n_features": int(Z.shape[1]),
        }

    # Pass 1: detect counts vs float_impute and accumulate exact per-gene sum & sum_sq for HVG(2000).
    sum_g = np.zeros(n_genes, dtype=np.float64)
    sum2_g = np.zeros(n_genes, dtype=np.float64)
    has_nonfinite = False
    has_neg = False
    for i0 in range(0, n_cells, slab_rows):
        i1 = min(n_cells, i0 + slab_rows)
        slab = _read_slab(i0, i1)
        vals = slab.data if sparse.issparse(slab) else slab
        if vals.size:
            if not np.isfinite(vals).all():
                has_nonfinite = True
                break
            if float(vals.min()) < 0.0:
                has_neg = True
                break
        slab = _norm_log1p_slab(slab)
        if sparse.issparse(slab):
            sum_g += np.asarray(slab.sum(axis=0), dtype=np.float64).ravel()
            slab_sq = slab.copy()
            slab_sq.data = slab_sq.data.astype(np.float64) ** 2
            sum2_g += np.asarray(slab_sq.sum(axis=0), dtype=np.float64).ravel()
        else:
            s64 = slab.astype(np.float64, copy=False)
            sum_g += s64.sum(axis=0)
            sum2_g += (s64 * s64).sum(axis=0)

    if has_nonfinite or has_neg:
        # Rare float/negative/NaN table: fall back once to exact in-memory column-mean imputation path.
        C_mem = X_like[:] if _is_backed_matrix(X_like) else X_like
        return fit_pbx_counts_pca(C_mem, g_names, g_ids, file_id=file_id, max_hvgs=max_hvgs, n_pcs=n_pcs, _allow_stream=False)

    mu = sum_g / float(n_cells)
    var = np.maximum(sum2_g / float(n_cells) - mu * mu, 0.0)
    n_hvg = min(int(max_hvgs), n_genes)
    order = np.lexsort((np.arange(n_genes, dtype=np.int64), -var))
    hvg_idx = np.sort(order[:n_hvg])

    # Pass 2: exact n_hvg x n_hvg Gram matrix G = X_hvg^T X_hvg + parallel-axis centering -> exact eigh!
    G = np.zeros((n_hvg, n_hvg), dtype=np.float64)
    hvg_sum = np.zeros(n_hvg, dtype=np.float64)
    for i0 in range(0, n_cells, slab_rows):
        i1 = min(n_cells, i0 + slab_rows)
        slab = _norm_log1p_slab(_read_slab(i0, i1))
        if sparse.issparse(slab):
            M_blk = slab[:, hvg_idx].toarray().astype(np.float64, copy=False)
        else:
            M_blk = np.asarray(slab[:, hvg_idx], dtype=np.float64)
        hvg_sum += M_blk.sum(axis=0)
        G += M_blk.T @ M_blk

    ref_mean = hvg_sum / float(n_cells)
    G -= float(n_cells) * np.outer(ref_mean, ref_mean)
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    k = min(int(n_pcs), n_hvg, max(1, n_cells - 1))
    top_idx = np.argsort(evals)[::-1][:k]
    comps = evecs[:, top_idx].copy()
    for j in range(comps.shape[1]):
        col = comps[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            comps[:, j] = -col

    # Pass 3: stream exact projection Z = (X_hvg - ref_mean) @ comps into compact float32 (n_cells x k)!
    Z = np.empty((n_cells, k), dtype=np.float32)
    for i0 in range(0, n_cells, slab_rows):
        i1 = min(n_cells, i0 + slab_rows)
        slab = _norm_log1p_slab(_read_slab(i0, i1))
        if sparse.issparse(slab):
            M_blk = slab[:, hvg_idx].toarray().astype(np.float64, copy=False)
        else:
            M_blk = np.asarray(slab[:, hvg_idx], dtype=np.float64)
        M_blk -= ref_mean[None, :]
        Z[i0:i1] = (M_blk @ comps).astype(np.float32)

    pbx_ref = {
        "rep": "counts_pca",
        "mode": "counts_lognorm",
        "file_id": str(file_id),
        "shared_latent_id": "",
        "hvg_idx": np.asarray(hvg_idx, dtype=np.int64),
        "hvg_names": np.asarray([g_names[int(i)] for i in hvg_idx], dtype=str),
        "hvg_ids": np.asarray([g_ids[int(i)] for i in hvg_idx], dtype=str),
        "impute_mean": np.zeros(hvg_idx.size, dtype=np.float64),
        "mean": ref_mean,
        "components": comps.T.copy(),
        "n_features": int(Z.shape[1]),
    }
    return Z, pbx_ref


def fit_pbx_counts_pca(
    C: Any,
    gene_names: Sequence[str],
    gene_ids: Optional[Sequence[str]] = None,
    *,
    file_id: str = "",
    max_hvgs: int = _PBX_MAX_HVGS,
    n_pcs: int = _PBX_MAX_PCS,
    _allow_stream: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic log-norm + HVG + PCA (or NaN-imputed HVG + PCA for float/proteomics) on sparse counts."""
    from scipy import sparse

    if _allow_stream and (_is_backed_matrix(C) or (hasattr(C, "shape") and int(C.shape[0]) * min(int(max_hvgs), int(C.shape[1])) > 16_000_000)):
        return fit_streamed_counts_pca(C, gene_names, gene_ids, file_id=file_id, max_hvgs=max_hvgs, n_pcs=n_pcs)
    csr = C.tocsr().copy() if sparse.issparse(C) else sparse.csr_matrix(np.asarray(C, dtype=np.float32))
    csr = csr.astype(np.float32, copy=False)
    n_cells, n_genes = csr.shape
    g_names = [str(g) for g in gene_names]
    g_ids = [str(g) for g in (gene_ids if gene_ids is not None else g_names)]

    data = csr.data
    bad_mask = ~np.isfinite(data) if data.size else np.zeros(0, dtype=bool)
    has_nonfinite = bool(bad_mask.any())
    fin = data[~bad_mask] if has_nonfinite else data
    has_neg = bool((fin < 0.0).any()) if fin.size else False

    if not has_nonfinite and not has_neg:
        mode = "counts_lognorm"
        rs = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
        scale = (1e4 / np.maximum(rs, 1.0)).astype(np.float32)
        csr = sparse.diags(scale, format="csr") @ csr
        csr = csr.tocsr()
        csr.data = np.log1p(csr.data)
        mu = np.asarray(csr.mean(axis=0), dtype=np.float64).ravel()
        ex2 = np.asarray(csr.power(2).mean(axis=0), dtype=np.float64).ravel()
        var = np.maximum(ex2 - mu * mu, 0.0)
        n_hvg = min(int(max_hvgs), n_genes)
        order = np.lexsort((np.arange(n_genes, dtype=np.int64), -var))
        hvg_idx = np.sort(order[:n_hvg])
        M = csr[:, hvg_idx].toarray().astype(np.float64, copy=False)
        impute_mean = np.zeros(hvg_idx.size, dtype=np.float64)
    else:
        mode = "float_impute"
        csc = csr.tocsc()
        obs_mean = np.zeros(n_genes, dtype=np.float64)
        var = np.zeros(n_genes, dtype=np.float64)
        for j in range(n_genes):
            a, b = int(csc.indptr[j]), int(csc.indptr[j + 1])
            col_d = csc.data[a:b]
            fmask = np.isfinite(col_d)
            n_bad = int(col_d.size - fmask.sum())
            n_obs = n_cells - n_bad
            if n_obs <= 0:
                continue
            vals = col_d[fmask].astype(np.float64, copy=False)
            s1 = float(vals.sum())
            s2 = float((vals * vals).sum())
            m = s1 / float(n_obs)
            obs_mean[j] = m
            var[j] = max(s2 / float(n_obs) - m * m, 0.0)
        n_hvg = min(int(max_hvgs), n_genes)
        order = np.lexsort((np.arange(n_genes, dtype=np.int64), -var))
        hvg_idx = np.sort(order[:n_hvg])
        M = csr[:, hvg_idx].toarray().astype(np.float64, copy=False)
        impute_mean = obs_mean[hvg_idx]
        if not np.isfinite(M).all():
            bad_i, bad_j = np.where(~np.isfinite(M))
            M[bad_i, bad_j] = impute_mean[bad_j]

    Z, ref_mean, comps = _deterministic_pca_fit(M, n_pcs=n_pcs)
    pbx_ref = {
        "rep": "counts_pca",
        "mode": mode,
        "file_id": str(file_id),
        "shared_latent_id": "",
        "hvg_idx": np.asarray(hvg_idx, dtype=np.int64),
        "hvg_names": np.asarray([g_names[int(i)] for i in hvg_idx], dtype=str),
        "hvg_ids": np.asarray([g_ids[int(i)] for i in hvg_idx], dtype=str),
        "impute_mean": impute_mean,
        "mean": ref_mean,
        "components": comps,
        "n_features": int(Z.shape[1]),
    }
    return Z, pbx_ref


def _align_pbx_columns(
    q_names: Sequence[str],
    q_ids: Sequence[str],
    ref_names: Sequence[str],
    ref_ids: Sequence[str],
    *,
    same_file: bool = False,
    ref_col_idx: Optional[Sequence[int]] = None,
    n_query_cols: Optional[int] = None,
) -> list[int]:
    """Map each reference feature slot to a query column index (-1 when absent).

    Uses exact column indices on same-file self-transfer (0.0 diff even when
    gene_names contain duplicates), prefers unique gene_ids across files when
    they overlap, and falls back to occurrence-order gene_names matching.
    """
    n_q = len(q_names) if n_query_cols is None else int(n_query_cols)
    if same_file and ref_col_idx is not None and len(ref_col_idx) == len(ref_names):
        idxs = [int(i) for i in ref_col_idx]
        if all(0 <= i < n_q for i in idxs):
            return idxs

    q_id_list = [str(g) for g in q_ids]
    r_id_list = [str(g) for g in ref_ids]
    q_nm_list = [str(g) for g in q_names]
    r_nm_list = [str(g) for g in ref_names]

    q_ids_synth = bool(q_id_list) and all(g == f"gene_{i}" for i, g in enumerate(q_id_list))
    r_ids_synth = bool(r_id_list) and all(g == f"gene_{i}" for i, g in enumerate(r_id_list))
    def _match_occurrences(q_list: list[str], r_list: list[str]) -> list[int]:
        occ_map: dict[str, list[int]] = {}
        for idx, key in enumerate(q_list):
            occ_map.setdefault(key, []).append(idx)
        seen_cnt: dict[str, int] = {}
        matched: list[int] = []
        for key in r_list:
            occ = occ_map.get(key)
            k = seen_cnt.get(key, 0)
            seen_cnt[key] = k + 1
            matched.append(occ[k] if (occ is not None and k < len(occ)) else -1)
        return matched

    if q_id_list and r_id_list and not q_ids_synth and not r_ids_synth:
        id_cols = _match_occurrences(q_id_list, r_id_list)
        if any(c >= 0 for c in id_cols):
            return id_cols

    cols = _match_occurrences(q_nm_list, r_nm_list)
    if any(c >= 0 for c in cols):
        return cols
    raise ValueError(
        "Cannot transfer across .pbx files: 0 reference features matched in query .pbx "
        "(checked gene_ids and gene_names)."
    )


def in_gene_order(mat: Any, ids: Sequence[str], ref_ids: Sequence[str]) -> Any:
    """The columns of ``mat`` in the order of ``ref_ids``; as they are, unless the names single out every one of them."""
    ids, ref_ids = [str(g) for g in ids], [str(g) for g in ref_ids]
    at = {g: i for i, g in enumerate(ids)}
    if ids == ref_ids or len(at) < len(ids) or len(set(ref_ids)) < len(ref_ids) or not set(ref_ids) <= set(at):
        return mat
    mat = mat[:] if _is_backed_matrix(mat) and not hasattr(mat, "iloc") else mat
    cols = [at[g] for g in ref_ids]
    return mat.iloc[:, cols] if hasattr(mat, "iloc") else mat[:, cols]


def align_pbx_counts_raw(
    C: Any,
    gene_names: Sequence[str],
    gene_ids: Optional[Sequence[str]],
    pbx_ref: dict[str, Any],
    *,
    query_file_id: str = "",
) -> Any:
    """Align low-dimensional raw counts to reference gene order and apply saved NaN imputation."""
    from scipy import sparse

    if _is_backed_matrix(C):
        C = C[:]
    csr = C.tocsr().copy() if sparse.issparse(C) else sparse.csr_matrix(np.asarray(C, dtype=np.float32))
    csr = csr.astype(np.float32, copy=False)
    q_names = [str(g) for g in gene_names]
    q_ids = [str(g) for g in (gene_ids if gene_ids is not None else q_names)]
    ref_names = [str(g) for g in pbx_ref.get("gene_names", [])]
    ref_ids = [str(g) for g in pbx_ref.get("gene_ids", ref_names)]
    same_file = bool(query_file_id and str(pbx_ref.get("file_id", "")) == query_file_id)

    if ref_names:
        cols = _align_pbx_columns(
            q_names,
            q_ids,
            ref_names,
            ref_ids,
            same_file=same_file,
            ref_col_idx=list(range(len(ref_names))) if same_file and len(ref_names) == csr.shape[1] else None,
            n_query_cols=csr.shape[1],
        )
        n_ref = len(ref_names)
        need_remap = (csr.shape[1] != n_ref) or (cols != list(range(n_ref)))
        if need_remap:
            imp = pbx_ref.get("impute_mean")
            if imp is not None and len(imp) == n_ref:
                M = np.tile(np.asarray(imp, dtype=np.float32)[None, :], (csr.shape[0], 1))
            else:
                M = np.zeros((csr.shape[0], n_ref), dtype=np.float32)
            pdst = [j for j, c in enumerate(cols) if c >= 0]
            psrc = [cols[j] for j in pdst]
            M[:, pdst] = csr[:, psrc].toarray().astype(np.float32, copy=False)
            csr = sparse.csr_matrix(M)

    if csr.data.size and not np.isfinite(csr.data).all():
        M = csr.toarray().astype(np.float64)
        imp = pbx_ref.get("impute_mean")
        for j in range(M.shape[1]):
            bad = ~np.isfinite(M[:, j])
            if bad.any():
                if imp is not None and j < len(imp):
                    fill = float(imp[j])
                else:
                    fm = ~bad
                    fill = float(M[fm, j].mean()) if fm.any() else 0.0
                M[bad, j] = fill
        csr = sparse.csr_matrix(M.astype(np.float32))
    return csr


def transform_pbx_counts_pca(
    C: Any,
    gene_names: Sequence[str],
    gene_ids: Optional[Sequence[str]],
    pbx_ref: dict[str, Any],
    *,
    query_file_id: str = "",
) -> np.ndarray:
    """Align query counts by gene_ids/gene_names (exact indices on same-file) and project into reference PCA space."""
    from scipy import sparse

    if _is_backed_matrix(C):  # every cell is placed on its own, so a few thousand at a time do
        if _stored_by(C) == "csc":
            C = C[:]
        else:
            slabs = (C[a : a + 4096] for a in range(0, max(1, C.shape[0]), 4096))
            return np.concatenate([transform_pbx_counts_pca(C_s, gene_names, gene_ids, pbx_ref, query_file_id=query_file_id) for C_s in slabs])
    csr = C.tocsr().copy() if sparse.issparse(C) else sparse.csr_matrix(np.asarray(C, dtype=np.float32))
    csr = csr.astype(np.float32, copy=False)
    n_cells, n_genes = csr.shape
    q_names = [str(g) for g in gene_names]
    q_ids = [str(g) for g in (gene_ids if gene_ids is not None else q_names)]

    ref_names = [str(g) for g in pbx_ref["hvg_names"]]
    ref_ids = [str(g) for g in pbx_ref.get("hvg_ids", ref_names)]
    n_hvg = len(ref_names)
    same_file = bool(query_file_id and str(pbx_ref.get("file_id", "")) == query_file_id)
    src_cols = _align_pbx_columns(
        q_names,
        q_ids,
        ref_names,
        ref_ids,
        same_file=same_file,
        ref_col_idx=pbx_ref.get("hvg_idx"),
        n_query_cols=n_genes,
    )

    mode = str(pbx_ref["mode"])
    ref_mean = np.asarray(pbx_ref["mean"], dtype=np.float64)
    comps = np.asarray(pbx_ref["components"], dtype=np.float64)
    impute_mean = np.asarray(pbx_ref.get("impute_mean", np.zeros(n_hvg, dtype=np.float64)), dtype=np.float64)

    if mode == "counts_lognorm":
        if csr.data.size:
            bad_d = ~np.isfinite(csr.data)
            if bad_d.any():
                csr.data[bad_d] = 0.0
            neg_d = csr.data < 0.0
            if neg_d.any():
                csr.data[neg_d] = 0.0
        rs = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
        scale = (1e4 / np.maximum(rs, 1.0)).astype(np.float32)
        csr = sparse.diags(scale, format="csr") @ csr
        csr = csr.tocsr()
        csr.data = np.log1p(csr.data)

        M = np.zeros((n_cells, n_hvg), dtype=np.float64)
        present_dst = [j for j, c in enumerate(src_cols) if c >= 0]
        present_src = [src_cols[j] for j in present_dst]
        M[:, present_dst] = csr[:, present_src].toarray().astype(np.float64, copy=False)
    else:
        M = np.tile(impute_mean[None, :], (n_cells, 1))
        present_dst = [j for j, c in enumerate(src_cols) if c >= 0]
        present_src = [src_cols[j] for j in present_dst]
        sub = csr[:, present_src].toarray().astype(np.float64, copy=False)
        bad = ~np.isfinite(sub)
        if bad.any():
            rb, cb = np.where(bad)
            sub[rb, cb] = impute_mean[np.asarray(present_dst, dtype=np.int64)[cb]]
        M[:, present_dst] = sub

    Z = ((M - ref_mean) @ comps.T).astype(np.float32, copy=False)
    return np.ascontiguousarray(Z, dtype=np.float32)


def read_pbx_identity(source: str | os.PathLike[str] | PbxReader) -> tuple[str, str]:
    """Return ``(file_id, shared_latent_id)`` from a `.pbx` source without reading counts."""
    if isinstance(source, PbxReader):
        return source.file_id, source.shared_latent_id
    with PbxReader(source) as r:
        return r.file_id, r.shared_latent_id


def check_pbx_latent_compatibility(
    query_file_id: str,
    query_shared_id: str,
    pbx_ref: dict[str, Any],
) -> None:
    """Refuse unaligned cross-file per-file `.pbx` `latent` transfer loudly with `ValueError`."""
    ref_file_id = str(pbx_ref.get("file_id", ""))
    ref_shared_id = str(pbx_ref.get("shared_latent_id", ""))
    if ref_file_id and query_file_id == ref_file_id:
        return
    if ref_shared_id and query_shared_id and query_shared_id == ref_shared_id:
        return
    raise ValueError(
        "Cannot transfer per-file PBX 'latent' coordinates across different .pbx files without a shared "
        "embedding basis ID. Each file's 'latent' block lives in its own unaligned coordinate system. "
        "Pass aligned embeddings explicitly, or fit and predict with gene-aligned counts "
        "(e.g. CLI `--rep counts` or `fissure.tl.fissure(path, use_rep='X')`)."
    )


def load_pbx_matrix_with_ref(
    source: str | os.PathLike[str] | PbxReader,
    *,
    rep: str = "auto",
    pbx_ref: Optional[dict[str, Any]] = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the clustering/transfer matrix from a `.pbx` source together with its provenance/projection spec."""
    if rep not in ("auto", "latent", "counts"):
        raise ValueError(f"Unsupported .pbx representation {rep!r}; expected 'auto', 'latent', or 'counts'.")
    owns = not isinstance(source, PbxReader)
    reader = PbxReader(source) if owns else source
    try:
        if pbx_ref is not None:
            ref_rep = str(pbx_ref.get("rep", ""))
            if ref_rep == "latent":
                if rep == "counts":
                    raise ValueError("Reference was fitted on PBX 'latent' coordinates; cannot transfer using rep='counts'.")
                lat = reader.latent()
                if lat is None or lat.ndim != 2 or lat.shape[0] != reader.n_cells or lat.shape[1] <= 0:
                    raise ValueError(
                        "Reference was fitted on PBX 'latent' coordinates, but query .pbx has no 'latent' block."
                    )
                check_pbx_latent_compatibility(reader.file_id, reader.shared_latent_id, pbx_ref)
                return np.ascontiguousarray(lat, dtype=np.float32), pbx_ref
            if ref_rep == "counts_pca":
                C = reader.read_counts_csr()
                g_names, g_ids = _pbx_feature_keys(reader)
                return transform_pbx_counts_pca(C, g_names, g_ids, pbx_ref, query_file_id=reader.file_id), pbx_ref
            if ref_rep == "counts_raw":
                C = reader.read_counts_csr()
                g_names, g_ids = _pbx_feature_keys(reader)
                return align_pbx_counts_raw(C, g_names, g_ids, pbx_ref, query_file_id=reader.file_id), pbx_ref

        if rep in ("auto", "latent"):
            lat = reader.latent()
            if lat is not None and lat.ndim == 2 and lat.shape[0] == reader.n_cells and lat.shape[1] > 0:
                spec = {
                    "rep": "latent",
                    "file_id": reader.file_id,
                    "shared_latent_id": reader.shared_latent_id,
                    "n_features": int(lat.shape[1]),
                }
                return np.ascontiguousarray(lat, dtype=np.float32), spec
            if rep == "latent":
                raise PbxError(f"PBX source {reader.path!r} does not contain a 'latent' block.")

        C = reader.read_counts_csr()
        g_names, g_ids = _pbx_feature_keys(reader)
        if C.shape[1] > _PBX_PCA_DIM_THRESHOLD and C.shape[0] > 2:
            return fit_pbx_counts_pca(C, g_names, g_ids, file_id=reader.file_id)
        impute_raw = None
        if C.data.size and not np.isfinite(C.data).all():
            M = C.toarray().astype(np.float64)
            impute_raw = np.zeros(M.shape[1], dtype=np.float64)
            for j in range(M.shape[1]):
                fm = np.isfinite(M[:, j])
                impute_raw[j] = float(M[fm, j].mean()) if fm.any() else 0.0
            bad_i, bad_j = np.where(~np.isfinite(M))
            M[bad_i, bad_j] = impute_raw[bad_j]
            from scipy import sparse

            C = sparse.csr_matrix(M.astype(np.float32))
        spec = {
            "rep": "counts_raw",
            "file_id": reader.file_id,
            "shared_latent_id": "",
            "gene_names": np.asarray(g_names, dtype=str),
            "gene_ids": np.asarray(g_ids, dtype=str),
            "n_features": int(C.shape[1]),
        }
        if impute_raw is not None:
            spec["impute_mean"] = impute_raw
        return C, spec
    finally:
        if owns:
            reader.close()


def load_pbx_matrix(
    source: str | os.PathLike[str] | PbxReader,
    *,
    rep: str = "auto",
    pbx_ref: Optional[dict[str, Any]] = None,
) -> Any:
    """Load the clustering/transfer matrix from a `.pbx` path, URL, or open `PbxReader`."""
    X, _ = load_pbx_matrix_with_ref(source, rep=rep, pbx_ref=pbx_ref)
    return X
