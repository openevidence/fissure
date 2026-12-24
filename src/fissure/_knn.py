"""One Euclidean neighbour order on CPU and CUDA, including repeated points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit


# Packed neighbour IDs address the entire quadrature mesh. The tiling budget
# limits temporary memory, never the reference set searched by a query.
INDEX_TYPE = np.uint16
CAPACITY = int(np.iinfo(INDEX_TYPE).max) + 1
_TILE_BYTES = 128 * 1024**2


def resolve_device(device: str = "auto") -> str:
    if device == "cpu":
        return device
    if device not in ("auto", "cuda"):
        raise ValueError(f"Unsupported device {device!r}; use 'auto', 'cpu' or 'cuda'.")
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if device == "cuda":
        raise RuntimeError("CUDA device requested, but PyTorch with CUDA is not available.")
    return "cpu"


@njit(cache=True, nogil=True)
def _shortlist(blocks, spread_blocks, has_spread, nref, query, count, exclude):
    """Rank direct squared distances, keeping one bounded max heap per row.

    A column-major tile across reference sites makes the inner update SIMD
    friendly and avoids allocating a queries-by-reference score matrix.
    """
    n, d = query.shape
    width = blocks.shape[2]
    buf = np.empty(width)
    best = np.full((n, count), np.inf)
    out = np.full((n, count), -1, np.int32)
    for b in range(len(blocks)):
        offset = b * width
        for row in range(n):
            if has_spread:
                for t in range(width):
                    buf[t] = spread_blocks[b, t]
            else:
                buf[:] = 0.0
            for h in range(d):
                a = query[row, h]
                for t in range(width):
                    diff = blocks[b, h, t] - a
                    buf[t] += diff * diff
            if offset <= exclude[row] < offset + width:
                buf[exclude[row] - offset] = np.inf
            for t in range(min(width, nref - offset)):
                value = buf[t]
                if value >= best[row, 0]:
                    continue
                slot = 0
                while 2 * slot + 1 < count:
                    child = 2 * slot + 1
                    # Pop the largest (distance, ID) pair on a tie. IDs
                    # arrive in ascending order, so a later equal-distance
                    # candidate never beats the root and sinks no further
                    # than an equal-distance child.
                    other = child + 1
                    if other < count and (
                        best[row, other] > best[row, child]
                        or (best[row, other] == best[row, child] and out[row, other] > out[row, child])
                    ):
                        child = other
                    if value >= best[row, child]:
                        break
                    out[row, slot] = out[row, child]
                    best[row, slot] = best[row, child]
                    slot = child
                best[row, slot] = value
                out[row, slot] = offset + t
    return out



@njit(cache=True, nogil=True)
def _shortlist_dual(blocks, spread_blocks, nref, query, count, exclude):
    """Rank raw Euclidean and spread-corrected squared distances in one tiled pass."""
    n, d = query.shape
    width = blocks.shape[2]
    buf_raw = np.empty(width)
    buf_sp = np.empty(width)
    best_sp = np.full((n, count), np.inf)
    out_sp = np.full((n, count), -1, np.int32)
    best_raw = np.full((n, count), np.inf)
    out_raw = np.full((n, count), -1, np.int32)
    for b in range(len(blocks)):
        offset = b * width
        limit = min(width, nref - offset)
        for row in range(n):
            for t in range(width):
                buf_raw[t] = 0.0
                buf_sp[t] = spread_blocks[b, t]
            for h in range(d):
                a = query[row, h]
                for t in range(width):
                    diff = blocks[b, h, t] - a
                    sq = diff * diff
                    buf_raw[t] += sq
                    buf_sp[t] += sq
            if offset <= exclude[row] < offset + width:
                omit = exclude[row] - offset
                buf_raw[omit] = np.inf
                buf_sp[omit] = np.inf
            for t in range(limit):
                v_raw = buf_raw[t]
                if v_raw < best_raw[row, 0]:
                    slot = 0
                    while 2 * slot + 1 < count:
                        child = 2 * slot + 1
                        other = child + 1
                        if other < count and (
                            best_raw[row, other] > best_raw[row, child]
                            or (best_raw[row, other] == best_raw[row, child] and out_raw[row, other] > out_raw[row, child])
                        ):
                            child = other
                        if v_raw >= best_raw[row, child]:
                            break
                        out_raw[row, slot] = out_raw[row, child]
                        best_raw[row, slot] = best_raw[row, child]
                        slot = child
                    best_raw[row, slot] = v_raw
                    out_raw[row, slot] = offset + t
                v_sp = buf_sp[t]
                if v_sp < best_sp[row, 0]:
                    slot = 0
                    while 2 * slot + 1 < count:
                        child = 2 * slot + 1
                        other = child + 1
                        if other < count and (
                            best_sp[row, other] > best_sp[row, child]
                            or (best_sp[row, other] == best_sp[row, child] and out_sp[row, other] > out_sp[row, child])
                        ):
                            child = other
                        if v_sp >= best_sp[row, child]:
                            break
                        out_sp[row, slot] = out_sp[row, child]
                        best_sp[row, slot] = best_sp[row, child]
                        slot = child
                    best_sp[row, slot] = v_sp
                    out_sp[row, slot] = offset + t
    return out_sp, out_raw

def _cpu_candidates(ref, query, count, exclude, ref_spread=None):
    # Cache tiling only: one KB per feature, 64 queries sharing each tile.
    # This honours NUMBA_NUM_THREADS without enabling a non-reentrant
    # parallel runtime or modifying the caller's BLAS thread settings.
    width = min(128, len(ref))
    rows = 64
    block_count, remainder = divmod(len(ref), width)
    blocks = np.zeros((block_count + bool(remainder), ref.shape[1], width))
    stop = block_count * width
    blocks[:block_count] = ref[:stop].reshape(block_count, width, -1).transpose(0, 2, 1)
    if remainder:
        blocks[-1, :, :remainder] = ref[stop:].T
    has_spread = ref_spread is not None
    spread_blocks = np.zeros((block_count + bool(remainder), width))
    if has_spread:
        spread_blocks[:block_count] = ref_spread[:stop].reshape(block_count, width)
        if remainder:
            spread_blocks[-1, :remainder] = ref_spread[stop:]

    def batch(lo):
        part = query[lo:lo + rows]
        return _shortlist(blocks, spread_blocks, has_spread, len(ref), part, count, exclude[lo:lo + rows])

    # Bound queued jobs as well as working storage for long query streams.
    workers = min(get_num_threads(), (len(query) + rows - 1) // rows)
    if not workers:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(query), rows * workers):
            end = min(start + rows * workers, len(query))
            ids = np.vstack(list(pool.map(batch, range(start, end, rows))))
            yield start, query[start:end], ids



def _cpu_candidates_dual(ref, query, count, exclude, ref_spread):
    width = min(128, len(ref))
    rows = 64
    block_count, remainder = divmod(len(ref), width)
    blocks = np.zeros((block_count + bool(remainder), ref.shape[1], width))
    stop = block_count * width
    blocks[:block_count] = ref[:stop].reshape(block_count, width, -1).transpose(0, 2, 1)
    if remainder:
        blocks[-1, :, :remainder] = ref[stop:].T
    spread_blocks = np.zeros((block_count + bool(remainder), width))
    spread_blocks[:block_count] = ref_spread[:stop].reshape(block_count, width)
    if remainder:
        spread_blocks[-1, :remainder] = ref_spread[stop:]

    def batch(lo):
        part = query[lo:lo + rows]
        return _shortlist_dual(blocks, spread_blocks, len(ref), part, count, exclude[lo:lo + rows])

    workers = min(get_num_threads(), (len(query) + rows - 1) // rows)
    if not workers:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(query), rows * workers):
            end = min(start + rows * workers, len(query))
            res = list(pool.map(batch, range(start, end, rows)))
            ids_sp = np.vstack([r[0] for r in res])
            ids_raw = np.vstack([r[1] for r in res])
            yield start, query[start:end], ids_sp, ids_raw

@njit(cache=True, nogil=True)
def _direct(ref, query, ids, ref_spread, query_spread, has_spread):
    """Recompute the shortlisted distances without a difference of large norms."""
    dist2 = np.empty(ids.shape, np.float64)
    for i in range(len(query)):
        qi = query_spread[i] if has_spread else 0.0
        for t in range(ids.shape[1]):
            j = ids[i, t]
            s = qi + ref_spread[j] if has_spread else 0.0
            for k in range(ref.shape[1]):
                dx = ref[j, k] - query[i, k]
                s += dx * dx
            dist2[i, t] = s
    return dist2


def _cuda_candidates(ref, query, count, exclude_self, ref_spread=None):
    import torch

    # |x|^2 is constant within a query row. Subtracting large norms this
    # way is only used to form a shortlist, never for the reported radii.
    norm = np.einsum("ij,ij->i", ref, ref)
    if ref_spread is not None:
        norm = norm + ref_spread
    rows = max(1, _TILE_BYTES // (8 * (len(ref) + 3 * count)))
    x = torch.as_tensor(ref, device="cuda")
    bias = torch.as_tensor(norm, device="cuda")[None, :]
    # Transfer shortlists in blocks, even for a one-neighbour assignment:
    # a round trip for every score tile would synchronize thousands of
    # times. The query buffer and indices have a separate tile budget.
    block = max(1, _TILE_BYTES // (8 * (ref.shape[1] + count)))
    for start in range(0, len(query), block):
        q = query[start:start + block]
        batch = torch.as_tensor(q, device="cuda")
        result = torch.empty((len(q), count), dtype=torch.int32, device="cuda")
        for offset in range(0, len(q), rows):
            b = batch[offset:offset + rows]
            s = torch.addmm(bias, b, x.T, alpha=-2.0)
            if exclude_self:
                s.diagonal(start + offset).fill_(float("inf"))
            output = result[offset:offset + len(b)]
            if count == 2:
                # For a nearest site and its runner-up two direct minima
                # are cheaper than a general top-k. Exact reranking and
                # full-row tie resolution below apply to both algorithms.
                first = s.argmin(dim=1)
                output[:, 0] = first
                s.scatter_(1, first[:, None], float("inf"))
                output[:, 1] = s.argmin(dim=1)
            else:
                output[:] = s.topk(count, dim=1, largest=False, sorted=False).indices
            del s
        yield start, q, result.cpu().numpy()



def _cuda_candidates_dual(ref, query, count, exclude_self, ref_spread):
    """Extract raw-Euclidean and spread-corrected shortlists from one GEMM per tile."""
    import torch

    norm = np.einsum("ij,ij->i", ref, ref)
    rows = max(1, _TILE_BYTES // (8 * (len(ref) + 2 * 3 * count)))
    x = torch.as_tensor(ref, device="cuda")
    bias = torch.as_tensor(norm, device="cuda")[None, :]
    sp_t = torch.as_tensor(ref_spread, device="cuda")[None, :]
    block = max(1, _TILE_BYTES // (8 * (ref.shape[1] + 2 * 3 * count)))
    for start in range(0, len(query), block):
        q = query[start:start + block]
        batch = torch.as_tensor(q, device="cuda")
        res_sp = torch.empty((len(q), count), dtype=torch.int32, device="cuda")
        res_raw = torch.empty((len(q), count), dtype=torch.int32, device="cuda")
        for offset in range(0, len(q), rows):
            b = batch[offset:offset + rows]
            s = torch.addmm(bias, b, x.T, alpha=-2.0)
            if exclude_self:
                s.diagonal(start + offset).fill_(float("inf"))
            out_raw = res_raw[offset:offset + len(b)]
            out_sp = res_sp[offset:offset + len(b)]
            if count == 2:
                first = s.argmin(dim=1)
                out_raw[:, 0] = first
                saved = s.gather(1, first[:, None])
                s.scatter_(1, first[:, None], float("inf"))
                out_raw[:, 1] = s.argmin(dim=1)
                s.scatter_(1, first[:, None], saved)
                s.add_(sp_t)
                first_sp = s.argmin(dim=1)
                out_sp[:, 0] = first_sp
                s.scatter_(1, first_sp[:, None], float("inf"))
                out_sp[:, 1] = s.argmin(dim=1)
            else:
                out_raw[:] = s.topk(count, dim=1, largest=False, sorted=False).indices
                s.add_(sp_t)
                out_sp[:] = s.topk(count, dim=1, largest=False, sorted=False).indices
            del s
        yield start, q, res_sp.cpu().numpy(), res_raw.cpu().numpy()

@njit(cache=True, nogil=True)
def _sift(row, i, end):
    key = row[i]
    while 2 * i + 1 < end:
        j = 2 * i + 1
        if j + 1 < end and row[j + 1] > row[j]:
            j += 1
        if row[j] <= key:
            break
        row[i] = row[j]
        i = j
    row[i] = key


@njit(cache=True, nogil=True)
def _sort_ids(row):
    """In-place heapsort on equal distances, without allocating per tie."""
    for i in range(len(row) // 2 - 1, -1, -1):
        _sift(row, i, len(row))
    for end in range(len(row) - 1, 0, -1):
        row[0], row[end] = row[end], row[0]
        _sift(row, 0, end)


@njit(cache=True, nogil=True)
def _gather(ids, d2, order):
    # The initial order need not be stable. Sort by reference ID inside
    # each run of equal distances, regardless of the shortlist order.
    answer = np.empty_like(ids)
    dist = np.empty_like(d2)
    for i in range(len(order)):
        a = 0
        for j in range(order.shape[1]):
            h = order[i, j]
            v = d2[i, h]
            dist[i, j] = v
            answer[i, j] = ids[i, h]
            if j and dist[i, j - 1] != v:
                if j > a + 1:
                    _sort_ids(answer[i, a:j])
                a = j
        if order.shape[1] > a + 1:
            _sort_ids(answer[i, a:])
    return answer, dist


def _ordered_chunk(ref, query, ids, ref_spread, query_spread, has_spread, empty):
    d2 = _direct(
        ref,
        query,
        ids,
        ref_spread if has_spread else empty,
        query_spread if has_spread else empty,
        has_spread,
    )
    return _gather(ids, d2, np.argsort(d2, axis=1, kind="stable"))


def _ordered(ref, query, ids, ref_spread=None, query_spread=None):
    has_spread = ref_spread is not None
    empty = np.empty(0, np.float64)
    n = len(query)
    # Scale thread count by FLOPs so tiny k=2 Voronoi reranks stay overhead-free
    # while large kNN reranks saturate threads without vstack copies.
    work = n * ids.shape[1] * ref.shape[1]
    workers = min(get_num_threads(), work // (128 * 128 * 64))
    if workers <= 1:
        return _ordered_chunk(ref, query, ids, ref_spread, query_spread, has_spread, empty)
    out_ids = np.empty_like(ids)
    out_d2 = np.empty(ids.shape, np.float64)
    step = (n + workers - 1) // workers
    slices = [slice(lo, min(lo + step, n)) for lo in range(0, n, step)]

    def run(sl):
        q_sp = query_spread[sl] if has_spread else None
        oi, od = _ordered_chunk(ref, query[sl], ids[sl], ref_spread, q_sp, has_spread, empty)
        out_ids[sl] = oi
        out_d2[sl] = od

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, slices))
    return out_ids, out_d2




def _pack_ref_blocks(ref, ref_spread=None):
    width = 128
    nref, d = ref.shape
    nb = (nref + width - 1) // width
    blocks = np.zeros((nb, d, width), dtype=np.float64)
    full = nref // width
    if full:
        blocks[:full] = ref[:full * width].reshape(full, width, d).transpose(0, 2, 1)
    rem = nref - full * width
    if rem:
        blocks[full, :, :rem] = ref[full * width:].T
    if ref_spread is not None:
        sp_blocks = np.zeros((nb, width), dtype=np.float64)
        if full:
            sp_blocks[:full] = ref_spread[:full * width].reshape(full, width)
        if rem:
            sp_blocks[full, :rem] = ref_spread[full * width:]
    else:
        sp_blocks = np.empty((0, 0), dtype=np.float64)
    return blocks, sp_blocks


@njit(cache=True, nogil=True)
def _count_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, r0, r1, ic, bc):
    """Thread-safe SIMD-tiled count of strict-inner (< dk - tol) and boundary-tied (|d2 - dk| <= tol) neighbours."""
    nb, d, width = blocks.shape
    buf = np.empty(width, np.float64)
    for r in range(r0, r1):
        lo = dk[r] - tol[r]
        hi = dk[r] + tol[r]
        qsp = q_sp[r] if has_sp else 0.0
        ex = exclude[r]
        a = 0
        c = 0
        for b in range(nb):
            off = b * width
            lim = min(width, nref - off)
            if has_sp:
                for t in range(width):
                    buf[t] = sp_blocks[b, t] + qsp
            else:
                for t in range(width):
                    buf[t] = 0.0
            for h in range(d):
                qv = query[r, h]
                for t in range(width):
                    df = blocks[b, h, t] - qv
                    buf[t] += df * df
            if off <= ex < off + width:
                buf[ex - off] = np.inf
            for t in range(lim):
                v = buf[t]
                if v < lo:
                    a += 1
                elif v <= hi:
                    c += 1
        ic[r] = a
        bc[r] = c


@njit(cache=True, nogil=True)
def _fill_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, indptr, r0, r1, indices, d2_vals, is_bnd):
    """Thread-safe SIMD-tiled fill of exact inner and boundary-tied CSR neighbour shells."""
    nb, d, width = blocks.shape
    buf = np.empty(width, np.float64)
    for r in range(r0, r1):
        lo = dk[r] - tol[r]
        hi = dk[r] + tol[r]
        qsp = q_sp[r] if has_sp else 0.0
        ex = exclude[r]
        p = indptr[r]
        for b in range(nb):
            off = b * width
            lim = min(width, nref - off)
            if has_sp:
                for t in range(width):
                    buf[t] = sp_blocks[b, t] + qsp
            else:
                for t in range(width):
                    buf[t] = 0.0
            for h in range(d):
                qv = query[r, h]
                for t in range(width):
                    df = blocks[b, h, t] - qv
                    buf[t] += df * df
            if off <= ex < off + width:
                buf[ex - off] = np.inf
            for t in range(lim):
                v = buf[t]
                if v < lo:
                    indices[p] = off + t
                    d2_vals[p] = v
                    is_bnd[p] = 0
                    p += 1
                elif v <= hi:
                    indices[p] = off + t
                    d2_vals[p] = dk[r]
                    is_bnd[p] = 1
                    p += 1




def wilkinson_tol(sites, dk):
    """Exact Wilkinson direct-difference floating-point tie tolerance on centered sites."""
    gamma = (sites.shape[1] + 4) * np.finfo(np.float64).eps
    sdk = np.sqrt(np.maximum(dk, 0.0))
    return gamma * (2.0 * sdk * (2.0 * np.linalg.norm(sites, axis=1) + sdk) + dk)


def _count_shells_impl(ref, query, dk, tol, exclude, ref_spread=None, query_spread=None):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    dk = np.ascontiguousarray(dk, dtype=np.float64)
    tol = np.ascontiguousarray(tol, dtype=np.float64)
    exclude = np.ascontiguousarray(exclude, dtype=np.int64)
    nq = len(query)
    has_sp = ref_spread is not None
    ref_sp = np.ascontiguousarray(ref_spread, dtype=np.float64) if has_sp else np.empty(0, dtype=np.float64)
    q_sp = np.ascontiguousarray(query_spread, dtype=np.float64) if has_sp else np.empty(0, dtype=np.float64)
    if nq == 0:
        return None, None, has_sp, q_sp, exclude, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 1, 0
    blocks, sp_blocks = _pack_ref_blocks(ref, ref_sp if has_sp else None)
    nref = len(ref)
    ic = np.zeros(nq, dtype=np.int64)
    bc = np.zeros(nq, dtype=np.int64)
    jobs = min(get_num_threads(), max(1, nq // 128))
    step = (nq + jobs - 1) // jobs
    if jobs == 1:
        _count_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, 0, nq, ic, bc)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(
                lambda r0: _count_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, r0, min(nq, r0 + step), ic, bc),
                range(0, nq, step),
            ))
    return blocks, sp_blocks, has_sp, q_sp, exclude, ic, bc, jobs, step


def _fill_shells_impl(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, ic, bc, jobs, step):
    nq = len(query)
    indptr = np.zeros(nq + 1, dtype=np.int64)
    np.cumsum(ic + bc, out=indptr[1:])
    nnz = int(indptr[nq])
    indices = np.empty(nnz, dtype=np.int32)
    d2_vals = np.empty(nnz, dtype=np.float64)
    is_bnd = np.empty(nnz, dtype=np.int8)
    if jobs == 1:
        _fill_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, indptr, 0, nq, indices, d2_vals, is_bnd)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(
                lambda r0: _fill_shell_chunk(blocks, sp_blocks, has_sp, nref, query, q_sp, dk, tol, exclude, indptr, r0, min(nq, r0 + step), indices, d2_vals, is_bnd),
                range(0, nq, step),
            ))
    return indptr, indices, d2_vals, is_bnd


def _tie_shells_impl(ref, query, dk, tol, exclude, ref_spread=None, query_spread=None):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    dk = np.ascontiguousarray(dk, dtype=np.float64)
    tol = np.ascontiguousarray(tol, dtype=np.float64)
    if len(query) == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    blocks, sp_blocks, has_sp, q_sp, ex_arr, ic, bc, jobs, step = _count_shells_impl(
        ref, query, dk, tol, exclude, ref_spread=ref_spread, query_spread=query_spread
    )
    indptr, indices, d2_vals, is_bnd = _fill_shells_impl(
        blocks, sp_blocks, has_sp, len(ref), query, q_sp, dk, tol, ex_arr, ic, bc, jobs, step
    )
    return indptr, indices, d2_vals, is_bnd, ic, bc


def tie_shells(sites, dk, tol, spread=None):
    """Return exact CSR inner and Wilkinson boundary-tied self-neighbour shells (zero hash, CPU==CUDA)."""
    exclude = np.arange(len(sites), dtype=np.int64)
    return _tie_shells_impl(sites, sites, dk, tol, exclude, ref_spread=spread, query_spread=spread)


def query_tie_shells(ref, query, dk, tol):
    """Return exact CSR inner and Wilkinson boundary-tied query-to-reference shells (zero hash, CPU==CUDA)."""
    exclude = np.full(len(query), -1, dtype=np.int64)
    return _tie_shells_impl(ref, query, dk, tol, exclude, ref_spread=None, query_spread=None)


def _rank(ref, query, k, device, exclude_self, spread=None):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    ref_spread = None if spread is None else np.ascontiguousarray(spread, dtype=np.float64)
    available = len(ref) - int(exclude_self)
    if not 1 <= k <= available:
        raise ValueError(f"Expected 1 to {available} neighbours, got {k}.")
    idx = np.empty((len(query), k), dtype=np.int32)
    dist = np.empty((len(query), k), dtype=np.float64)
    gamma = (ref.shape[1] + 4) * np.finfo(np.float64).eps
    extra = min(k + 1, available)
    if device == "cpu":
        omit = np.arange(len(query)) if exclude_self else np.full(len(query), -1)
        need = k
        for start, part, ids in _cpu_candidates(ref, query, need, omit, ref_spread=ref_spread):
            rows = slice(start, start + len(part))
            q_sp = None if ref_spread is None else ref_spread[rows]
            ii, dd = _ordered(ref, part, ids, ref_spread, q_sp)
            idx[rows] = ii[:, :k]
            dist[rows] = np.sqrt(dd[:, :k])
        return idx, dist

    # A dot-product shortlist can lose a close competitor to cancellation
    # in the norms. Compare direct radii at its boundary with a forward
    # error bound, including both scores and both products. If unresolved,
    # re-rank the *whole* reference in a tiled direct-distance heap (also
    # resolves ties by ID without an O(n log n) full-row sort).
    need = k
    for start, block, ids in _cuda_candidates(ref, query, extra, exclude_self, ref_spread=ref_spread):
        target = slice(start, start + len(block))
        q_sp = None if ref_spread is None else ref_spread[target]
        ii, dd = _ordered(ref, block, ids, ref_spread, q_sp)
        if extra > k:
            bound = 2.0 * np.linalg.norm(block, axis=1) + np.sqrt(dd[:, -1])
            uncertain = np.flatnonzero(dd[:, -1] - dd[:, -2] <= 4 * gamma * bound**2)
            if len(uncertain):
                omit = start + uncertain if exclude_self else np.full(len(uncertain), -1)
                for lo, part, exact in _cpu_candidates(ref, block[uncertain], need, omit, ref_spread=ref_spread):
                    rows = uncertain[lo:lo + len(part)]
                    q_u = None if q_sp is None else q_sp[rows]
                    ii[rows, :need], dd[rows, :need] = _ordered(ref, part, exact, ref_spread, q_u)
        idx[target] = ii[:, :k]
        dist[target] = np.sqrt(dd[:, :k])
    return idx, dist



def _rank_dual(ref, query, k, device, exclude_self, spread):
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    ref_spread = np.ascontiguousarray(spread, dtype=np.float64)
    available = len(ref) - int(exclude_self)
    if not 1 <= k <= available:
        raise ValueError(f"Expected 1 to {available} neighbours, got {k}.")
    idx_sp = np.empty((len(query), k), dtype=np.int32)
    dist_sp = np.empty((len(query), k), dtype=np.float64)
    idx_raw = np.empty((len(query), k), dtype=np.int32)
    dist_raw = np.empty((len(query), k), dtype=np.float64)
    gamma = (ref.shape[1] + 4) * np.finfo(np.float64).eps
    extra = min(k + 1, available)
    need = k
    if device == "cpu":
        omit = np.arange(len(query)) if exclude_self else np.full(len(query), -1)
        for start, part, ids_sp, ids_raw in _cpu_candidates_dual(ref, query, need, omit, ref_spread):
            rows = slice(start, start + len(part))
            q_sp = ref_spread[rows]
            ii_sp, dd_sp = _ordered(ref, part, ids_sp, ref_spread, q_sp)
            ii_raw, dd_raw = _ordered(ref, part, ids_raw, None, None)
            idx_sp[rows] = ii_sp[:, :k]
            dist_sp[rows] = np.sqrt(dd_sp[:, :k])
            idx_raw[rows] = ii_raw[:, :k]
            dist_raw[rows] = np.sqrt(dd_raw[:, :k])
        return (idx_sp, dist_sp), (idx_raw, dist_raw)

    for start, block, ids_sp, ids_raw in _cuda_candidates_dual(ref, query, extra, exclude_self, ref_spread):
        target = slice(start, start + len(block))
        q_sp = ref_spread[target]
        ii_sp, dd_sp = _ordered(ref, block, ids_sp, ref_spread, q_sp)
        ii_raw, dd_raw = _ordered(ref, block, ids_raw, None, None)
        if extra > k:
            b_norm = 2.0 * np.linalg.norm(block, axis=1)
            bound_sp = b_norm + np.sqrt(dd_sp[:, -1])
            unc_sp = np.flatnonzero(dd_sp[:, -1] - dd_sp[:, -2] <= 4 * gamma * bound_sp**2)
            if len(unc_sp):
                omit = start + unc_sp if exclude_self else np.full(len(unc_sp), -1)
                for lo, part, exact in _cpu_candidates(ref, block[unc_sp], need, omit, ref_spread=ref_spread):
                    rows = unc_sp[lo:lo + len(part)]
                    ii_sp[rows, :need], dd_sp[rows, :need] = _ordered(ref, part, exact, ref_spread, q_sp[rows])
            bound_raw = b_norm + np.sqrt(dd_raw[:, -1])
            unc_raw = np.flatnonzero(dd_raw[:, -1] - dd_raw[:, -2] <= 4 * gamma * bound_raw**2)
            if len(unc_raw):
                omit = start + unc_raw if exclude_self else np.full(len(unc_raw), -1)
                for lo, part, exact in _cpu_candidates(ref, block[unc_raw], need, omit, ref_spread=None):
                    rows = unc_raw[lo:lo + len(part)]
                    ii_raw[rows, :need], dd_raw[rows, :need] = _ordered(ref, part, exact, None, None)
        idx_sp[target] = ii_sp[:, :k]
        dist_sp[target] = np.sqrt(dd_sp[:, :k])
        idx_raw[target] = ii_raw[:, :k]
        dist_raw[target] = np.sqrt(dd_raw[:, :k])
    return (idx_sp, dist_sp), (idx_raw, dist_raw)

@njit(cache=True, nogil=True)
def _nearest_box(boxes, low, high, witness, ids, query):
    """Search all boxes not excluded by coordinate-wise lower bounds.

    Every bound is a sum of squares in the same feature order as the
    literal scan. Each absolute difference to the box is no greater than
    the difference to any site in it. Rounding, squaring and adding are
    monotone here. Equality cannot prune: a tied site can have a lower ID.
    """
    count, d, width = boxes.shape
    n = len(query)
    best = np.empty(n)
    labels = np.empty(n, np.int32)
    bound = np.zeros((n, count))
    upper = np.empty(count)
    for i in range(n):
        upper[:] = 0.0
        for j in range(d):
            x = query[i, j]
            for b in range(count):
                gap = max(low[j, b] - x, x - high[j, b], 0.0)
                bound[i, b] += gap * gap
                delta = witness[j, b] - x
                upper[b] += delta * delta
        box = np.argmin(upper)
        best[i] = upper[box]
        labels[i] = ids[box * width]
    values = np.empty(width)
    for b in range(count):
        first = b * width
        for i in range(n):
            if bound[i, b] > best[i]:
                continue
            values[:] = 0.0
            for j in range(d):
                x = query[i, j]
                for t in range(width):
                    delta = boxes[b, j, t] - x
                    values[t] += delta * delta
            distance, label = best[i], labels[i]
            for t in range(min(width, len(ids) - first)):
                value = values[t]
                if value > distance:
                    continue
                site = ids[first + t]
                if value < distance or site < label:
                    distance, label = value, site
            best[i], labels[i] = distance, label
    return labels


def voronoi(sites, device):
    """Build one reusable nearest-site query for a whole input stream."""
    if device == "cuda":
        return lambda q: query_knn(sites, q, 1, device)[0][:, 0]
    from scipy.spatial import cKDTree

    # As in the CPU heap, pack 128 doubles per coordinate per tile.
    # The tree is only a permutation, never a search radius or approximation.
    width = min(128, len(sites))
    rows = 64
    ids = cKDTree(sites, leafsize=width).indices.astype(np.int32)
    padding = np.repeat(ids[-1], -len(ids) % width)
    data = sites[np.concatenate((ids, padding))]
    boxes = np.ascontiguousarray(data.reshape(-1, width, sites.shape[1]).transpose(0, 2, 1))
    low = np.ascontiguousarray(boxes.min(axis=2).T)
    high = np.ascontiguousarray(boxes.max(axis=2).T)
    witness = np.ascontiguousarray(boxes[:, :, 0].T)

    def nearest(query):
        out = np.empty(len(query), dtype=np.int32)

        def batch(lo):
            q = query[lo:lo + rows]
            out[lo:lo + rows] = _nearest_box(boxes, low, high, witness, ids, q)

        with ThreadPoolExecutor(max_workers=get_num_threads()) as pool:
            list(pool.map(batch, range(0, len(query), rows)))
        return out

    return nearest


def query_knn(X_ref, X_query, k: int, device: str = "auto"):
    """Rank the whole reference for each query. Equal distances use row ID."""
    return _rank(X_ref, X_query, k, resolve_device(device), False)


def compute_knn(X, k: int, device: str = "auto", spread=None):
    """Leave the query itself out, not other rows with identical coordinates."""
    return _rank(X, X, k, resolve_device(device), True, spread=spread)


def compute_knn_dual(X, k: int, device: str = "auto", spread=None):
    """Compute spread-corrected and raw-Euclidean self-kNN in one distance pass."""
    dev = resolve_device(device)
    if spread is None:
        res = _rank(X, X, k, dev, True, spread=None)
        return res, res
    return _rank_dual(X, X, k, dev, True, spread)
