"""Public FISSURE estimator and its frozen label-transfer reference."""

from __future__ import annotations

import atexit
from collections import deque
import heapq
import math
from multiprocessing.shared_memory import SharedMemory
import operator
import os
import pickle
import selectors
import signal
import socket
import struct
import subprocess
import sys
import threading
from typing import Optional, Tuple
import warnings

import numpy as np
from numba import get_num_threads, njit, set_num_threads
from scipy import sparse

from ._graph import _build_graph, _contacts, graph, shell
from ._knn import (
    CAPACITY,
    _count_shells_impl,
    _fill_shells_impl,
    query_knn,
    resolve_device,
    wilkinson_tol,
)
from ._propose import contract, propose
from ._stats import coarsen
from ._support import Rows, _QR_TILE, _read, quadrature, tiles


def _contact_order(w, z):
    """Greedy normalized contacts, without a dense leaf-by-leaf array.

    Until its numerator changes, each contact can only get weaker as its
    endpoints absorb more mass. The heap stores these upper bounds; only
    a changed numerator needs an immediate insertion. Discard obsolete
    pairs and refresh loose bounds on removal.
    """
    a = contract(w, z)
    volume = np.asarray(a.sum(axis=1)).ravel()
    links = [dict() for _ in volume]
    triples = a.tocoo()
    for i, j, v in zip(triples.row, triples.col, triples.data):
        if i != j and v > 0.0:
            links[i][j] = v

    def entry(i, j, v):
        return -v / math.sqrt(volume[i] * volume[j]), min(i, j), max(i, j), v

    def rebuild():
        heap = [entry(i, j, v) for i, row in enumerate(links) for j, v in row.items() if i < j]
        heapq.heapify(heap)
        return heap

    heap = rebuild()
    capacity = len(heap)
    while heap:
        bound, i, j, value = heapq.heappop(heap)
        if links[i].get(j) != value:
            continue
        current = entry(i, j, value)
        if current[0] > bound:
            heapq.heappush(heap, current)
            continue
        yield i, j, current[0]
        volume[i] += volume[j]
        del links[i][j]
        del links[j][i]
        for h, extra in links[j].items():
            del links[h][j]
            cut = links[i].get(h, 0.0) + extra
            links[i][h] = links[h][i] = cut
            heapq.heappush(heap, entry(i, h, cut))
        links[j].clear()
        # Never let stale entries exceed the original graph storage.
        if len(heap) > capacity:
            heap = rebuild()


@njit(cache=True, nogil=True)
def _ward(mass, centres):
    """Nearest-neighbour chains for weighted Ward linkage between components.

    Ward increases are reducible: merging reciprocal nearest neighbours
    cannot create a smaller increase. Record these merges and order them
    by variance increase before returning. Ties favour the preceding link,
    so every chain ends in a mutual pair. O(k² d) time, O(k) extra space.
    """
    k = len(mass)
    height = np.empty(k - 1)
    last = np.zeros(k)
    joins = np.empty((k - 1, 2), np.int64)
    chain = np.empty(k, np.int64)
    length = 0
    for step in range(k - 1):
        if not length:
            chain[0] = 0  # the smaller index always survives
            length = 1
        while True:
            i = chain[length - 1]
            previous = chain[length - 2] if length > 1 else -1
            best, j = np.inf, -1
            for other in range(k):
                if other == i or not mass[other]:
                    continue
                squared = 0.0
                for t in range(centres.shape[1]):
                    dx = centres[i, t] - centres[other, t]
                    squared += dx * dx
                cost = squared / (1.0 / mass[i] + 1.0 / mass[other])
                if cost < best or (cost == best and other == previous):
                    best, j = cost, other
            if j == previous:
                break
            chain[length] = j
            length += 1
        length -= 2
        if i > j:
            i, j = j, i
        joins[step, 0], joins[step, 1] = i, j
        # A pair cannot be joined before either of its children. Enforce
        # the Ward monotonicity identity even at a round-off tie.
        last[i] = max(best, last[i], last[j])
        height[step] = last[i]
        mass[i] += mass[j]
        centres[i] += (centres[j] - centres[i]) * (mass[j] / mass[i])
        mass[j] = 0
    return joins, height


def _canonical_order(z, sites, count):
    """Order contiguous labels lexicographically by count-weighted site center."""
    k = int(z.max()) + 1
    mass = np.bincount(z, weights=count)
    sums = np.zeros((k, sites.shape[1]))
    np.add.at(sums, z, sites * count[:, None])
    centres = sums / mass[:, None]
    order = np.lexsort(tuple(centres.T[::-1]))
    return np.argsort(order).astype(np.int32), mass[order], centres[order]


def _validate_n_clusters(n_clusters: int) -> int:
    requested = operator.index(n_clusters)
    if requested < 1:
        raise ValueError("n_clusters must be >= 1.")
    return requested


def _collapse(k: int, joins: np.ndarray) -> np.ndarray:
    """Apply a prefix of child-before-parent joins to k leaves, returning contiguous IDs."""
    # Every child precedes its parent. Visit parents in reverse order
    # to map the original leaves without rescanning them at every join.
    ids = np.arange(k + len(joins), dtype=np.int32)
    for i in reversed(range(len(joins))):
        ids[joins[i]] = ids[k + i]
    return np.unique(ids[:k], return_inverse=True)[1].astype(np.int32)


def _unwind_forest(m: int, children: list, margins: list):
    """Unwind a merge forest in ascending log-margin order and return reversed joins."""
    s = len(children)
    if not s:
        return None, None
    min_leaf = list(range(m)) + [0] * s
    is_child = [False] * (m + s)
    norm_children = [None] * s
    for idx, (a, b) in enumerate(children):
        if min_leaf[a] > min_leaf[b]:
            a, b = b, a
        norm_children[idx] = (a, b)
        min_leaf[m + idx] = min_leaf[a]
        is_child[a] = True
        is_child[b] = True

    heap = []
    for u in range(m, m + s):
        if not is_child[u]:
            a, b = norm_children[u - m]
            heapq.heappush(heap, (margins[u - m], min_leaf[a], min_leaf[b], u))
    unwind = []
    while heap:
        _, _, _, u = heapq.heappop(heap)
        unwind.append(u)
        for child in norm_children[u - m]:
            if child >= m:
                a, b = norm_children[child - m]
                heapq.heappush(heap, (margins[child - m], min_leaf[a], min_leaf[b], child))

    remap = list(range(m + s))
    for t, u in enumerate(reversed(unwind)):
        remap[u] = m + t
    joins = np.empty((s, 2), dtype=np.int32)
    ordered_margins = np.empty(s, dtype=np.float64)
    for t, u in enumerate(reversed(unwind)):
        a, b = norm_children[u - m]
        ra, rb = remap[a], remap[b]
        if ra > rb:
            ra, rb = rb, ra
        joins[t, 0] = ra
        joins[t, 1] = rb
        ordered_margins[t] = margins[u - m]
    return joins, ordered_margins


def _fine_hierarchy_full(z_cand, merges, sites, count):
    """Order recorded coarsening merges for smallest-margin-first unwinding.

    Relabels candidate leaves lexicographically by count-weighted site center
    after coarsening, then unwinds the sub-canonical merge forest from its
    canonical roots via a min-heap keyed by log-margin and canonical smallest
    leaf IDs. Reversing the unwind order yields a child-before-parent join
    table so ``cut(k)`` for ``K < k <= M`` applies the same prefix collapse as
    ``linkage_`` while strictly refining every coarser cut.
    """
    if not merges:
        return None, None, None, None
    m = int(z_cand.max()) + 1
    rank, _, centres = _canonical_order(z_cand, sites, count)
    cand_ref = rank[z_cand]
    children = []
    margins = []
    for left, right, margin in merges:
        a = int(rank[left]) if left < m else int(left)
        b = int(rank[right]) if right < m else int(right)
        children.append((a, b))
        margins.append(float(margin))
    joins, ordered_margins = _unwind_forest(m, children, margins)
    return cand_ref, joins, ordered_margins, centres


def _hierarchy(w, z, sites, count):
    """Join reported leaves by normalized contact, then by Ward.

    Heights encode the resulting order, not p-values. The hierarchy cannot
    feed back into either the inferred leaf count or their membership.
    """
    k = int(z.max()) + 1
    rank, mass, centres = _canonical_order(z, sites, count)
    leaf_mass = mass.copy()
    leaf_centres = centres.copy()
    z = rank[z]
    tree = np.empty((k - 1, 4))
    join_scores = np.empty(k - 1, dtype=np.float64)
    nodes = np.arange(k)
    leaves = np.ones(k, dtype=np.int64)
    step = 0

    def link(i, j, score):
        nonlocal step
        leaves[i] += leaves[j]
        tree[step] = nodes[i], nodes[j], step + 1, leaves[i]
        join_scores[step] = score
        nodes[i] = step + k
        step += 1

    for i, j, score in _contact_order(w, z):
        link(i, j, score)
        mass[i] += mass[j]
        centres[i] += (centres[j] - centres[i]) * (mass[j] / mass[i])
        mass[j] = 0
    active = np.flatnonzero(mass)
    if len(active) > 1:
        pairs, increase = _ward(mass[active], centres[active])
        for i, j in pairs[np.argsort(increase, kind="stable")]:
            link(active[i], active[j], np.inf)
    return z, tree, leaf_mass, leaf_centres, join_scores


def _compose_components(children, origin, unit, mean):
    """Compose disconnected component fits into one canonical hierarchy and fine forest.

    Within-component contact merges precede cross-component Ward merges and
    follow the exact global normalized-contact order via a topological min-heap.
    """
    n_comp = len(children)
    all_mass = np.concatenate([c._leaf_mass_ for c in children])
    all_centres_raw = np.vstack([c._leaf_centres_raw_ for c in children])
    all_centres_norm = (all_centres_raw - origin) / unit - mean
    order = np.lexsort(tuple(all_centres_norm.T[::-1]))
    rank = np.argsort(order).astype(np.int32)
    leaf_mass = all_mass[order]
    leaf_centres_raw = all_centres_raw[order]
    k_total = len(leaf_mass)

    leaf_maps = []
    off = 0
    for c in children:
        kc = c.n_clusters_
        leaf_maps.append(rank[off:off + kc].copy())
        off += kc

    # Emit all within-component contact joins in global normalized-contact order,
    # preserving child-before-parent order via a topological min-heap.
    tree = np.empty((k_total - 1, 4), dtype=np.float64)
    join_scores = np.empty(k_total - 1, dtype=np.float64)
    step = 0

    node_gid = []
    node_min_leaf = []
    node_leaves = []
    node_mass = []
    node_centre = []
    node_is_merged = []
    parent_contact = []
    remaining_deps = []
    heap = []

    for ci, child in enumerate(children):
        kc = child.n_clusters_
        lk = child.linkage_
        sc = child._join_scores_
        n_nodes = kc + len(lk)
        gids = np.full(n_nodes, -1, dtype=np.int64)
        mleaf = np.full(n_nodes, -1, dtype=np.int64)
        lcnt = np.zeros(n_nodes, dtype=np.int64)
        nmass = np.zeros(n_nodes, dtype=np.float64)
        ncentre = np.zeros((n_nodes, all_centres_norm.shape[1]), dtype=np.float64)
        merged = np.zeros(n_nodes, dtype=bool)
        pcon = np.full(n_nodes, -1, dtype=np.int64)
        deps = np.zeros(len(lk), dtype=np.int32)

        lmap = leaf_maps[ci]
        for l in range(kc):
            g = int(lmap[l])
            gids[l] = g
            mleaf[l] = g
            lcnt[l] = 1
            nmass[l] = child._leaf_mass_[l]
            ncentre[l] = (child._leaf_centres_raw_[l] - origin) / unit - mean

        for t in range(len(lk)):
            if not math.isfinite(sc[t]):
                continue
            a, b = int(lk[t, 0]), int(lk[t, 1])
            pcon[a] = t
            pcon[b] = t
            d = int(a >= kc) + int(b >= kc)
            deps[t] = d
            if d == 0:
                la, lb = int(mleaf[a]), int(mleaf[b])
                if la > lb:
                    la, lb = lb, la
                heapq.heappush(heap, (float(sc[t]), la, lb, ci, t))

        node_gid.append(gids)
        node_min_leaf.append(mleaf)
        node_leaves.append(lcnt)
        node_mass.append(nmass)
        node_centre.append(ncentre)
        node_is_merged.append(merged)
        parent_contact.append(pcon)
        remaining_deps.append(deps)

    while heap:
        score, _, _, ci, t = heapq.heappop(heap)
        child = children[ci]
        kc = child.n_clusters_
        a, b = int(child.linkage_[t, 0]), int(child.linkage_[t, 1])
        ga, gb = int(node_gid[ci][a]), int(node_gid[ci][b])
        if ga > gb:
            ga, gb = gb, ga
        la, lb = int(node_leaves[ci][a]), int(node_leaves[ci][b])
        tree[step] = (ga, gb, step + 1, la + lb)
        join_scores[step] = score
        u = kc + t
        node_gid[ci][u] = k_total + step
        node_min_leaf[ci][u] = min(node_min_leaf[ci][a], node_min_leaf[ci][b])
        node_leaves[ci][u] = la + lb
        ma, mb = node_mass[ci][a], node_mass[ci][b]
        mt = ma + mb
        node_mass[ci][u] = mt
        node_centre[ci][u] = node_centre[ci][a] + (node_centre[ci][b] - node_centre[ci][a]) * (mb / mt)
        node_is_merged[ci][a] = True
        node_is_merged[ci][b] = True
        step += 1
        pt = int(parent_contact[ci][u])
        if pt >= 0:
            remaining_deps[ci][pt] -= 1
            if remaining_deps[ci][pt] == 0:
                pa, pb = int(child.linkage_[pt, 0]), int(child.linkage_[pt, 1])
                mla, mlb = int(node_min_leaf[ci][pa]), int(node_min_leaf[ci][pb])
                if mla > mlb:
                    mla, mlb = mlb, mla
                heapq.heappush(heap, (float(child._join_scores_[pt]), mla, mlb, ci, pt))

    # Every remaining unmerged contact root is a disconnected component root.
    root_gid = []
    root_leaves = []
    root_mass = []
    root_centre = []
    root_mleaf = []
    for ci, child in enumerate(children):
        kc = child.n_clusters_
        sc = child._join_scores_
        for u in range(len(node_gid[ci])):
            if node_gid[ci][u] >= 0 and not node_is_merged[ci][u]:
                root_gid.append(int(node_gid[ci][u]))
                root_leaves.append(int(node_leaves[ci][u]))
                root_mass.append(float(node_mass[ci][u]))
                root_centre.append(node_centre[ci][u])
                root_mleaf.append(int(node_min_leaf[ci][u]))

    # Order disconnected roots canonically by smallest leaf ID before Ward linkage.
    r_ord = np.argsort(root_mleaf, kind="stable")
    r_gid = [root_gid[i] for i in r_ord]
    r_leaves = [root_leaves[i] for i in r_ord]
    r_mass = np.array([root_mass[i] for i in r_ord], dtype=np.float64)
    r_centre = np.vstack([root_centre[i] for i in r_ord])
    if len(r_gid) > 1:
        pairs, increase = _ward(r_mass.copy(), r_centre.copy())
        for i, j in pairs[np.argsort(increase, kind="stable")]:
            ga, gb = r_gid[i], r_gid[j]
            if ga > gb:
                ga, gb = gb, ga
            r_leaves[i] += r_leaves[j]
            tree[step] = (ga, gb, step + 1, r_leaves[i])
            join_scores[step] = np.inf
            r_gid[i] = k_total + step
            step += 1

    # Compose sub-canonical candidate forests if any component recorded coarsening merges.
    has_fine = any(c._candidate_joins is not None and len(c._candidate_joins) for c in children)
    cand_maps = None
    cand_joins = None
    cand_margins = None
    cand_centres_raw = leaf_centres_raw
    if has_fine:
        c_raws = [
            c._cand_centres_raw_ if c._cand_centres_raw_ is not None else c._leaf_centres_raw_
            for c in children
        ]
        all_cand_raw = np.vstack(c_raws)
        all_cand_norm = (all_cand_raw - origin) / unit - mean
        c_ord = np.lexsort(tuple(all_cand_norm.T[::-1]))
        c_rank = np.argsort(c_ord).astype(np.int32)
        cand_centres_raw = all_cand_raw[c_ord]
        m_total = len(all_cand_raw)
        cand_maps = []
        coff = 0
        for c in children:
            mc = c.stats_["n_candidates"]
            cand_maps.append(c_rank[coff:coff + mc].copy())
            coff += mc
        forest_children = []
        forest_margins = []
        joff = 0
        for ci, c in enumerate(children):
            cj = c._candidate_joins
            if cj is None or not len(cj):
                continue
            mc = c.stats_["n_candidates"]
            cmap = cand_maps[ci]
            for t in range(len(cj)):
                a, b = int(cj[t, 0]), int(cj[t, 1])
                ga = int(cmap[a]) if a < mc else m_total + joff + (a - mc)
                gb = int(cmap[b]) if b < mc else m_total + joff + (b - mc)
                forest_children.append((ga, gb))
                forest_margins.append(float(c._cand_margins_[t]))
            joff += len(cj)
        cand_joins, cand_margins = _unwind_forest(m_total, forest_children, forest_margins)

    return (
        leaf_maps,
        tree,
        leaf_mass,
        leaf_centres_raw,
        join_scores,
        cand_maps,
        cand_joins,
        cand_margins,
        cand_centres_raw,
    )


_POOL_LOCK = threading.Lock()
_POOL_CLIENT = None
_FRAME_HDR = struct.Struct("!Q")
_BLAS_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _send_frame(sock: socket.socket, data: bytes) -> None:
    sock.sendall(_FRAME_HDR.pack(len(data)))
    if data:
        sock.sendall(data)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            return None
        got += chunk
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> Optional[bytes]:
    hdr = _recv_exact(sock, _FRAME_HDR.size)
    if hdr is None:
        return None
    (length,) = _FRAME_HDR.unpack(hdr)
    if length == 0:
        return b""
    return _recv_exact(sock, length)


def _cc_worker_loop(sock: socket.socket, numba_threads: int) -> None:
    set_num_threads(max(1, min(numba_threads, get_num_threads())))
    dispatch = {
        "cpu": _fit_cc_cpu_worker,
        "knn": _fit_cc_from_knn_worker,
    }
    try:
        while True:
            raw = _recv_frame(sock)
            if raw is None:
                break
            task_id, fn_key, payload = pickle.loads(raw)
            try:
                res = dispatch[fn_key](payload)
                _send_frame(sock, pickle.dumps((task_id, True, res), protocol=pickle.HIGHEST_PROTOCOL))
            except BaseException as exc:
                _send_frame(sock, pickle.dumps((task_id, False, exc), protocol=pickle.HIGHEST_PROTOCOL))
    finally:
        sock.close()


def _pool_server_main(fd: int) -> None:
    """Clean, CUDA-free, single-threaded fork helper for parallel component fits.

    Launched once via subprocess.Popen so it never re-imports __main__, never
    inherits a CUDA context or OpenBLAS thread pool, and safely os.fork()s
    copy-on-write workers connected directly to the parent via SCM_RIGHTS.
    """
    parent = socket.socket(fileno=fd)
    # Load cached Numba native code once before forking so all workers share it COW.
    # 260 rows crosses uint8->uint16 order dtype and exercises propose + coarsen + float32/64.
    _warm_t = np.linspace(0.0, 1.0, 260, dtype=np.float32)
    _warm_x = np.column_stack((_warm_t, np.sin(np.float32(6.0) * _warm_t)))
    Fissure(device="cpu")._fit_impl(_warm_x, _allow_parallel=False)
    del _warm_t, _warm_x
    try:
        while True:
            raw = _recv_frame(parent)
            if raw is None:
                break
            cmd = pickle.loads(raw)
            if cmd[0] != "open":
                break
            _, workers, threads_per_worker = cmd
            pids = []
            w_socks = []
            for _ in range(workers):
                ps, cs = socket.socketpair()
                pid = os.fork()
                if pid == 0:
                    parent.close()
                    ps.close()
                    for prev in w_socks:
                        prev.close()
                    try:
                        _cc_worker_loop(cs, threads_per_worker)
                    finally:
                        os._exit(0)
                cs.close()
                pids.append(pid)
                w_socks.append(ps)
            try:
                socket.send_fds(parent, [b"O"], [ws.fileno() for ws in w_socks])
            finally:
                for ws in w_socks:
                    ws.close()
            for pid in pids:
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
            try:
                _send_frame(parent, b"CLOSED")
            except OSError:
                break
    finally:
        parent.close()


_POOL_HANDSHAKE_TIMEOUT = 15.0
_SHELL_NNZ_BUDGET = 1_000_000


class _CCPoolClient:
    """Lazy, thread-safe client to a clean CUDA-free POSIX fork helper."""

    def __init__(self) -> None:
        self._proc = None
        self._sock = None
        self._pid = os.getpid()

    def _ensure_started(self) -> socket.socket:
        if self._sock is not None and self._proc is not None and self._proc.poll() is None and self._pid == os.getpid():
            return self._sock
        self.close()
        ps, cs = socket.socketpair()
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = os.environ.copy()
        for k in _BLAS_THREAD_VARS:
            env[k] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        cur_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{cur_pp}" if cur_pp else pkg_root
        boot = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from fissure._core import _pool_server_main; "
            "_pool_server_main(int(sys.argv[2]))"
        )
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", boot, pkg_root, str(cs.fileno())],
                env=env,
                pass_fds=(cs.fileno(),),
                close_fds=True,
                start_new_session=True,
            )
        except BaseException:
            ps.close()
            cs.close()
            raise
        cs.close()
        self._proc = proc
        self._sock = ps
        self._pid = os.getpid()
        return ps

    def close(self, *, force: bool = False) -> None:
        sock, proc, owner_pid = self._sock, self._proc, self._pid
        self._sock = None
        self._proc = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if proc is None or owner_pid != os.getpid():
            return
        if force:
            _kill_proc_group(proc)
            proc.wait()
        else:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _kill_proc_group(proc)
                proc.wait()


def _kill_proc_group(proc: subprocess.Popen) -> None:
    if proc.returncode is not None:
        return
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _shutdown_pool_client() -> None:
    global _POOL_CLIENT
    client = _POOL_CLIENT
    _POOL_CLIENT = None
    if client is not None:
        client.close()


def _reset_pool_after_fork() -> None:
    global _POOL_CLIENT, _POOL_LOCK
    client = _POOL_CLIENT
    _POOL_CLIENT = None
    if client is not None:
        client.close()
    _POOL_LOCK = threading.Lock()


atexit.register(_shutdown_pool_client)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_after_fork)


def _acquire_pool_client() -> Optional[_CCPoolClient]:
    global _POOL_CLIENT
    if (
        getattr(sys, "frozen", False)
        or not sys.executable
        or os.name != "posix"
        or sys.platform == "win32"
        or not (hasattr(os, "fork") and hasattr(socket, "socketpair") and hasattr(socket, "send_fds"))
    ):
        return None
    if _POOL_CLIENT is None:
        _POOL_CLIENT = _CCPoolClient()
    return _POOL_CLIENT


def _pack_shm(arrays):
    """Pack contiguous numpy arrays into one 64-byte-aligned SharedMemory block."""
    contiguous = [np.ascontiguousarray(a) for a in arrays]
    specs = []
    offset = 0
    for a in contiguous:
        offset = (offset + 63) & ~63
        specs.append((offset, a.nbytes, a.shape, a.dtype.str))
        offset += a.nbytes
    shm = SharedMemory(create=True, size=max(1, offset))
    try:
        buf = shm.buf
        for a, (off, nb, shape, dt) in zip(contiguous, specs):
            if nb:
                view = np.ndarray(shape, dtype=np.dtype(dt), buffer=buf[off : off + nb])
                view[:] = a
    except BaseException:
        shm.close()
        shm.unlink()
        raise
    return shm, specs


def _unpack_shm(shm_name: str, specs):
    if sys.version_info >= (3, 13):
        shm = SharedMemory(name=shm_name, create=False, track=False)
    else:
        shm = SharedMemory(name=shm_name, create=False)
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
    buf = shm.buf
    arrays = [
        np.ndarray(shape, dtype=np.dtype(dt), buffer=buf[off : off + nb])
        for off, nb, shape, dt in specs
    ]
    return shm, arrays


def _close_shm(shm: Optional[SharedMemory]) -> None:
    if shm is None:
        return
    try:
        shm.close()
    finally:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


def _fit_cc_cpu_worker(payload):
    mode = payload[0]
    shm = None
    try:
        if mode == "shm":
            _, shm_name, specs = payload
            shm, arrays = _unpack_shm(shm_name, specs)
            sub = arrays[0]
        else:
            _, sub = payload
        return Fissure(device="cpu")._fit_impl(sub, _allow_parallel=False)
    finally:
        if shm is not None:
            shm.close()


def _fit_cc_from_knn_worker(payload):
    """Finish a single component on CPU from precomputed CUDA quadrature & k-NN."""
    mode, meta = payload[0], payload[1]
    origin, unit, mean, axes, shape, has_starts, has_spread = meta
    shm = None
    try:
        if mode == "shm":
            _, _, shm_name, specs, raw_sparse = payload
            shm, arrays = _unpack_shm(shm_name, specs)
            pos = 0
            if raw_sparse is None:
                sub = arrays[pos]
                pos += 1
            else:
                sub = raw_sparse
            order = arrays[pos]
            pos += 1
            starts = arrays[pos] if has_starts else None
            if has_starts:
                pos += 1
            spread = arrays[pos] if has_spread else None
            if has_spread:
                pos += 1
            (
                sites,
                count,
                owner,
                eigenvalues,
                idx_knn,
                dist_knn,
                width_knn,
                pop_knn,
                inv_knn,
                state_knn,
                frozen_knn,
            ) = arrays[pos : pos + 11]
        else:
            (
                _,
                _,
                sub,
                order,
                starts,
                spread,
                sites,
                count,
                owner,
                eigenvalues,
                idx_knn,
                dist_knn,
                width_knn,
                pop_knn,
                inv_knn,
                state_knn,
                frozen_knn,
            ) = payload

        w, energy, variation, _, clock, state = _build_graph(
            sites,
            count,
            idx_knn,
            dist_knn,
            width_knn,
            pop_knn,
            inv_knn,
            state_knn,
            frozen_knn,
            return_state=True,
            spread=spread,
        )
        n_cc_sub, _ = sparse.csgraph.connected_components(w, directed=False)
        if n_cc_sub > 1:
            return None

        x = object.__new__(Rows)
        x.raw = sub
        x.axes = axes
        x.shape = shape
        x.origin = origin
        x.unit = unit
        x.mean = mean
        x.order = order
        x.starts = starts

        z_cand = propose(w, state)
        candidates = int(z_cand.max()) + 1
        z, comparisons, merges = coarsen(x, eigenvalues, owner, z_cand, w, energy, variation, clock, state=state)
        z, tree, leaf_mass, leaf_centres_norm, join_scores = _hierarchy(w, z, sites, count)
        cand_ref, cand_joins, cand_margins, cand_centres_norm = _fine_hierarchy_full(
            z_cand, merges, sites, count
        )
        leaf_centres_raw = (leaf_centres_norm + mean) * unit + origin
        cand_centres_raw = (
            (cand_centres_norm + mean) * unit + origin
            if cand_centres_norm is not None
            else leaf_centres_raw
        )
        return (
            z,
            tree,
            leaf_mass,
            leaf_centres_raw,
            join_scores,
            cand_ref,
            cand_joins,
            cand_margins,
            cand_centres_raw,
            comparisons,
            candidates,
        )
    finally:
        if shm is not None:
            shm.close()


def _assemble_child_from_sites(
    device_spec, dev, n_obs_c, sites, count, rho, tau, width, origin, unit, mean, site_res
):
    (
        z,
        tree,
        leaf_mass,
        leaf_centres_raw,
        join_scores,
        cand_ref,
        cand_joins,
        cand_margins,
        cand_centres_raw,
        comparisons,
        candidates,
    ) = site_res
    child = Fissure(device=device_spec)
    child.n_clusters_ = int(z.max()) + 1
    child.linkage_ = tree
    child.stats_ = {
        "K": child.n_clusters_,
        "n_observations": n_obs_c,
        "n_graph_sites": len(sites),
        "n_candidates": candidates,
        "n_merges_tested": comparisons,
        "n_certified_splits": child.n_clusters_ - 1,
    }
    child._origin_, child._scale_, child._mean_ = origin, unit, mean
    child._device_resolved_ = dev
    child._is_megascale = len(sites) < n_obs_c
    child._X_ref = sites
    child._labels_ref, child._counts_ref = z, count
    child._candidate_labels_ref, child._candidate_joins = cand_ref, cand_joins
    child._cand_margins_ = cand_margins
    child._rho_ref, child._tau2_ref = rho, tau
    child._k_ref = width
    child._leaf_mass_ = leaf_mass
    child._leaf_centres_raw_ = leaf_centres_raw
    child._cand_centres_raw_ = cand_centres_raw
    child._join_scores_ = join_scores
    return child


class Fissure:
    """Infer connected populations and a hierarchy without a resolution knob.

    ``device`` may be ``"cpu"``, ``"cuda"`` or ``"auto"``. CUDA accelerates
    Euclidean neighbour searches; the graph and its decisions are shared.
    All observations participate in fitting. Beyond the packed graph capacity
    (65,536 sites) the graph is a deterministic Voronoi approximation.
    Disconnected components of the reversible contact graph are independent
    Markov chains and are inferred on their own empirical supports.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.labels_ = None
        self.n_clusters_ = 0
        self.linkage_ = None
        self.stats_ = {}
        self._X_ref = None
        self._labels_ref = None
        self._candidate_labels = None
        self._candidate_labels_ref = None
        self._candidate_joins = None
        self._cand_margins_ = None
        self._rho_ref = None
        self._tau2_ref = None
        self._counts_ref = None
        self._k_ref = 0
        self._origin_ = None
        self._scale_ = 1.0
        self._mean_ = None
        self._device_resolved_ = "cpu"
        self._is_megascale = False
        self._children = None
        self._cc_labels_ref = None
        self._cc_leaf_maps = None
        self._cc_cand_maps = None
        self._leaf_mass_ = None
        self._leaf_centres_raw_ = None
        self._cand_centres_raw_ = None
        self._join_scores_ = None

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit on a finite, non-empty observations-by-features matrix."""
        return self._fit_impl(X, _allow_parallel=True)

    def _fit_impl(self, X: np.ndarray, *, _allow_parallel: bool = True) -> "Fissure":
        array = X.tocsr() if sparse.issparse(X) else np.asarray(X)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(f"X must be a non-empty 2D array, got shape {array.shape}.")
        if array.shape[1] == 0:
            warnings.warn(
                "Input matrix has 0 features (no latent structure); returning a single cluster K = 1.",
                UserWarning,
                stacklevel=2,
            )
            n_obs = array.shape[0]
            self.labels_ = np.zeros(n_obs, dtype=np.int32)
            self._candidate_labels = None
            self.n_clusters_ = 1
            self.linkage_ = np.empty((0, 4))
            self.stats_ = {
                "K": 1,
                "n_observations": n_obs,
                "n_graph_sites": 1,
                "n_candidates": 1,
                "n_merges_tested": 0,
                "n_certified_splits": 0,
            }
            self._origin_ = np.empty(0, dtype=np.float64)
            self._scale_ = 1.0
            self._mean_ = np.empty(0, dtype=np.float64)
            self._device_resolved_ = resolve_device(self.device)
            self._is_megascale = False
            self._X_ref = np.empty((1, 0), dtype=np.float64)
            self._labels_ref = np.zeros(1, dtype=np.int32)
            self._counts_ref = np.array([float(n_obs)], dtype=np.float64)
            self._candidate_labels_ref = None
            self._candidate_joins = None
            self._cand_margins_ = None
            self._rho_ref = np.zeros(1, dtype=np.float64)
            self._tau2_ref = np.ones(1, dtype=np.float64)
            self._k_ref = 0
            self._children = None
            self._cc_labels_ref = None
            self._cc_leaf_maps = None
            self._cc_cand_maps = None
            self._leaf_mass_ = np.array([float(n_obs)], dtype=np.float64)
            self._leaf_centres_raw_ = np.empty((1, 0), dtype=np.float64)
            self._cand_centres_raw_ = np.empty((1, 0), dtype=np.float64)
            self._join_scores_ = np.empty(0, dtype=np.float64)
            return self

        dev = resolve_device(self.device)
        x = Rows(array)
        sites, owner, count, spread = quadrature(x, dev, return_spread=True)
        origin, unit, mean = x.origin, x.unit, x.mean
        n_obs = len(owner)

        if len(sites) == 1:
            # The entire empirical support is one point. No interface exists.
            del x
            z = np.zeros(len(sites), dtype=np.int32)
            tree = np.empty((0, 4))
            rho, tau = np.zeros(len(z)), np.ones(len(z))
            width, comparisons, candidates = 0, 0, 1
            cand_ref, cand_joins, cand_margins = None, None, None
            leaf_mass = np.array([float(n_obs)], dtype=np.float64)
            leaf_centres_raw = (sites + mean) * unit + origin
            cand_centres_raw = leaf_centres_raw
            join_scores = np.empty(0, dtype=np.float64)
        else:
            eigenvalues = x.span()
            w, energy, variation, dist, clock, state = graph(sites, count, dev, len(eigenvalues), return_state=True, spread=spread)
            width = dist.shape[1]
            rho, tau = shell(dist, sites)
            n_cc, cc_ids = sparse.csgraph.connected_components(w, directed=False)
            if n_cc > 1:
                # Exact direct-sum decomposition of a disconnected reversible
                # Markov chain: each connected component has zero transition
                # rate to all others and is inferred on its own support.
                cc_rank, _, _ = _canonical_order(cc_ids, sites, count)
                cc_canon = cc_rank[cc_ids]
                obs_cc = np.empty(n_obs, dtype=np.int32)
                for slot in tiles(n_obs, 1):
                    obs_cc[slot] = cc_canon[owner[slot]]
                del x, w, energy, variation, dist, state

                cc_order = np.argsort(obs_cc, kind="stable")
                cc_counts = np.bincount(obs_cc, minlength=n_cc)
                child_idx = np.split(cc_order, np.cumsum(cc_counts)[:-1])
                del obs_cc

                children, child_owners = self._fit_components(
                    array, child_idx, dev, _allow_parallel
                )

                (
                    leaf_maps,
                    tree,
                    leaf_mass,
                    leaf_centres_raw,
                    join_scores,
                    cand_maps,
                    cand_joins,
                    cand_margins,
                    cand_centres_raw,
                ) = _compose_components(children, origin, unit, mean)

                labels = np.empty(n_obs, dtype=np.int32)
                candidates = sum(c.stats_["n_candidates"] for c in children)
                candidate_labels = (
                    np.empty(n_obs, dtype=np.min_scalar_type(candidates - 1))
                    if cand_joins is not None
                    else None
                )
                for ci, (child, idx) in enumerate(zip(children, child_idx)):
                    ow = child_owners[ci]
                    if ow is not None:
                        lmap = leaf_maps[ci][child._labels_ref]
                        labels[idx] = lmap[ow]
                        if candidate_labels is not None:
                            ref_c = (
                                child._candidate_labels_ref
                                if child._candidate_labels_ref is not None
                                else child._labels_ref
                            )
                            candidate_labels[idx] = cand_maps[ci][ref_c][ow]
                        child_owners[ci] = None
                    else:
                        labels[idx] = leaf_maps[ci][child.labels_]
                        if candidate_labels is not None:
                            cl = (
                                child._candidate_labels
                                if child._candidate_labels is not None
                                else child.labels_
                            )
                            candidate_labels[idx] = cand_maps[ci][cl]
                        # Drop redundant O(N) observation arrays on child sub-models.
                        child.labels_ = None
                        child._candidate_labels = None

                cand_ref_top = None
                if candidate_labels is not None:
                    cand_ref_top = np.full(len(sites), candidates, dtype=np.int32)
                    for slot in tiles(n_obs, 1):
                        np.minimum.at(cand_ref_top, owner[slot], candidate_labels[slot])
                del owner
                self.labels_ = labels
                self._candidate_labels = candidate_labels
                self.n_clusters_ = len(leaf_mass)
                self.linkage_ = tree
                self.stats_ = {
                    "K": self.n_clusters_,
                    "n_observations": n_obs,
                    "n_graph_sites": len(sites),
                    "n_components": n_cc,
                    "n_candidates": candidates,
                    "n_merges_tested": sum(c.stats_["n_merges_tested"] for c in children),
                    "n_certified_splits": self.n_clusters_ - 1,
                }
                self._origin_, self._scale_, self._mean_ = origin, unit, mean
                self._device_resolved_ = dev
                self._is_megascale = (len(sites) < n_obs) or any(c._is_megascale for c in children)
                self._X_ref = sites
                self._labels_ref = cc_canon
                self._cc_labels_ref = cc_canon
                self._counts_ref = count
                self._candidate_labels_ref = cand_ref_top
                self._candidate_joins = cand_joins
                self._cand_margins_ = cand_margins
                self._rho_ref, self._tau2_ref = rho, tau
                self._k_ref = width
                self._children = children
                self._cc_leaf_maps = leaf_maps
                self._cc_cand_maps = cand_maps
                self._leaf_mass_ = leaf_mass
                self._leaf_centres_raw_ = leaf_centres_raw
                self._cand_centres_raw_ = cand_centres_raw
                self._join_scores_ = join_scores
                return self

            z_cand = propose(w, state)
            candidates = int(z_cand.max()) + 1
            z, comparisons, merges = coarsen(x, eigenvalues, owner, z_cand, w, energy, variation, clock, state=state)
            z, tree, leaf_mass, leaf_centres_norm, join_scores = _hierarchy(w, z, sites, count)
            cand_ref, cand_joins, cand_margins, cand_centres_norm = _fine_hierarchy_full(z_cand, merges, sites, count)
            leaf_centres_raw = (leaf_centres_norm + mean) * unit + origin
            cand_centres_raw = (
                (cand_centres_norm + mean) * unit + origin
                if cand_centres_norm is not None
                else leaf_centres_raw
            )
            del w, energy, variation, dist, z_cand, merges, x

        labels = np.empty(n_obs, dtype=np.int32)
        for slot in tiles(n_obs, 1):
            labels[slot] = z[owner[slot]]
        candidate_labels = None
        if cand_ref is not None:
            candidate_labels = np.empty(n_obs, dtype=np.min_scalar_type(candidates - 1))
            for slot in tiles(n_obs, 1):
                candidate_labels[slot] = cand_ref[owner[slot]]
        self.labels_ = labels
        self._candidate_labels = candidate_labels
        self.n_clusters_ = int(z.max()) + 1
        self.linkage_ = tree
        self.stats_ = {
            "K": self.n_clusters_,
            "n_observations": n_obs,
            "n_graph_sites": len(sites),
            "n_candidates": candidates,
            "n_merges_tested": comparisons,
            "n_certified_splits": self.n_clusters_ - 1,
        }
        self._origin_, self._scale_, self._mean_ = origin, unit, mean
        self._device_resolved_ = dev
        self._is_megascale = len(sites) < n_obs
        self._X_ref = sites
        self._labels_ref, self._counts_ref = z, count
        self._candidate_labels_ref, self._candidate_joins = cand_ref, cand_joins
        self._cand_margins_ = cand_margins
        self._rho_ref, self._tau2_ref = rho, tau
        self._k_ref = width
        self._children = None
        self._cc_labels_ref = None
        self._cc_leaf_maps = None
        self._cc_cand_maps = None
        self._leaf_mass_ = leaf_mass
        self._leaf_centres_raw_ = leaf_centres_raw
        self._cand_centres_raw_ = cand_centres_raw
        self._join_scores_ = join_scores
        return self

    def _fit_components(self, array, child_idx, dev: str, allow_parallel: bool):
        """Fit disconnected components deterministically, using bounded process parallelism."""
        n_cc = len(child_idx)
        children = [None] * n_cc
        child_owners = [None] * n_cc

        comp_work = [min(len(idx), CAPACITY) for idx in child_idx]
        total_work = sum(comp_work)
        max_work = max(comp_work)
        eff_workers = total_work // max_work
        parallel_work = total_work - max_work
        hw_threads = get_num_threads()
        workers = min(hw_threads, n_cc, eff_workers)

        use_pool = allow_parallel and workers > 1 and parallel_work >= CAPACITY // 16
        if not use_pool or not _POOL_LOCK.acquire(blocking=False):
            for c, idx in enumerate(child_idx):
                children[c] = Fissure(device=self.device)._fit_impl(
                    array[idx], _allow_parallel=False
                )
            return children, child_owners

        client = None
        sock = None
        w_socks = []
        idle = deque()
        sel = None
        in_flight = {}
        pending_shm = None
        nested_fallback = []
        batch_open = False

        def _recv_ready():
            for key, _ in sel.select():
                ws = key.fileobj
                sel.unregister(ws)
                task_id, shm, meta = in_flight.pop(ws)
                try:
                    raw = _recv_frame(ws)
                    if raw is None:
                        raise RuntimeError("Parallel component worker exited unexpectedly.")
                    _, ok, res = pickle.loads(raw)
                finally:
                    _close_shm(shm)
                idle.append(ws)
                if not ok:
                    raise res
                if dev == "cpu":
                    children[task_id] = res
                else:
                    if res is None:
                        nested_fallback.append(task_id)
                    else:
                        n_obs_c, sites, owner, count, rho, tau, width, origin, unit, mean = meta
                        children[task_id] = _assemble_child_from_sites(
                            self.device,
                            dev,
                            n_obs_c,
                            sites,
                            count,
                            rho,
                            tau,
                            width,
                            origin,
                            unit,
                            mean,
                            res,
                        )
                        child_owners[task_id] = owner

        try:
            client = _acquire_pool_client()
            if client is None:
                for c, idx in enumerate(child_idx):
                    children[c] = Fissure(device=self.device)._fit_impl(
                        array[idx], _allow_parallel=False
                    )
                return children, child_owners

            # Longest-processing-time-first schedule; results always land at canonical index c.
            schedule = sorted(range(n_cc), key=lambda c: (-comp_work[c], -len(child_idx[c]), c))
            threads_per_worker = max(1, hw_threads // workers)
            try:
                sock = client._ensure_started()
                sock.settimeout(_POOL_HANDSHAKE_TIMEOUT)
                try:
                    batch_open = True
                    _send_frame(
                        sock,
                        pickle.dumps(("open", workers, threads_per_worker), protocol=pickle.HIGHEST_PROTOCOL),
                    )
                    msg, fds, _, _ = socket.recv_fds(sock, 1, workers)
                finally:
                    try:
                        sock.settimeout(None)
                    except OSError:
                        pass
                if msg != b"O" or len(fds) != workers:
                    for fd in fds:
                        os.close(fd)
                    raise RuntimeError("Failed to establish parallel component worker sockets.")
                w_socks.extend(socket.socket(fileno=fd) for fd in fds)
                idle.extend(w_socks)
            except (OSError, RuntimeError, TimeoutError):
                for ws in w_socks:
                    try:
                        ws.close()
                    except OSError:
                        pass
                w_socks.clear()
                idle.clear()
                batch_open = False
                client.close(force=True)
                for c, idx in enumerate(child_idx):
                    children[c] = Fissure(device=self.device)._fit_impl(
                        array[idx], _allow_parallel=False
                    )
                return children, child_owners

            sel = selectors.DefaultSelector()

            for c in schedule:
                if w_socks:
                    while not idle:
                        _recv_ready()

                sub = array[child_idx[c]]
                if dev == "cpu":
                    shm = None
                    if isinstance(sub, np.ndarray) and sub.nbytes >= _QR_TILE:
                        try:
                            shm, specs = _pack_shm([sub])
                            pending_shm = shm
                            payload = ("shm", shm.name, specs)
                        except OSError:
                            shm = None
                            payload = ("direct", sub)
                    else:
                        payload = ("direct", sub)
                    del sub
                    ws = idle.popleft()
                    _send_frame(
                        ws,
                        pickle.dumps((c, "cpu", payload), protocol=pickle.HIGHEST_PROTOCOL),
                    )
                    in_flight[ws] = (c, shm, None)
                    pending_shm = None
                    sel.register(ws, selectors.EVENT_READ)
                else:
                    # Parent owns the single CUDA context -> peak VRAM stays bounded to 1 component.
                    x = Rows(sub)
                    sites, owner, count, spread_c = quadrature(x, dev, return_spread=True)
                    origin_c, unit_c, mean_c = x.origin, x.unit, x.mean
                    n_obs_c = len(owner)
                    if len(sites) == 1:
                        del x, sub
                        children[c] = Fissure(device=self.device)._fit_impl(
                            array[child_idx[c]], _allow_parallel=False
                        )
                        continue
                    eigenvalues = x.span()
                    (
                        idx_knn,
                        dist_knn,
                        width_knn,
                        pop_knn,
                        inv_knn,
                        state_knn,
                        frozen_knn,
                    ) = _contacts(sites, dev, len(eigenvalues), spread=spread_c)
                    width_c = frozen_knn.shape[1]
                    rho_c, tau_c = shell(frozen_knn, sites)
                    has_starts = x.starts is not None
                    has_spread = spread_c is not None
                    worker_meta = (
                        origin_c,
                        unit_c,
                        mean_c,
                        x.axes,
                        x.shape,
                        has_starts,
                        has_spread,
                    )
                    arr_list = [x.order]
                    if has_starts:
                        arr_list.append(x.starts)
                    if has_spread:
                        arr_list.append(spread_c)
                    arr_list.extend(
                        [
                            sites,
                            count,
                            owner,
                            eigenvalues,
                            idx_knn,
                            dist_knn,
                            width_knn,
                            pop_knn,
                            inv_knn,
                            state_knn,
                            frozen_knn,
                        ]
                    )
                    total_bytes = sum(a.nbytes for a in arr_list) + (
                        sub.nbytes if isinstance(sub, np.ndarray) else 0
                    )
                    shm = None
                    if total_bytes >= _QR_TILE:
                        try:
                            if isinstance(sub, np.ndarray):
                                shm, specs = _pack_shm([sub, *arr_list])
                                pending_shm = shm
                                payload = ("shm", worker_meta, shm.name, specs, None)
                            else:
                                shm, specs = _pack_shm(arr_list)
                                pending_shm = shm
                                payload = ("shm", worker_meta, shm.name, specs, sub)
                        except OSError:
                            shm = None
                            payload = (
                                "direct",
                                worker_meta,
                                sub,
                                x.order,
                                x.starts,
                                spread_c,
                                sites,
                                count,
                                owner,
                                eigenvalues,
                                idx_knn,
                                dist_knn,
                                width_knn,
                                pop_knn,
                                inv_knn,
                                state_knn,
                                frozen_knn,
                            )
                    else:
                        payload = (
                            "direct",
                            worker_meta,
                            sub,
                            x.order,
                            x.starts,
                            spread_c,
                            sites,
                            count,
                            owner,
                            eigenvalues,
                            idx_knn,
                            dist_knn,
                            width_knn,
                            pop_knn,
                            inv_knn,
                            state_knn,
                            frozen_knn,
                        )
                    del (
                        x,
                        sub,
                        idx_knn,
                        dist_knn,
                        width_knn,
                        pop_knn,
                        inv_knn,
                        state_knn,
                        frozen_knn,
                        eigenvalues,
                    )
                    ws = idle.popleft()
                    _send_frame(
                        ws,
                        pickle.dumps((c, "knn", payload), protocol=pickle.HIGHEST_PROTOCOL),
                    )
                    in_flight[ws] = (
                        c,
                        shm,
                        (
                            n_obs_c,
                            sites,
                            owner,
                            count,
                            rho_c,
                            tau_c,
                            width_c,
                            origin_c,
                            unit_c,
                            mean_c,
                        ),
                    )
                    pending_shm = None
                    sel.register(ws, selectors.EVENT_READ)

            while in_flight:
                _recv_ready()

            for ws in w_socks:
                ws.close()
            w_socks.clear()
            ack = _recv_frame(sock)
            batch_open = False
            if ack != b"CLOSED":
                client.close(force=True)
        except BaseException:
            for ws in w_socks:
                try:
                    ws.close()
                except OSError:
                    pass
            w_socks.clear()
            if batch_open and client is not None:
                client.close(force=True)
            raise
        finally:
            if sel is not None:
                sel.close()
            for ws in w_socks:
                try:
                    ws.close()
                except OSError:
                    pass
            _close_shm(pending_shm)
            pending_shm = None
            for _, shm, _ in in_flight.values():
                _close_shm(shm)
            in_flight.clear()
            _POOL_LOCK.release()

        for c in nested_fallback:
            children[c] = Fissure(device=self.device)._fit_impl(
                array[child_idx[c]], _allow_parallel=False
            )
        return children, child_owners

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return leaf IDs in the input row order."""
        return self.fit(X).labels_

    def _leaf_to_coarse_map(self, n_clusters: int) -> np.ndarray:
        requested = _validate_n_clusters(n_clusters)
        k = self.n_clusters_
        joins = self.linkage_[:max(0, k - requested), :2].astype(np.intp)
        return _collapse(k, joins)

    def _fine_to_cut_map(self, n_clusters: int) -> np.ndarray:
        requested = _validate_n_clusters(n_clusters)
        m = self.n_clusters_ + len(self._candidate_joins)
        return _collapse(m, self._candidate_joins[:max(0, m - requested)])

    def cut(self, n_clusters: int) -> np.ndarray:
        """Return exactly n_clusters groups, up to ``stats_['n_candidates']``.

        For ``1 <= n_clusters <= n_clusters_``, slices ``linkage_`` directly.
        For ``n_clusters_ < n_clusters <= stats_['n_candidates']``, unwinds
        the recorded coarsening merges in ascending log-margin order, strictly
        refining ``labels_``. Larger requests clamp at ``stats_['n_candidates']``.
        """
        if self.labels_ is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        requested = _validate_n_clusters(n_clusters)
        if requested <= self.n_clusters_ or self._candidate_labels is None:
            return self._leaf_to_coarse_map(requested)[self.labels_]
        mapping = self._fine_to_cut_map(requested)
        labels = np.empty(len(self.labels_), dtype=np.int32)
        for slot in tiles(len(labels), 1):
            labels[slot] = mapping[self._candidate_labels[slot]]
        return labels

    def _transform(self, x):
        # Reject an unrepresentable distance before ranking; overflowing
        # all squared distances would silently turn every site into a tie.
        with np.errstate(over="ignore"):
            q = (x - self._origin_) / self._scale_ - self._mean_
        if not np.isfinite(q).all():
            raise ValueError("X_new is outside the numerical range of this reference.")
        return q

    def _vote(self, x, labels_ref=None, n_classes=None):
        """Shepard interpolation of closed-neighbourhood affinities."""
        if x.shape[1] == 0:
            return np.ones((len(x), 1), np.float32), np.zeros(len(x), np.float64)
        # Squared distances, accumulated over all features and relative
        # to the narrowest reference shell, must fit in binary64. This is
        # a representability check; no distance or novelty is clipped.
        bound = math.sqrt(np.finfo(float).max / x.shape[1] / max(1, self._k_ref))
        bound *= min(1.0, math.sqrt(self._tau2_ref.min()))
        if np.max(np.abs(x)) >= bound - np.max(np.abs(self._X_ref)):
            raise ValueError("X_new is outside the numerical range of this reference.")
        if not self._k_ref:
            distance = np.linalg.norm(x - self._X_ref[0], axis=1)
            return np.ones((len(x), 1), np.float32), distance
        n_ref = len(self._X_ref)
        k = self._k_ref
        k_probe = min(k + 1, n_ref)
        ids_p, dist_p = query_knn(self._X_ref, x, k_probe, self._device_resolved_)
        ids = ids_p[:, :k]
        dist = dist_p[:, :k]
        rho, width = shell(dist, x)
        d2 = dist * dist
        rho2 = rho * rho
        tol0 = wilkinson_tol(x, rho2)
        ex = d2 - rho2[:, None]
        ex = np.where(ex <= tol0[:, None], 0.0, ex)
        floor2 = self._rho_ref[ids] ** 2
        shell2 = self._tau2_ref[ids]
        local = ex / width[:, None]
        reference = np.maximum(0.0, d2 - floor2) / shell2
        score = np.log(self._counts_ref[ids]) - 0.5 * (local + reference)
        # Multiply d^-2 by the common factor rho^2 before normalizing.
        # At contact this is 1 on the exact matches and 0 elsewhere.
        ratio = np.divide(rho[:, None], dist, out=np.ones_like(dist), where=dist > 0)
        weight = np.exp(score - score.max(axis=1, keepdims=True)) * ratio**2
        target = self._labels_ref if labels_ref is None else labels_ref
        width_out = self.n_clusters_ if n_classes is None else n_classes
        probs = np.zeros((len(x), width_out))
        np.add.at(probs, (np.arange(len(x))[:, None], target[ids]), weight)
        probs /= probs.sum(axis=1, keepdims=True)
        # Ratio of total query energy to the neighbours' reference energy.
        novelty = np.sqrt(d2.sum(axis=1) / (floor2 + shell2).sum(axis=1))
        if k < n_ref:
            dk = d2[:, k - 1]
            tol_q = wilkinson_tol(x, dk)
            hi_q = dk + tol_q
            tied = np.flatnonzero(dist_p[:, k] * dist_p[:, k] <= hi_q + 2.0 * np.spacing(hi_q))
            if len(tied):
                x_t = np.ascontiguousarray(x[tied], dtype=np.float64)
                dk_t = np.ascontiguousarray(dk[tied], dtype=np.float64)
                tol_t = np.ascontiguousarray(tol_q[tied], dtype=np.float64)
                ex_t = np.full(len(tied), -1, dtype=np.int64)
                blocks, sp_blocks, has_sp, q_sp, ex_arr, ic, bc, _, _ = _count_shells_impl(
                    self._X_ref, x_t, dk_t, tol_t, ex_t
                )
                deg_all = ic + bc
                nt_all = len(tied)
                nref_c = len(self._X_ref)
                b0 = 0
                while b0 < nt_all:
                    acc = int(deg_all[b0])
                    b1 = b0 + 1
                    while b1 < nt_all and acc + int(deg_all[b1]) <= _SHELL_NNZ_BUDGET:
                        acc += int(deg_all[b1])
                        b1 += 1
                    sl = slice(b0, b1)
                    nt = b1 - b0
                    jobs_b = min(get_num_threads(), max(1, nt // 128))
                    step_b = (nt + jobs_b - 1) // jobs_b
                    ip, j_ids, d2_vals, is_bnd = _fill_shells_impl(
                        blocks, sp_blocks, has_sp, nref_c,
                        x_t[sl], q_sp, dk_t[sl], tol_t[sl], ex_arr[sl],
                        ic[sl], bc[sl], jobs_b, step_b,
                    )
                    tied_b = tied[sl]
                    deg = np.diff(ip)
                    row_loc = np.repeat(np.arange(nt, dtype=np.int64), deg)
                    rem = np.maximum(0, k - ic[sl])
                    bc_b = bc[sl]
                    pb = np.divide(rem, bc_b, out=np.zeros(nt, dtype=np.float64), where=bc_b > 0)
                    prob_e = np.where(is_bnd != 0, pb[row_loc], 1.0)
                    rho_t = rho[tied_b]
                    rho2_t = rho2[tied_b]
                    tol0_t = tol0[tied_b]
                    ex_e = d2_vals - rho2_t[row_loc]
                    ex_e = np.where(ex_e <= tol0_t[row_loc], 0.0, ex_e)
                    width_t = width[tied_b]
                    fl2_e = self._rho_ref[j_ids] ** 2
                    sh2_e = self._tau2_ref[j_ids]
                    local_e = ex_e / width_t[row_loc]
                    ref_e = np.maximum(0.0, d2_vals - fl2_e) / sh2_e
                    score_e = np.log(self._counts_ref[j_ids]) - 0.5 * (local_e + ref_e)
                    active_e = prob_e > 0.0
                    s_max = np.full(nt, -np.inf, dtype=np.float64)
                    np.maximum.at(s_max, row_loc[active_e], score_e[active_e])
                    s_max = np.where(np.isfinite(s_max), s_max, 0.0)
                    d_e = np.sqrt(np.maximum(d2_vals, 0.0))
                    ratio_e = np.divide(rho_t[row_loc], d_e, out=np.ones_like(d_e), where=d_e > 0.0)
                    score_shift = np.where(active_e, score_e - s_max[row_loc], -np.inf)
                    weight_e = np.where(active_e, prob_e * np.exp(score_shift) * (ratio_e * ratio_e), 0.0)
                    probs_t = np.zeros((nt, width_out), dtype=np.float64)
                    np.add.at(probs_t, (row_loc, target[j_ids]), weight_e)
                    w_sum = probs_t.sum(axis=1, keepdims=True)
                    valid_w = w_sum[:, 0] > 0.0
                    probs[tied_b[valid_w]] = probs_t[valid_w] / w_sum[valid_w]
                    num_t = np.zeros(nt, dtype=np.float64)
                    den_t = np.zeros(nt, dtype=np.float64)
                    np.add.at(num_t, row_loc, prob_e * d2_vals)
                    np.add.at(den_t, row_loc, prob_e * (fl2_e + sh2_e))
                    valid_n = den_t > 0.0
                    novelty[tied_b[valid_n]] = np.sqrt(num_t[valid_n] / den_t[valid_n])
                    b0 = b1
        return probs.astype(np.float32), novelty

    def _vote_raw(self, raw, *, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None):
        """Evaluate Shepard votes on a raw float64 tile, composing disconnected components."""
        if self._children is None:
            return self._vote(self._transform(raw), labels_ref=labels_ref, n_classes=n_classes)
        p_comp, _ = self._vote(
            self._transform(raw),
            labels_ref=self._cc_labels_ref,
            n_classes=len(self._children),
        )
        use_fine = fine_map is not None
        width_out = fine_n_classes if use_fine else self.n_clusters_
        probs = np.zeros((len(raw), width_out), dtype=np.float64)
        novelty = np.zeros(len(raw), dtype=np.float64)
        for ci, child in enumerate(self._children):
            wc = p_comp[:, ci]
            active = np.flatnonzero(wc > 0.0)
            if not len(active):
                continue
            if use_fine and self._cc_cand_maps is not None:
                if child._children is None:
                    if child._candidate_labels_ref is not None and child._candidate_joins is not None:
                        mc = child.n_clusters_ + len(child._candidate_joins)
                        p_sub, nov_sub = child._vote_raw(
                            raw[active], labels_ref=child._candidate_labels_ref, n_classes=mc
                        )
                    else:
                        p_sub, nov_sub = child._vote_raw(raw[active])
                else:
                    mc = child.stats_["n_candidates"]
                    p_sub, nov_sub = child._vote_raw(
                        raw[active],
                        fine_map=np.arange(mc, dtype=np.int32),
                        fine_n_classes=mc,
                    )
                dest = fine_map[self._cc_cand_maps[ci]]
                np.add.at(probs, (active[:, None], dest[None, :]), wc[active, None] * p_sub)
            else:
                p_sub, nov_sub = child._vote_raw(raw[active])
                dest = self._cc_leaf_maps[ci]
                probs[active[:, None], dest[None, :]] += wc[active, None] * p_sub
            novelty[active] += wc[active] * nov_sub
        row_sum = probs.sum(axis=1, keepdims=True)
        probs /= np.where(row_sum > 0.0, row_sum, 1.0)
        return probs.astype(np.float32), novelty

    def _transfer(self, X_new, *, probabilities, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None):
        if self._X_ref is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        array = X_new.tocsr() if sparse.issparse(X_new) else np.asarray(X_new)
        d = self._X_ref.shape[1]
        if array.ndim != 2 or array.shape[1] != d:
            raise ValueError(f"X_new must have shape (Nq, {d}), got {array.shape}.")
        n = array.shape[0]
        if fine_n_classes is not None:
            width_out = fine_n_classes
        else:
            width_out = self.n_clusters_ if n_classes is None else n_classes
        if probabilities:
            pred = np.empty((n, width_out), dtype=np.float32)
            conf = None
        else:
            pred = np.empty(n, dtype=np.int32)
            conf = np.empty(n, dtype=np.float32)
        novelty = np.empty(n, dtype=np.float64)
        for slot in tiles(n, d + width_out + self._k_ref):
            raw = _read(array, slot)
            if not np.isfinite(raw).all():
                raise ValueError("X_new contains NaN or infinite values.")
            vote, novelty[slot] = self._vote_raw(
                raw,
                labels_ref=labels_ref,
                n_classes=width_out,
                fine_map=fine_map,
                fine_n_classes=fine_n_classes,
            )
            if probabilities:
                pred[slot] = vote
            else:
                pred[slot] = vote.argmax(axis=1)
                conf[slot] = vote.max(axis=1)
        return pred, conf, novelty

    def _transfer_cut(self, X_new: np.ndarray, n_clusters: Optional[int]):
        if self._X_ref is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        if n_clusters is None:
            pred, conf, novelty = self._transfer(X_new, probabilities=False)
            return pred, conf, novelty, self.n_clusters_
        requested = _validate_n_clusters(n_clusters)
        if requested > self.n_clusters_ and self._candidate_joins is not None and len(self._candidate_joins):
            mapping = self._fine_to_cut_map(requested)
            n_cats = min(self.n_clusters_ + len(self._candidate_joins), requested)
            if self._children is not None:
                pred, conf, novelty = self._transfer(
                    X_new, probabilities=False, fine_map=mapping, fine_n_classes=n_cats
                )
                return pred, conf, novelty, n_cats
            ref_labels = mapping[self._candidate_labels_ref]
            pred, conf, novelty = self._transfer(
                X_new, probabilities=False, labels_ref=ref_labels, n_classes=n_cats
            )
            return pred, conf, novelty, n_cats
        pred, conf, novelty = self._transfer(X_new, probabilities=False)
        pred = self._leaf_to_coarse_map(requested)[pred]
        return pred, conf, novelty, min(self.n_clusters_, requested)

    def predict_proba(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return normalized leaf votes and relative distance, without refitting."""
        probs, _, novelty = self._transfer(X_new, probabilities=True)
        return probs, novelty

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Transfer labels, optionally matching the IDs of ``cut(n_clusters)``."""
        labels, _, _, _ = self._transfer_cut(X_new, n_clusters)
        return labels


def fissure(X: np.ndarray, device: str = "auto") -> np.ndarray:
    """Fit FISSURE and return flat cluster labels."""
    return Fissure(device=device).fit_predict(X)
