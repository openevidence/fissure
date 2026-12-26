"""Public FISSURE estimator and its frozen label-transfer reference."""

from __future__ import annotations

import errno
import heapq
import math
import operator
import os
import threading
import tempfile
from contextlib import nullcontext
import warnings
from typing import Optional, Tuple

import numpy as np

from .._parts import Part, assemble, level, name
from . import _native
from ._device import resolve_device
from ._graph import contacts, query, shell
from ._stats import coarsen, dense
from ._support import _TILE, CAPACITY, Rows, quadrature, tiles


def _contact_order(contacts, volume):
    """Greedy normalized contacts, without a dense leaf-by-leaf array.

    Until its numerator changes, each contact can only get weaker as its
    endpoints absorb more mass. The heap stores these upper bounds; only
    a changed numerator needs an immediate insertion. Discard obsolete
    pairs and refresh loose bounds on removal.
    """
    volume = volume.tolist()
    links = [{j: row[j] for j in np.flatnonzero(row).tolist()} for row in contacts.tolist()]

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


def _ward(mass, centres):
    """Weighted Ward joins between components, in order of variance increase."""
    k = len(mass)
    joins, height = np.empty((k - 1, 2), np.int64), np.empty(k - 1)
    _native.serial("fissure_ward", k, centres.shape[1], np.array(mass), np.array(centres), joins, height)
    return joins[np.argsort(height, kind="stable")]


def _canonical_order(z, sites, count):
    """Order contiguous labels lexicographically by count-weighted site center."""
    k = int(z.max()) + 1
    sums, mass = np.empty((k, sites.d)), np.empty(k)
    _native.call("fissure_sums", sites.ref, np.ascontiguousarray(z, np.int32), count, k, sums, mass)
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


def _hierarchy(z, sites, count, contacts, volume):
    """Join reported leaves by normalized contact.

    Heights encode the resulting order, not p-values. The hierarchy cannot
    feed back into either the inferred leaf count or their membership.
    """
    k = int(z.max()) + 1
    rank, mass, centres = _canonical_order(z, sites, count)
    order = np.argsort(rank)
    tree, scores = np.empty((k - 1, 4)), np.empty(k - 1)
    nodes = np.arange(k)
    leaves = np.ones(k, dtype=np.int64)
    for step, (i, j, score) in enumerate(_contact_order(contacts[np.ix_(order, order)], volume[order])):
        leaves[i] += leaves[j]
        tree[step] = nodes[i], nodes[j], step + 1, leaves[i]
        scores[step] = score
        nodes[i] = step + k
    return rank[z], tree, mass, centres, scores


def _compose_components(children, origin, unit, mean):
    """Compose disconnected component fits into one canonical hierarchy and fine forest.

    Within-component contact merges precede cross-component Ward merges and
    follow the exact global normalized-contact order via a topological min-heap.
    """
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
        for i, j in _ward(r_mass, r_centre):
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


def _pass(x, owner, count, graph):
    """Propose and merge once. Lets go of the working space of the rows."""
    coarse = graph.propose()
    proposal = graph.refine(coarse)
    try:
        return (proposal, *coarsen(x, owner, count, coarse, proposal, graph))
    finally:
        for space in (x.blocks, x.store, x.projection):
            if space is not None:
                space.close()
        # Blocks point back at their rows. Break the cycle before the
        # next table needs this space for its input.
        x._held.clear()


def _settle(array, index, device, x, owner, count, graph, z):
    """Fit every group of the first pass on its own, until every piece stays whole.

    What holds for a table has to hold for each of its groups, on its own
    rows and its own contacts. Returns the parts and the pairs tested.
    """
    k, d = int(z.max()) + 1, array.shape[1]
    start, item = np.empty(k + 1, np.int64), np.empty(len(owner), np.uint32)
    _native.serial("fissure_partition", len(owner), owner, np.ascontiguousarray(z, np.int32), k, start, item)
    origin, unit, mean = x.source.origin, x.source.unit, x.source.mean
    mapped = index is None and _native.RowStore.mapped(array)

    def alone(path, sites, rows):
        """The part that these rows are, or else the groups that they split into, and the pairs tested."""
        row_ids = rows if index is None else index[rows]
        paged_sub = mapped and len(rows) * array.itemsize * d > _native.RowStore.capacity
        sub_file = None
        try:
            if paged_sub:
                if int(rows[-1]) - int(rows[0]) + 1 == len(rows):
                    sub_array = array[int(rows[0]):int(rows[-1]) + 1]
                else:
                    sub_file = tempfile.TemporaryFile()
                    stride = array.itemsize * d
                    width = max(1, _TILE // stride)
                    first = 0
                    while first < len(rows):
                        begin = int(rows[first])
                        last = np.searchsorted(rows, np.uint32(min(begin + width, _native.OWN)))
                        part = array[begin:int(rows[last - 1]) + 1]
                        try:
                            batch = part if last - first == len(part) else part[rows[first:last] - begin]
                            if sub_file.write(memoryview(batch)) != batch.nbytes:
                                raise OSError("Incomplete settle row store.")
                        finally:
                            _native.serial("fissure_retire", _native.Source(part).ref)
                        first = last
                    sub_file.flush()
                    sub_array = np.memmap(sub_file, dtype=array.dtype, mode="r", shape=(len(rows), d))
                own = Rows(sub_array, None, device, pages=True)
            else:
                own = Rows(array, row_ids, device, pages=False)
            local = np.searchsorted(sites, owner[rows]).astype(owner.dtype)
            values = own.span()
            if len(sites) == 1:
                proposal, label, merges, pairs = np.zeros(1, np.int32), np.zeros(1, np.int32), [], 0
            else:
                proposal, label, pairs, merges, *_ = _pass(own, local, count[sites], graph.among(sites, (unit / own.source.unit) ** 2))
            n, scale = len(rows), own.source.unit / unit
            centre = (own.source.mean * own.source.unit + (own.source.origin - origin)) / unit - mean
            error = scale * scale * float(values.sum()) / (n * (n - 1.0)) if n > 1 else 0.0
        finally:
            if sub_file is not None:
                sub_file.close()
        groups = int(label.max()) + 1
        if groups > 1:
            home = label[local]
            return None, [(path + (g,), sites[label == g], rows[home == g]) for g in range(groups)], pairs
        return Part(sites, path[0], n, centre, error, proposal, merges), [], pairs

    def memory(sites, rows):
        r_arr = np.asarray(rows)
        base = _memory(np.asarray(sites), d) + (48 * r_arr if device else 0)
        if mapped:
            base = base + np.where(r_arr * (array.itemsize * d) > _native.RowStore.capacity, 3 * _native.RowStore.capacity, 0)
        return base

    todo = [((g,), np.flatnonzero(z == g), item[start[g]:start[g + 1]]) for g in range(k)]
    parts, tested = {}, 0
    while todo:
        found = [None] * len(todo)

        def fit(job):
            found[job] = alone(*todo[job])

        need = memory([len(sites) for _, sites, _ in todo], [len(rows) for _, _, rows in todo])
        room = memory(len(z), len(owner))
        if mapped:
            avail = _available_memory()
            if avail is not None:
                room = min(room, max(int(need.min()), avail // 2))
        _fit_together(fit, need, room, device)
        paths, todo = [path for path, *_ in todo], []
        for path, (part, more, pairs) in zip(paths, found):
            tested += pairs
            todo += more
            if part is not None:
                parts[path] = part
    return [parts[path] for path in sorted(parts)], tested

def _read(array, rows):
    """A few raw rows as binary64."""
    if np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError("Expected a real-valued matrix.")
    block = array[rows]
    return np.ascontiguousarray(block.toarray() if hasattr(block, "toarray") else block, dtype=np.float64)


def _memory(sites, d):
    """Working memory in bytes of a fit, for scheduling: its graph, its matrices, one tile of packed rows."""
    return 2800 * sites + 64 * d * np.minimum(sites, d) + np.minimum(4 * sites * d, _TILE)


def _available_memory():
    """Conservative available host/cgroup memory in bytes on Linux, or None."""
    caps = []
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as handle:
                raw = handle.read().strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < (1 << 50):
                    caps.append(val)
        except OSError:
            pass
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    caps.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    return min(caps) if caps else None


def _parallelism(need, room):
    """Even the smallest jobs cannot run together beyond this count."""
    fit = int(np.count_nonzero(np.cumsum(np.sort(need)) <= room))
    return min(_native.crew(), max(1, fit))


def _side_by_side(work, need, room):
    """Run work(i) for all i, the largest first, several at a time.

    Jobs start only while what they ``need`` fits into ``room``; a single job
    may always run.
    """
    turn = threading.Condition()
    waiting = np.argsort(-need, kind="stable").tolist()
    held, failure = 0, None

    def worker():
        nonlocal held, failure
        while True:
            with turn:
                while waiting and failure is None:
                    # The largest job that fits; small ones fill the gaps.
                    job = next((i for i in waiting if held == 0 or held + need[i] <= room), None)
                    if job is not None:
                        break
                    turn.wait()
                else:
                    return
                waiting.remove(job)
                held += need[job]
            try:
                work(job)
            except BaseException as error:
                failure = failure or error
            with turn:
                held -= need[job]
                turn.notify_all()

    helpers = [threading.Thread(target=worker) for _ in range(_parallelism(need, room) - 1)]
    for helper in helpers:
        helper.start()
    try:
        worker()
    finally:
        for helper in helpers:
            helper.join()
    if failure is not None:
        # Its traceback includes these worker closures and the failed row
        # store. Break the cycle before a caller retries without paging.
        try:
            raise failure
        finally:
            failure = None


def _fit_together(fit, need, room, device):
    """Run fit(i) for all tables, several at a time, on the processors of the caller."""
    slots, remaining = _native.threads(), len(need)
    most = _parallelism(need, room)
    accounting = threading.Lock()

    def share():
        return max(1, slots // min(most, remaining))

    def run(job):
        nonlocal remaining
        with _native.team(share if device else lambda: slots, share):
            fit(job)
        with accounting:
            remaining -= 1

    _side_by_side(run, need, room)


class _ComponentRows:
    """Stable component rows, and the labels to scatter after composition."""

    def __init__(self, owner, component, count, file):
        self.start = np.empty(count + 1, np.int64)
        item = np.empty(len(owner), dtype=np.uint32)
        _native.serial("fissure_partition", len(owner), owner, component, count, self.start, item)
        self.file = file
        if file is None:
            self.item, self.owner = item, owner
            return
        # The row ids support random access while fitting the children.
        # The owner ids are read only once in physical order on output.
        save = file.fileno()
        _native.serial("fissure_save", save, 0, item.nbytes, item)
        for part in tiles(len(item), owner.itemsize):
            block = owner[item[part]]
            offset = item.nbytes + part.start * owner.itemsize
            _native.serial("fissure_save", save, offset, block.nbytes, block)
        self.end = item.nbytes + owner.nbytes
        self.fine = np.empty(count, dtype=bool)
        if os.fstat(save).st_size != self.end:
            raise RuntimeError("Incomplete membership store.")
        self.item = np.memmap(file, dtype=item.dtype, mode="r", shape=item.shape)
        self.owner_dtype = owner.dtype

    def hold(self, c, rows, child):
        if self.file is None:
            return
        _native.retire_index(rows)
        self.fine[c] = child._candidate_labels is not None
        at = int(self.start[c])
        # Child cluster and fine IDs are bounded by the number of rows.
        # The parent can discard local labels as soon as the ranges are
        # complete; composing the hierarchies needs no per-row state.
        for labels in (child.labels_, child._candidate_labels):
            if labels is None:
                continue
            for part in tiles(len(rows), 4):
                block = np.ascontiguousarray(labels[part], dtype=np.int32)
                _native.serial("fissure_save", self.file.fileno(), self.end + (at + part.start) * 4, block.nbytes, block)
            at += len(self.item)
        child.labels_ = child._candidate_labels = None

    def outputs(self, c, child):
        start, end = map(int, self.start[c:c + 2])
        if self.file is None:
            rows = self.item[start:end]
            small = child.labels_ if child._candidate_labels is None else child._candidate_labels
            yield rows, child.labels_, small, self.owner, rows
            return

        def read(origin, first, count, dtype):
            values = np.empty(count, dtype=dtype)
            offset = origin + first * values.itemsize
            _native.serial("fissure_unstage", self.file.fileno(), offset, values.nbytes, values)
            return values

        for part in tiles(end - start, 8):
            a, n = start + part.start, part.stop - part.start
            rows = self.item[a:a + n]
            owner = read(self.item.nbytes, a, n, self.owner_dtype)
            labels = read(self.end, a, n, np.int32)
            small = read(self.end, a + len(self.item), n, np.int32) if self.fine[c] else labels
            yield rows, labels, small, owner, None
            _native.retire_index(rows)


class Fissure:
    """Infer connected populations and a hierarchy without a resolution knob.

    ``device`` may be ``"cpu"``, ``"cuda"`` or ``"auto"``. CUDA can accelerate
    neighbour searches, graph operations and projections. Candidate searches
    retain all possible ties for exact ranking. The processor supplies the
    same operations when an accelerator or its scratch space is unavailable.
    All observations participate in fitting. Beyond the packed graph capacity
    (65,536 sites) the graph is a deterministic Voronoi approximation.
    Disconnected components of the reversible contact graph are independent
    Markov chains and are inferred on their own empirical supports.

    A fitted model refers to the original matrix for ``predict``. Keep that
    matrix unchanged, or pass a copy to keep it apart. On Linux a read-only,
    C-contiguous float32 or float64 file mapping can be read in windows;
    intermediate row orders use the system temporary directory and, when
    available, a bounded portion of device memory. Labels and row indices
    still require space proportional to the number of observations.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self.labels_ = None
        self.n_clusters_ = 0
        self.linkage_ = None
        self.stats_ = {}
        self._sites = None
        self._digest = None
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
        array = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(f"X must be a non-empty 2D array, got shape {array.shape}.")
        # Fit a fresh model and adopt it whole: a refit that fails leaves the
        # previous one untouched.
        model = Fissure(self.device)
        model._device_resolved_ = resolve_device(self.device)
        if array.shape[1] == 0:
            warnings.warn(
                "Input matrix has 0 features (no latent structure); returning a single cluster K = 1.",
                UserWarning,
                stacklevel=2,
            )
            # A constant feature carries the same absence of structure.
            model._fit(np.zeros((array.shape[0], 1), dtype=np.int8), None)
            model._origin_ = model._mean_ = np.empty(0)
            model._X_ref = model._leaf_centres_raw_ = model._cand_centres_raw_ = np.empty((1, 0))
            model._is_megascale = False
        else:
            backend = model._device_resolved_
            try:
                model._fit(array, None)
            except OSError as error:
                if not (_native.RowStore.mapped(array) and error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG)):
                    raise
                model = None
            if model is None:
                # Drop all partial fits (including the exception traceback)
                # before restarting with the ordinary matrix reader.
                warnings.warn("Insufficient temporary space; retrying with the full matrix in host memory.", RuntimeWarning, stacklevel=2)
                model = Fissure(self.device)
                model._device_resolved_ = backend
                model._fit(array, None, pages=False)
        self.__dict__.update(model.__dict__)
        return self

    def _fit(self, array, index, *, pages=True):
        """Fit the rows of ``array`` listed in ``index`` (all rows when None)."""
        x = Rows(array, index, self._device_resolved_ == "cuda", pages=pages)
        sites, owner, count, spread = quadrature(x)
        n = len(x)
        self._origin_, self._scale_, self._mean_ = x.source.origin, x.source.unit, x.source.mean
        self._sites, self._counts_ref = sites, count
        sites = sites.compact()
        self._digest = sites.digest() if self._sites.raw is array else None
        self._is_megascale = len(sites) < n

        if len(sites) == 1:
            # The entire empirical support is one point. No interface exists.
            z = np.zeros(1, dtype=np.int32)
            self._rho_ref, self._tau2_ref, self._k_ref = np.zeros(1), np.ones(1), 0
            self._report(n, 1, 0, z, np.empty((0, 4)), np.array([float(n)]), sites.load(), np.empty(0))
            self.labels_ = np.zeros(n, dtype=np.int32)
            return self

        dimension = len(x.span())
        if x.store is not None and not x.external:
            x.store.close()
            x.store = None
        graph, self._k_ref, self._rho_ref, self._tau2_ref = contacts(sites, count, dimension, spread)
        n_cc, cc = graph.components()
        if n_cc > 1:
            # Exact direct-sum decomposition of a disconnected reversible
            # Markov chain: each connected component has zero transition
            # rate to all others and is inferred on its own support.
            del x, graph, spread
            component = _canonical_order(cc, sites, count)[0][cc]
            paged = pages and index is None and _native.RowStore.mapped(array)
            separate = paged and len(owner) * np.dtype(np.uint32).itemsize > _native.RowStore.capacity
            with tempfile.TemporaryFile() if separate else nullcontext() as file:
                members = _ComponentRows(owner, component, n_cc, file)
                del owner
                return self._fit_components(array, index, members, component, paged)

        proposal, z, tested, merges, links, volume, reach = _pass(x, owner, count, graph)
        if len(volume) > 1:
            parts, more = _settle(array, index, self._device_resolved_ == "cuda", x, owner, count, graph, z)
            tested += more
            touching = graph.quotient(name(parts, len(z)))[:2]
            z, proposal, merges = assemble(parts, *level(parts, *touching, reach), len(z))
            links, volume = dense(graph.quotient(z))
        candidates = int(proposal.max()) + 1
        del graph, x
        z, tree, mass, centres, scores = _hierarchy(z, sites, count, links, volume)
        self._report(n, candidates, tested, z, tree, mass, centres, scores)
        self.labels_ = z[owner]
        fine, joins, margins, centres = _fine_hierarchy_full(proposal, merges, sites, count)
        if fine is not None:
            self._candidate_labels_ref, self._candidate_joins, self._cand_margins_ = fine, joins, margins
            self._cand_centres_raw_ = self._raw(centres)
            self._candidate_labels = fine.astype(np.min_scalar_type(candidates - 1))[owner]
        return self

    @property
    def _X_ref(self):
        """The reference sites in normalized units, as a new array."""
        return None if self._sites is None else self._sites.load()

    @_X_ref.setter
    def _X_ref(self, table):
        self._sites = None if table is None else _native.Source(np.ascontiguousarray(table, dtype=np.float64))
        self._digest = None  # this table is the model's own

    def _verify(self):
        """Refuse to answer from a matrix that was changed after the fit."""
        if self._digest is not None and self._sites.digest() != self._digest:
            raise ValueError("The matrix this model was fitted on has been changed in place. Fit again, or fit on a copy.")
        for child in self._children or ():
            child._verify()

    def _raw(self, centres):
        """Undo the normalization of a few points."""
        return (centres + self._mean_) * self._scale_ + self._origin_

    def _report(self, n, candidates, tested, z, tree, mass, centres, scores, components=None):
        """Record the leaves, their hierarchy and the frozen reference labels."""
        self.n_clusters_ = len(mass)
        self.linkage_ = tree
        self.stats_ = {
            "K": self.n_clusters_,
            "n_observations": n,
            "n_graph_sites": len(self._sites),
            **({} if components is None else {"n_components": components}),
            "n_candidates": candidates,
            "n_merges_tested": tested,
            "n_certified_splits": self.n_clusters_ - 1,
        }
        self._labels_ref = z
        self._leaf_mass_, self._join_scores_ = mass, scores
        self._leaf_centres_raw_ = self._cand_centres_raw_ = self._raw(centres)

    def _reindex(self, packed, array, rows):
        """Replace temporary row ids by ids in the original matrix."""
        sites = self._sites
        if sites.raw is packed:
            index = sites.index.copy()
            external = index < _native.OWN
            index[external] = rows[index[external]]
            self._sites = _native.Source(array, index, sites.origin, sites.unit, sites.mean, sites.table, sites._c.device)
        for child in self._children or ():
            child._reindex(packed, array, rows)

    def _fit_staged(self, array, rows, staged, first):
        shape = len(rows), array.shape[1]
        stride = array.itemsize * shape[1]
        offset = int(first) * stride
        if len(rows) * stride > _native.RowStore.capacity:
            packed = np.memmap(staged, dtype=array.dtype, mode="r", offset=offset, shape=shape)
        else:
            packed = np.empty(shape, dtype=array.dtype)
            _native.serial("fissure_unstage", staged.fileno(), offset, packed.nbytes, packed)
        self._fit(packed, None)
        self._reindex(packed, array, rows)

    def _fit_page(self, array, rows):
        """Rows are in increasing input order by construction of the partition."""
        d = array.shape[1]
        shape = (len(rows), d)
        size = array.itemsize * d
        width = max(1, _TILE // size)
        spill = size * len(rows) > _native.RowStore.capacity
        if spill and int(rows[-1]) - int(rows[0]) + 1 == len(rows):
            # An entire contiguous interval is already a stable file view.
            packed = array[int(rows[0]):int(rows[-1]) + 1]
            self._fit(packed, None)
            self._reindex(packed, array, rows)
            return
        with tempfile.TemporaryFile() if spill else nullcontext() as file:
            if not spill:
                packed = np.empty(shape, dtype=array.dtype)
            first = 0
            while first < len(rows):
                begin = int(rows[first])
                last = np.searchsorted(rows, np.uint32(min(begin + width, _native.OWN)))
                part = array[begin:int(rows[last-1]) + 1]
                try:
                    batch = part if last-first == len(part) else part[rows[first:last] - begin]
                    if spill:
                        if file.write(memoryview(batch)) != batch.nbytes:
                            raise OSError("Incomplete component row store.")
                    else:
                        packed[first:last] = batch
                finally:
                    _native.serial("fissure_retire", _native.Source(part).ref)
                first = last
            if spill:
                file.flush()
                packed = np.memmap(file, dtype=array.dtype, mode="r", shape=shape)
            self._fit(packed, None)
            self._reindex(packed, array, rows)

    def _fit_components(self, array, index, members, component, paged):
        """Fit every disconnected component on its own rows and join the hierarchies."""
        start, item = members.start, members.item
        n, n_cc = len(item), len(start) - 1
        children = [Fissure(device=self.device) for _ in range(n_cc)]

        def fit(c):
            rows = item[start[c]:start[c + 1]]
            children[c]._device_resolved_ = self._device_resolved_
            if staged is not None:
                children[c]._fit_staged(array, rows, staged, start[c])
            elif paged:
                children[c]._fit_page(array, rows)
            else:
                children[c]._fit(array, rows if index is None else index[rows])
            members.hold(c, rows, children[c])

        # Room for one connected table and the graph of a second: while one is cut
        # into proposals, mostly on one thread, the other keeps the processors busy.
        d = array.shape[1]
        sizes = np.diff(start)
        need = _memory(np.minimum(sizes, CAPACITY), d)
        room = _memory(CAPACITY, d) + _memory(CAPACITY, 1) + _TILE
        if paged:
            # Each spilled child opens RowPages/BlockStore I/O windows (~3 * RowStore.capacity).
            need = need + np.where(sizes * (array.itemsize * d) > _native.RowStore.capacity, 3 * _native.RowStore.capacity, 0)
        if self._device_resolved_ == "cuda":
            need = need + sizes * (48 + (array.itemsize * d if paged else 0))
            room = max(room, _native.threads() * 16 * _TILE)
        if paged:
            # Respect host/cgroup memory ceiling so concurrent paged children never exceed 50% of free RAM.
            avail = _available_memory()
            if avail is not None:
                room = min(room, max(int(need.min()), avail // 2))

        # The stable, packed route costs one source read, one stage write,
        # and one stage read. When the sum of the component spans is shorter
        # than that, use the original ordered gathers.
        transpose = False
        if paged:
            tails = item[start[1:] - 1].astype(np.int64)
            transpose = int(np.sum(tails - item[start[:-1]] + 1)) > 3 * n
        with tempfile.TemporaryFile() if transpose else nullcontext() as staged:
            if staged is not None:
                _native.call("fissure_stage", _native.Source(array).ref, start, item, n_cc, staged.fileno())
                if members.file is not None:
                    _native.retire_index(item)
            _fit_together(fit, need, room, self._device_resolved_ == "cuda")
        leaf_maps, tree, mass, centres_raw, scores, cand_maps, cand_joins, cand_margins, cand_raw = _compose_components(
            children, self._origin_, self._scale_, self._mean_
        )
        candidates = sum(c.stats_["n_candidates"] for c in children)
        self._report(n, candidates, sum(c.stats_["n_merges_tested"] for c in children), component, tree, mass,
                     centres_raw, scores, components=n_cc)
        self._leaf_centres_raw_, self._cand_centres_raw_ = centres_raw, cand_raw
        self._candidate_joins, self._cand_margins_ = cand_joins, cand_margins
        self.labels_ = np.empty(n, dtype=np.int32)
        if cand_joins is not None:
            self._candidate_labels = np.empty(n, dtype=np.min_scalar_type(candidates - 1))
            self._candidate_labels_ref = np.full(len(component), candidates, dtype=np.int32)
        for c, child in enumerate(children):
            for rows, labels, local, owners, position in members.outputs(c, child):
                self.labels_[rows] = leaf_maps[c][labels]
                if cand_joins is not None:
                    fine = cand_maps[c][local]
                    self._candidate_labels[rows] = fine
                    _native.serial("fissure_least", len(rows), position, owners, fine.astype(np.int32), self._candidate_labels_ref)
            # The observations' own labels are kept once, at the top.
            child.labels_ = child._candidate_labels = None
        self._is_megascale |= any(c._is_megascale for c in children)
        self._children, self._cc_labels_ref = children, component
        self._cc_leaf_maps, self._cc_cand_maps = leaf_maps, cand_maps
        return self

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

    def _vote(self, raw, labels_ref=None, n_classes=None):
        """Shepard interpolation of closed-neighbourhood affinities."""
        if raw.shape[1] == 0:
            return np.ones((len(raw), 1), np.float32), np.zeros(len(raw), np.float64)
        x = self._transform(raw)
        # Squared distances, accumulated over all features and relative
        # to the narrowest reference shell, must fit in binary64. This is
        # a representability check; no distance or novelty is clipped.
        # Normalized reference coordinates are at most 2.
        bound = math.sqrt(np.finfo(float).max / x.shape[1] / max(1, self._k_ref))
        bound *= min(1.0, math.sqrt(self._tau2_ref.min()))
        if np.max(np.abs(x)) >= bound - 2.0:
            raise ValueError("X_new is outside the numerical range of this reference.")
        # Sites read from the caller's matrix are in its units; a stored table is normalized.
        sites = self._sites.compact()
        points = _native.Source(raw if sites.origin is self._origin_ else x, None, sites.origin, sites.unit, sites.mean)
        if not self._k_ref:
            return np.ones((len(x), 1), np.float32), query(sites, points, 1)[1][:, 0]
        ids, dist = query(sites, points, self._k_ref)
        rho, width = shell(dist)
        d2 = dist * dist
        floor2 = self._rho_ref[ids] ** 2
        shell2 = self._tau2_ref[ids]
        local = (d2 - rho[:, None]**2) / width[:, None]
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
        return probs.astype(np.float32), novelty

    def _vote_raw(self, raw, *, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None):
        """Evaluate Shepard votes on a raw float64 tile, composing disconnected components."""
        if self._children is None:
            return self._vote(raw, labels_ref=labels_ref, n_classes=n_classes)
        p_comp, _ = self._vote(
            raw,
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
        if self._sites is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        array = X_new.tocsr() if hasattr(X_new, "tocsr") else np.asarray(X_new)
        self._verify()
        d = self._sites.d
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
        if self._sites is None:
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
