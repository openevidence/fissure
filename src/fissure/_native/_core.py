"""Public FISSURE estimator and its frozen label-transfer reference."""

from __future__ import annotations

import errno
import heapq
import math
import operator
import os
from pathlib import Path
import threading
import tempfile
from contextlib import contextmanager, nullcontext
import warnings
from ctypes import byref
from typing import Optional, Tuple

import numpy as np

from .. import _view
from .._graph_embed import fit_graph_with_fissure
from .._io import load_model, save_model
from .._pbx import is_pbx_source, load_pbx_matrix, load_pbx_matrix_with_ref, rows_of
from .._parts import doubled, elsewhere, keep_all, moved, places, tell_few_rows, within
from . import _native
from ._device import resolve_device
from ._graph import contacts, query, shell
from ._stats import _Blocks, _Seen, coarsen, dense
from ._support import _TILE, CAPACITY, Rows, quadrature, tiles

# Votes are given in single precision.
_CLOSE = 8.0 * float(np.finfo(np.float32).eps)
# A smaller share of a row's vote is lost when it is rounded next to the others.
_FAINT = 0.5 * float(np.finfo(np.float32).eps)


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
    if isinstance(n_clusters, (bool, np.bool_)):
        raise ValueError(f"n_clusters must be a positive integer, got {n_clusters!r}.")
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


def _compose_components(children, origin, unit, mean, touch=None):
    """Compose fits of separate groups of rows into one canonical hierarchy and fine forest.

    Within-group contact merges precede all others and follow the exact global
    normalized-contact order via a topological min-heap. Disconnected
    components then meet by Ward. Groups of one connected table first become
    whole and then meet in the order of their own contacts, which ``touch``
    gives with the volume of every group.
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

    # Every contact root that is left is one connected part of its group.
    parts = []
    for ci in range(len(children)):
        parts.append([
            (int(node_min_leaf[ci][u]), int(node_gid[ci][u]), int(node_leaves[ci][u]), float(node_mass[ci][u]), node_centre[ci][u])
            for u in range(len(node_gid[ci])) if node_gid[ci][u] >= 0 and not node_is_merged[ci][u]
        ])

    def join(a, b, score):
        """One node for two, each given as its ID and number of leaves."""
        nonlocal step
        ga, gb = min(a[0], b[0]), max(a[0], b[0])
        tree[step] = (ga, gb, step + 1, a[1] + b[1])
        join_scores[step] = score
        step += 1
        return k_total + step - 1, a[1] + b[1]

    def ward(roots, score=np.inf):
        """Join parts without contacts, taken in the canonical order of their smallest leaf IDs."""
        roots = sorted(roots, key=lambda root: root[0])
        node = [root[1:3] for root in roots]
        if len(roots) > 1:
            mass, centres = np.array([root[3] for root in roots]), np.vstack([root[4] for root in roots])
            for i, j in _ward(mass, centres):
                node[i] = join(node[i], node[j], score)
        return node[0]

    if touch is None:
        ward([root for roots in parts for root in roots])
    else:
        meets = list(_contact_order(*touch))
        # Parts of one group are no components of the table: they join by the time the first two groups
        # meet. Only components that nothing connects have an infinite score, and an outer tree relies on it.
        first = min(score for _, _, score in meets)
        node = [ward(roots, first) for roots in parts]
        for i, j, score in meets:
            node[i] = join(node[i], node[j], score)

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


class _Group(_view.Group):
    """One group of a table on the compiled kernels."""

    matmul, eigh, settle = staticmethod(_native.matmul), staticmethod(_native.eigh), staticmethod(_native.settle)

    def __init__(self, table, ids, rows):
        whole = ids is None
        self.table, self.rows, self.ids = table, rows, ids
        self.graph = table.graph if whole else table.graph.among(ids, 1.0)
        self.owner = table.owner if whole else table.within(ids, rows)
        self.sites = table.sites if whole else table.sites.select(ids)
        self.spread = table.spread if whole or table.spread is None else table.spread[ids]
        self.weight = table.count if whole else table.count[ids]
        pieces = table.pieces if whole else self.graph.propose()
        pts = self.sites.load()
        sc = self.sites.unit / table.x.source.unit
        if sc != 1.0:
            pts *= sc
        super().__init__(pts, self.weight, pieces)

    def walk(self, ids):
        spread = None if self.spread is None else self.spread[ids]
        graph = contacts(self.sites.select(ids), self.weight[ids], max(1, min(self.rank, len(ids) - 1)), spread, shell=False)[0]
        self.half = graph
        return np.unique(graph.propose(), return_inverse=True)[1]

    def see(self, axes, shift):
        table, n, (d, q) = self.table, len(self.owner), axes.shape
        source, spill = table.x.source, table.mapped and 4 * n * q > _native.RowStore.capacity
        with tempfile.TemporaryFile() if spill else nullcontext() as file:
            rows = None if spill else np.empty((n, q), np.float32)
            for part in tiles(n, max(d, q)):
                block = np.empty((part.stop - part.start, q))
                some = np.arange(part.start, part.stop, dtype=np.uint32) if self.rows is None else self.rows[part]
                _native.call("fissure_read", byref(_native.Measure(source.select(some), None, axes)), block)
                block = (block - shift[self.owner[part]]).astype(np.float32)
                if not spill:
                    rows[part] = block
                elif file.write(memoryview(block)) != block.nbytes:
                    raise OSError("Incomplete store of a view.")
                if table.mapped:
                    _native.serial("fissure_retire", _native.Source(source.raw[int(some[0]):int(some[-1]) + 1]).ref)
            if spill:
                file.flush()
                rows = np.memmap(file, dtype=np.float32, mode="r", shape=(n, q))
            x = Rows(rows, None, table.device, pages=spill)
            sites, owner, count, spread = quadrature(x)
            graph = contacts(sites, count, len(x.span()), spread, shell=False)[0] if len(sites) > 1 else None
            if graph is None:
                label = np.zeros(1, np.int32)
            else:
                # The view tells who touches whom; places, spreads and motions stay those in all directions.
                coarse = graph.propose()
                proposal = graph.refine(coarse)
                seen_ = _Seen(rows, proposal[owner], retire=spill)
                seen_.square /= x.source.unit ** 2
                seen_.sum /= x.source.unit
                if spread is not None:
                    seen_.square -= np.bincount(proposal, weights=np.asarray(count) * spread, minlength=len(seen_.square))
                with table.open(self.ids, self.rows, own=False) as full:
                    label = coarsen(full.x, owner, count, coarse, proposal, graph, sites.load(), None, seen_)[0]
            for space in (x.blocks, x.store, x.projection):
                if space is not None:
                    space.close()
            x._held.clear()
            del graph, sites, x, rows
        votes = np.zeros((len(shift), int(label.max()) + 1), np.int64)
        for part in tiles(n, 1):
            at = self.owner[part].astype(np.int64) * votes.shape[1] + label[owner[part]]
            votes += np.bincount(at, minlength=votes.size).reshape(votes.shape)
        return votes.argmax(axis=1)

    def around(self, place):
        return self.graph.surroundings(place)

    def contacts(self):
        return self.graph.w, self.graph.col, self.graph.ptr

    def strides(self, place, mean, mass, part):
        return self.graph.strides(place, mean, mass, part)

    def leads(self, part, k=None):
        return self.graph.leads(part, k)


class _Table(_view.Table):
    """Some rows of a matrix on the compiled kernels."""

    def __init__(self, array, index, device, pages, x, values, sites, owner, count, spread, graph, top):
        self.array, self.index, self.device, self.pages = array, index, device, pages
        self.x, self.sites, self.owner, self.count, self.spread, self.graph = x, sites, owner, count, spread, graph
        self.frame, self.square = (x.source.origin, x.source.unit, x.source.mean), float(values.sum())
        self.top = self.frame if top is None else top
        self.mapped = pages and index is None and _native.RowStore.mapped(array)

    def merge(self, part=None, passage=None):
        x = self.x
        try:
            if self.graph is None:  # a single site
                z = np.zeros(1, np.int32)
                return z, z, z, 0, [], np.zeros(1)
            coarse = self.graph.propose() if part is None else np.ascontiguousarray(part, np.int32)
            proposal = self.graph.refine(coarse) if part is None else coarse
            if self.sites.unit != x.source.unit or not np.array_equal(self.sites.origin, x.source.origin):
                rel = self.sites._view()
                rel.relocate(x.source.origin, x.source.unit, x.source.mean)
                pts = rel.load()
            else:
                pts = self.sites.load()
            z, tested, merges, *_, reach = coarsen(x, self.owner, self.count, coarse, proposal, self.graph, pts, passage)
            return coarse, proposal, z, tested, merges, reach
        finally:
            # Lets go of the working space of the rows.
            for space in (x.blocks, x.store, x.projection):
                if space is not None:
                    space.close()
            # Blocks point back at their rows. Break the cycle before the
            # next table needs this space for its input.
            x._held.clear()

    def touching(self, label):
        return self.graph.quotient(label)[:2]

    def fallen(self):
        return np.zeros(1, np.int32) if self.graph is None else self.graph.components()[1]

    def view(self, ids, rows):
        return _Group(self, ids, rows)

    def within(self, ids, rows):
        """The site of some rows, counted among some of the sites."""
        return np.searchsorted(ids, self.owner[rows]).astype(self.owner.dtype)

    def where(self, ids):
        return (self.sites if ids is None else self.sites.select(ids)).load()

    def split(self, label, ids, rows):
        owner, k = self.owner if ids is None else self.within(ids, rows), int(label.max()) + 1
        start, item = np.empty(k + 1, np.int64), np.empty(len(owner), np.uint32)
        _native.serial("fissure_partition", len(owner), owner, np.ascontiguousarray(label, np.int32), k, start, item)
        own = [np.flatnonzero(label == g) for g in range(k)]
        if ids is not None:
            item, own = rows[item], [ids[sites] for sites in own]
        return [(sites, item[start[g]:start[g + 1]]) for g, sites in enumerate(own)]

    @contextmanager
    def open(self, ids, rows, own):
        array, index, whole = self.array, self.index, ids is None
        if not whole:
            index = rows if index is None else index[rows]
        spill = self.mapped and len(self.owner if whole else rows) * array.itemsize * array.shape[1] > _native.RowStore.capacity
        apart = spill and not whole and int(rows[-1]) - int(rows[0]) + 1 != len(rows)
        with tempfile.TemporaryFile() if apart else nullcontext() as file:
            if apart:
                self._copy(rows, file)
                array = np.memmap(file, dtype=array.dtype, mode="r", shape=(len(rows), array.shape[1]))
            elif spill and not whole:
                array = array[int(rows[0]):int(rows[-1]) + 1]
            index = None if spill else index
            x = Rows(array, index, self.device, pages=spill)
            values, length = x.span(), (self.x.source.unit / x.source.unit) ** 2
            owner, sites, count, spread, graph = self.owner, self.sites, self.count, self.spread, self.graph
            if not whole:
                owner, sites, count = self.within(ids, rows), sites.select(ids), count[ids]
                known = None if graph is None or graph.known is None else (graph.known[0], graph.known[1][ids])
                spread = None if spread is None else spread[ids]
                if len(ids) == 1:
                    graph = None
                elif own:
                    graph = contacts(sites, count, len(values), spread, shell=False, known=known)[0].among(np.arange(len(ids)), (sites.unit / x.source.unit) ** 2)
                else:
                    graph = graph.among(ids, length)
            yield _Table(array, index, self.device, self.pages, x, values, sites, owner, count, spread, graph, self.top)

    def _copy(self, rows, file):
        """Write some rows of a mapped matrix one after the other."""
        width, first = max(1, _TILE // (self.array.itemsize * self.array.shape[1])), 0
        while first < len(rows):
            begin = int(rows[first])
            last = np.searchsorted(rows, np.uint32(min(begin + width, _native.OWN)))
            part = self.array[begin:int(rows[last - 1]) + 1]
            try:
                batch = part if last - first == len(part) else part[rows[first:last] - begin]
                if file.write(memoryview(batch)) != batch.nbytes:
                    raise OSError("Incomplete settle row store.")
            finally:
                _native.serial("fissure_retire", _native.Source(part).ref)
            first = last
        file.flush()

    def _need(self, sites, rows):
        """Working memory of groups with so many sites and rows."""
        d = self.array.shape[1]
        base = _memory(sites, d) + (48 * rows if self.device else 0)
        if not self.mapped:
            return base + 4 * d * rows  # a view
        return base + np.where(rows * (self.array.itemsize * d) > _native.RowStore.capacity, 3 * _native.RowStore.capacity, 0)

    def together(self, work, jobs):
        found = [None] * len(jobs)

        def run(job):
            found[job] = work(*jobs[job])

        if len(jobs) == 1:
            return [work(*jobs[0])]
        need = self._need(np.array([len(ids) for ids, *_ in jobs]), np.array([len(rows) for _, rows, *_ in jobs]))
        room = self._need(len(self.count), len(self.owner))
        if self.mapped:
            avail = _available_memory()
            if avail is not None:
                room = min(room, max(int(need.min()), avail // 2))
        _fit_together(run, need, room, self.device)
        return found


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
    """Stable component rows, and the labels to scatter after composition.

    The components from ``kept`` on are not fitted again: ``place`` numbers the
    sites of each, and what its child says of a site holds for all its rows.
    """

    def __init__(self, owner, component, count, file, kept=None):
        self.kept = count if kept is None else kept
        if self.kept < count:
            order = np.argsort(component, kind="stable")
            self.place = np.empty(len(component), np.int64)
            first = np.searchsorted(component[order], np.arange(count))
            self.place[order] = np.arange(len(component)) - first[component[order]]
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

    def _told(self, child, owner):
        site = self.place[owner]
        labels = child._labels_ref[site]
        return labels, labels if child._candidate_labels_ref is None else child._candidate_labels_ref[site]

    def outputs(self, c, child):
        start, end = map(int, self.start[c:c + 2])
        if self.file is None and c >= self.kept:
            for part in tiles(end - start, 8):
                rows = self.item[start + part.start:start + part.stop]
                yield rows, *self._told(child, self.owner[rows]), self.owner, rows
            return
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
            if c >= self.kept:
                labels, small = self._told(child, owner)
            else:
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

    def __init__(self, device: str = "auto", n_threads: Optional[int] = None) -> None:
        self.device = device
        self.n_threads = _native.validate_n_threads(n_threads)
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
        self._pbx_ref = None
        self._graph_only = False

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit on a finite, non-empty observations-by-features matrix or `.pbx` source."""
        with _native.thread_scope(self.n_threads):
            return self._fit_public(X)

    def _fit_public(self, X: np.ndarray) -> "Fissure":
        pbx_ref = None
        if is_pbx_source(X):
            X, pbx_ref = load_pbx_matrix_with_ref(X)
        array = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(f"X must be a non-empty 2D array, got shape {array.shape}.")
        # Fit a fresh model and adopt it whole: a refit that fails leaves the
        # previous one untouched.
        model = Fissure(self.device, n_threads=self.n_threads)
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
                model = Fissure(self.device, n_threads=self.n_threads)
                model._device_resolved_ = backend
                model._fit(array, None, pages=False)
        model._pbx_ref = pbx_ref
        self.__dict__.update(model.__dict__)
        if not getattr(self, "_from_graph", False):
            tell_few_rows(self)
        return self

    def _fit(self, array, index, *, pages=True, others=()):
        """Fit the rows of ``array`` listed in ``index`` (all rows when None).

        ``others`` are the components that this one was found among: their
        frame, what ``elsewhere`` tells of them, and the number of this one.
        """
        x = Rows(array, index, self._device_resolved_ == "cuda", pages=pages)
        sites, owner, count, spread = quadrature(x)
        n = len(x)
        self._origin_, self._scale_, self._mean_ = frame = x.source.origin, x.source.unit, x.source.mean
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

        values = x.span()
        if x.store is not None and not x.external:
            x.store.close()
            x.store = None
        graph, self._k_ref, self._rho_ref, self._tau2_ref = contacts(sites, count, len(values), spread)
        n_cc, cc = graph.components()
        if n_cc > 1:
            # Exact direct-sum decomposition of a disconnected reversible
            # Markov chain: each connected component has zero transition
            # rate to all others and is inferred on its own support.
            del x, graph
            component = _canonical_order(cc, sites, count)[0][cc]
            paged = pages and index is None and _native.RowStore.mapped(array)
            separate = paged and len(owner) * np.dtype(np.uint32).itemsize > _native.RowStore.capacity
            with tempfile.TemporaryFile() if separate else nullcontext() as file:
                members = _ComponentRows(owner, component, n_cc, file)
                del owner
                return self._fit_components(array, index, members, component, paged, others)

        device = self._device_resolved_ == "cuda"
        table = _Table(array, index, device, pages, x, values, sites, owner, count, spread, graph, None)
        among = [(moved(told, there, frame), c) for there, told, _, c in others]
        reach = others[-1][2][others[-1][3]] * (others[-1][0][1] / frame[1]) ** 2 if others else None
        z, proposal, merges, tested = table.named(among, reach, len(count))
        links, volume = dense(graph.quotient(z))
        candidates = int(proposal.max()) + 1
        if self._is_megascale and z.max() > 0:
            row_count = self._ask(x.source, table.mapped, sites, graph, z, proposal, owner)
            rank, _, _ = _canonical_order(z, sites, row_count)
            held = np.bincount(rank[z], weights=places(row_count, count, spread))
            again = doubled(np.bincount(rank[z]), held, CAPACITY)
            if again.any():
                del graph, x, table
                # In canonical order, those with a table of their own first.
                rank = np.argsort(np.argsort(~again, kind="stable"))[rank].astype(np.int32)
                back = np.argsort(rank)
                return self._refine(array, index, pages, others, sites, owner, count, row_count, spread, rank[z], proposal, merges,
                                    tested, int(np.count_nonzero(again)), (links[np.ix_(back, back)], volume[back]))
        else:
            row_count = count
        del graph, x, table
        z, tree, mass, centres, scores = _hierarchy(z, sites, row_count, links, volume)
        self._report(n, candidates, tested, z, tree, mass, centres, scores)
        self.labels_ = z[owner]
        fine, joins, margins, centres = _fine_hierarchy_full(proposal, merges, sites, row_count)
        if fine is not None:
            self._candidate_labels_ref, self._candidate_joins, self._cand_margins_ = fine, joins, margins
            self._cand_centres_raw_ = self._raw(centres)
            self._candidate_labels = fine.astype(np.min_scalar_type(candidates - 1))[owner]
        return self

    def _refine(self, array, index, pages, others, sites, owner, count, row_count, spread, z, proposal, merges, tested, again, touch):
        """Fit the first ``again`` groups of a packed table on tables of their own; keep the others as they are.

        Packing spends one site on many rows, and what lies within a site cannot
        be told apart. Every group is judged among the others, as it was here.
        """
        groups = int(z.max()) + 1
        frame = self._origin_, self._scale_, self._mean_
        told = elsewhere(z, count, sites.load(), spread)
        among = (*others, (frame, told, _Blocks.told(told, *touch).level(np.arange(groups))))
        kept = [self._keep(np.flatnonzero(z == c), sites, count, row_count, proposal, merges) for c in range(again, groups)]
        paged = pages and index is None and _native.RowStore.mapped(array)
        separate = paged and len(owner) * np.dtype(np.uint32).itemsize > _native.RowStore.capacity
        del sites
        with tempfile.TemporaryFile() if separate else nullcontext() as file:
            members = _ComponentRows(owner, z, groups, file, again)
            del owner
            self._fit_components(array, index, members, z, paged, among, kept, touch)
        self.stats_["n_merges_tested"] += tested
        self.stats_["n_refined"] = again
        return self

    def _keep(self, own, sites, count, row_count, proposal, merges):
        """One group of this table as a model of its own, on the sites that it has here."""
        child = Fissure(device=self.device, n_threads=self.n_threads)
        child._device_resolved_ = self._device_resolved_
        child._origin_, child._scale_, child._mean_ = self._origin_, self._scale_, self._mean_
        child._sites, child._counts_ref = self._sites.select(own), count[own]
        child._rho_ref, child._tau2_ref, child._k_ref = self._rho_ref[own], self._tau2_ref[own], min(self._k_ref, len(own))
        rows, sites = row_count[own], sites.select(own)
        child._is_megascale = len(own) < rows.sum()
        z = np.zeros(len(own), np.int32)
        _, mass, centres = _canonical_order(z, sites, rows)
        fine, merges = within(own, proposal, merges)
        child._report(int(rows.sum()), int(fine.max()) + 1, 0, z, np.empty((0, 4)), mass, centres, np.empty(0))
        fine, joins, margins, centres = _fine_hierarchy_full(fine, merges, sites, rows)
        if fine is not None:
            child._candidate_labels_ref, child._candidate_joins, child._cand_margins_ = fine, joins, margins
            child._cand_centres_raw_ = child._raw(centres)
        return child

    def _ask(self, rows, mapped, sites, graph, z, proposal, owner):
        """Where a site stands for many rows, let each of them adopt the site that speaks for it; returns the rows of all."""
        moved = []
        for part in tiles(len(owner), rows.d) if mapped else (slice(0, len(owner)),):
            some = rows.select(np.arange(part.start, part.stop, dtype=np.uint32)) if mapped else rows
            before = owner[part].copy()
            graph.ballot(sites, some, self._rho_ref**2, self._tau2_ref, self._k_ref, z, owner[part])
            left = np.flatnonzero(before != owner[part])
            moved.append(((left + part.start).astype(np.uint32), before[left]))
            if mapped:
                _native.serial("fissure_retire", _native.Source(rows.raw[part]).ref)
        return keep_all(proposal, owner, *map(np.concatenate, zip(*moved)))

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

    def _fit_staged(self, array, rows, staged, first, others):
        shape = len(rows), array.shape[1]
        stride = array.itemsize * shape[1]
        offset = int(first) * stride
        if len(rows) * stride > _native.RowStore.capacity:
            packed = np.memmap(staged, dtype=array.dtype, mode="r", offset=offset, shape=shape)
        else:
            packed = np.empty(shape, dtype=array.dtype)
            _native.serial("fissure_unstage", staged.fileno(), offset, packed.nbytes, packed)
        self._fit(packed, None, others=others)
        self._reindex(packed, array, rows)

    def _fit_page(self, array, rows, others):
        """Rows are in increasing input order by construction of the partition."""
        d = array.shape[1]
        shape = (len(rows), d)
        size = array.itemsize * d
        width = max(1, _TILE // size)
        spill = size * len(rows) > _native.RowStore.capacity
        if spill and int(rows[-1]) - int(rows[0]) + 1 == len(rows):
            # An entire contiguous interval is already a stable file view.
            packed = array[int(rows[0]):int(rows[-1]) + 1]
            self._fit(packed, None, others=others)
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
            self._fit(packed, None, others=others)
            self._reindex(packed, array, rows)

    def _fit_components(self, array, index, members, component, paged, others, kept=(), touch=None):
        """Fit every component on its own rows and join the hierarchies.

        With ``touch``, the components are groups of one connected table that
        meet in the order of its contacts, and the last ones are ``kept``.
        """
        n, item = len(members.item), members.item
        n_cc = len(members.start) - 1 - len(kept)
        start = members.start[:n_cc + 1]
        children = [Fissure(device=self.device, n_threads=self.n_threads) for _ in range(n_cc)]

        def fit(c):
            rows = item[start[c]:start[c + 1]]
            children[c]._device_resolved_ = self._device_resolved_
            among = others if touch is None else (*others[:-1], (*others[-1], c))
            if staged is not None:
                children[c]._fit_staged(array, rows, staged, start[c], among)
            elif paged:
                children[c]._fit_page(array, rows, among)
            else:
                children[c]._fit(array, rows if index is None else index[rows], others=among)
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
            transpose = int(np.sum(tails - item[start[:-1]] + 1)) > 3 * int(start[-1])
        with tempfile.TemporaryFile() if transpose else nullcontext() as staged:
            if staged is not None:
                _native.call("fissure_stage", _native.Source(array).ref, start, item, n_cc, staged.fileno())
                if members.file is not None:
                    _native.retire_index(item)
            _fit_together(fit, need, room, self._device_resolved_ == "cuda")
        children += kept
        leaf_maps, tree, mass, centres_raw, scores, cand_maps, cand_joins, cand_margins, cand_raw = _compose_components(
            children, self._origin_, self._scale_, self._mean_, touch
        )
        candidates = sum(c.stats_["n_candidates"] for c in children)
        self._report(n, candidates, sum(c.stats_["n_merges_tested"] for c in children), component, tree, mass,
                     centres_raw, scores, components=n_cc if touch is None else None)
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

    def fit_graph(self, adjacency) -> "Fissure":
        """Cluster a precomputed sparse or dense non-negative adjacency/connectivities graph."""
        with _native.thread_scope(self.n_threads):
            labels, n_clusters, linkage, stats = fit_graph_with_fissure(
                Fissure, adjacency, device=self.device, n_threads=self.n_threads
            )
        self.labels_ = labels
        self.n_clusters_ = n_clusters
        self.linkage_ = linkage
        self.stats_ = stats
        self._graph_only = True
        self._sites = None
        self._digest = None
        self._labels_ref = None
        self._counts_ref = None
        self._rho_ref = None
        self._tau2_ref = None
        self._k_ref = 0
        self._origin_ = None
        self._mean_ = None
        self._pbx_ref = None
        self._part_cache = {}
        self._candidate_labels = None
        self._candidate_labels_ref = None
        self._candidate_joins = None
        self._children = None
        self._cc_labels_ref = None
        return self

    def save(self, path) -> Path:
        """Save this fitted model to a pickle-free `.npz` archive."""
        return save_model(self, path)

    @classmethod
    def load(cls, path, *, device: Optional[str] = None, n_threads: Optional[int] = None) -> "Fissure":
        """Load a fitted model saved with `Fissure.save()` without pickle."""
        return load_model(cls, path, device=device, n_threads=n_threads)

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

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_part_cache", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _intrinsic_dim(self, Xg):
        """Isometry- and zero-padding-invariant numerical subspace rank of cluster sites."""
        m, d = Xg.shape
        if m < 2 or d == 0:
            return 1.0
        Z = Xg - Xg.mean(axis=0, keepdims=True)
        G = (Z @ Z.T) if m <= d else (Z.T @ Z)
        ev = np.linalg.eigvalsh(G)
        top = float(ev[-1]) if len(ev) else 0.0
        if not (top > 0.0):
            return 1.0
        tol = top * float(np.finfo(np.float64).eps) * float(max(m, d))
        return float(max(1, int(np.sum(ev > tol))))

    def _partition_state(self, sites, target, width_out):
        """Stateless per-partition within-cluster local-shell scales + cached C++20 GroupedIndex.

        Never mutates self._rho_ref or self._tau2_ref; bounded to <= 2 entries and stripped by __getstate__.
        """
        cache = self.__dict__.get("_part_cache")
        if cache is None:
            cache = {}
            self._part_cache = cache
        key = (id(target), int(width_out), len(target))
        cached = cache.get(key)
        if cached is not None and cached[0] is target:
            return cached[1]
        X_ref = sites.load()
        n_ref = len(X_ref)
        order = np.argsort(target, kind="mergesort")
        counts = np.bincount(target, minlength=width_out)
        starts = np.zeros(width_out + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        rho_in = np.zeros(n_ref, dtype=np.float64)
        tau2_in = np.zeros(n_ref, dtype=np.float64)
        seff_in = np.zeros(n_ref, dtype=np.float64)
        c_g = np.zeros(width_out, dtype=np.float64)
        tiny = float(np.finfo(np.float64).eps)
        d1_other = None
        for g in range(width_out):
            idx_g = order[starts[g] : starts[g + 1]]
            m_g = len(idx_g)
            if m_g == 0:
                continue
            k_g = min(self._k_ref, m_g)
            Xg = np.ascontiguousarray(X_ref[idx_g], dtype=np.float64)
            d_eff = self._intrinsic_dim(Xg)
            cg = float((0.5 * (k_g + 1)) ** (2.0 / d_eff) - 1.0) if m_g > 1 else 1.0
            c_g[g] = cg
            if m_g >= 2:
                k_int = min(self._k_ref, m_g - 1)
                sub = _native.Source(Xg)
                _, d_self = query(sub, sub, k_int)
                rg_i, tg_i = shell(d_self)
                rho_in[idx_g] = rg_i
                tau2_in[idx_g] = tg_i
                seff_in[idx_g] = np.maximum(np.maximum(tg_i, cg * (rg_i * rg_i)), tiny)
            else:
                if d1_other is None:
                    if n_ref >= 2:
                        _, d2_all = query(sites, sites, 1)
                        d1_other = d2_all[:, 0]
                    else:
                        d1_other = np.ones(n_ref, dtype=np.float64)
                i0 = int(idx_g[0])
                r0 = float(d1_other[i0])
                rho_in[i0] = r0
                tau2_in[i0] = max(r0 * r0, tiny)
                seff_in[i0] = max(r0 * r0, tiny)
        ref_e = rho_in * rho_in + tau2_in
        labels_i32 = np.ascontiguousarray(target, dtype=np.int32)
        gidx = _native.GroupedIndex(sites, labels_i32, width_out, self._counts_ref, rho_in, seff_in, ref_e, c_g)
        out = {"sites": sites, "gidx": gidx}
        if len(cache) >= 2:
            keep = {k: v for k, v in cache.items() if v[0] is self._labels_ref}
            cache.clear()
            cache.update(keep)
        cache[key] = (target, out)
        return out

    def _vote(self, raw, labels_ref=None, n_classes=None, *, need_proba=True, need_novelty=True, state=None, exact_all=False):
        """Unified continuous within-cluster local-shell affinity & novelty via cached C++20 GroupedIndex."""
        if raw.shape[1] == 0:
            nov = np.zeros(len(raw), np.float64) if need_novelty else None
            return np.ones((len(raw), 1), np.float32), nov
        x = self._transform(raw)
        bound = math.sqrt(np.finfo(float).max / max(1, x.shape[1]) / max(1, self._k_ref))
        bound *= min(1.0, math.sqrt(self._tau2_ref.min()))
        if np.max(np.abs(x)) >= bound - 2.0:
            raise ValueError("X_new is outside the numerical range of this reference.")
        sites = state["sites"] if state is not None else self._sites.compact()
        points = _native.Source(raw if sites.origin is self._origin_ else x, None, sites.origin, sites.unit, sites.mean)
        n_q = len(x)
        if not self._k_ref:
            nov = query(sites, points, 1)[1][:, 0] if need_novelty else None
            return np.ones((n_q, 1), np.float32), nov
        target = self._labels_ref if labels_ref is None else labels_ref
        width_out = self.n_clusters_ if n_classes is None else n_classes
        ids_glob, dist_glob = query(sites, points, self._k_ref)
        rho, width = shell(dist_glob)

        if width_out <= 1 or n_q == 0:
            probs = np.ones((n_q, max(1, width_out)), dtype=np.float32)
            if not need_novelty:
                return probs, None
            dg2 = dist_glob * dist_glob
            ref_e = self._rho_ref[ids_glob] ** 2 + self._tau2_ref[ids_glob]
            return probs, np.sqrt(dg2.sum(axis=1) / ref_e.sum(axis=1))

        if state is None:
            state = self._partition_state(sites, target, width_out)

        return state["gidx"].vote(
            sites, points, self._k_ref, ids_glob, dist_glob, rho, width,
            need_proba=(2 if exact_all else int(bool(need_proba or need_novelty))), need_novelty=need_novelty,
        )

    def _leading(self, raw, share):
        """Votes from which the largest of each row can be read, given the shares of the groups.

        No cluster gets more than its whole group, and one of k clusters gets at
        least a k-th of it. Only groups that can hold the largest vote are asked.
        """
        probs, best = np.zeros((len(raw), self.n_clusters_), dtype=np.float64), np.zeros(len(raw))
        for ci, child in enumerate(self._children):
            best = np.maximum(best, share[:, ci] / child.n_clusters_)
            if child.n_clusters_ == 1:
                probs[:, self._cc_leaf_maps[ci][0]] = share[:, ci]
        first = share.argmax(axis=1)
        for likely in (True, False):  # a large vote early on spares the others
            for ci, child in enumerate(self._children):
                if child.n_clusters_ == 1:
                    continue
                own, dest = share[:, ci], self._cc_leaf_maps[ci]
                asked = np.flatnonzero(((first == ci) == likely) & (own > 0.0) & (own >= best * (1.0 - _CLOSE)))
                for rows, whole in ((asked[own[asked] == 1.0], True), (asked[own[asked] != 1.0], False)):
                    if len(rows):
                        vote = own[rows, None] * child._vote_raw(raw[rows], need_proba=not whole, need_novelty=False)[0]
                        probs[rows[:, None], dest[None, :]] = vote
                        best[rows] = np.maximum(best[rows], vote.max(axis=1))
        total = share.sum(axis=1, keepdims=True, dtype=np.float64)
        return (probs / np.where(total > 0.0, total, 1.0)).astype(np.float32)

    def _vote_raw(self, raw, *, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None, need_proba=True, need_novelty=True, state=None):
        """Evaluate unified within-cluster votes on a raw float64 tile, composing disconnected components."""
        if self._children is None:
            return self._vote(raw, labels_ref=labels_ref, n_classes=n_classes, need_proba=need_proba, need_novelty=need_novelty, state=state)
        use_fine = fine_map is not None
        all_single = (not use_fine) and all(
            child._children is None and child.n_clusters_ == 1 for child in self._children
        )
        leading = not (use_fine or all_single or need_proba or need_novelty)
        p_comp, _ = self._vote(
            raw,
            labels_ref=self._cc_labels_ref,
            n_classes=len(self._children),
            need_proba=(True if not all_single else (need_proba or need_novelty)),
            need_novelty=False,
        )
        if leading:
            return self._leading(raw, p_comp), None
        p_comp = np.where(p_comp < _FAINT, 0.0, p_comp)
        width_out = fine_n_classes if use_fine else self.n_clusters_
        probs = np.zeros((len(raw), width_out), dtype=np.float64)
        novelty = np.zeros(len(raw), dtype=np.float64) if need_novelty else None
        if all_single and not need_novelty:
            for ci, dest in enumerate(self._cc_leaf_maps):
                probs[:, dest[0]] += p_comp[:, ci]
            return probs.astype(np.float32), None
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
                            raw[active], labels_ref=child._candidate_labels_ref, n_classes=mc, need_novelty=need_novelty
                        )
                    else:
                        p_sub, nov_sub = child._vote_raw(raw[active], need_novelty=need_novelty)
                else:
                    mc = child.stats_["n_candidates"]
                    p_sub, nov_sub = child._vote_raw(
                        raw[active],
                        fine_map=np.arange(mc, dtype=np.int32),
                        fine_n_classes=mc,
                        need_novelty=need_novelty,
                    )
                dest = fine_map[self._cc_cand_maps[ci]]
                np.add.at(probs, (active[:, None], dest[None, :]), wc[active, None] * p_sub)
            else:
                dest = self._cc_leaf_maps[ci]
                if (not need_proba) and (not need_novelty):
                    pure_m = wc[active] == 1.0
                    if pure_m.all():
                        p_sub, nov_sub = child._vote_raw(raw[active], need_proba=False, need_novelty=False)
                        probs[active[:, None], dest[None, :]] += p_sub
                    else:
                        if pure_m.any():
                            ap = active[pure_m]
                            pp, _ = child._vote_raw(raw[ap], need_proba=False, need_novelty=False)
                            probs[ap[:, None], dest[None, :]] += pp
                        am = active[~pure_m]
                        pm, _ = child._vote_raw(raw[am], need_proba=True, need_novelty=False)
                        probs[am[:, None], dest[None, :]] += wc[am, None] * pm
                    nov_sub = None
                else:
                    p_sub, nov_sub = child._vote_raw(raw[active], need_proba=True, need_novelty=need_novelty)
                    probs[active[:, None], dest[None, :]] += wc[active, None] * p_sub
            if need_novelty:
                novelty[active] += wc[active] * nov_sub
        row_sum = probs.sum(axis=1, keepdims=True)
        probs /= np.where(row_sum > 0.0, row_sum, 1.0)
        return probs.astype(np.float32), novelty

    def _transfer(self, X_new, *, probabilities, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None, need_novelty=True):
        if getattr(self, "_graph_only", False):
            raise ValueError("predict()/predict_proba() is not available on a model fitted via fit_graph() without feature coordinates.")
        if self._sites is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        if is_pbx_source(X_new):
            X_new = load_pbx_matrix(X_new, pbx_ref=getattr(self, '_pbx_ref', None))
        array = rows_of(X_new)
        self._verify()
        d = self._sites.d
        if len(array.shape) != 2 or array.shape[1] != d:
            raise ValueError(f"X_new must have shape (Nq, {d}), got {array.shape}.")
        n = array.shape[0]
        width_out = fine_n_classes if fine_n_classes is not None else (self.n_clusters_ if n_classes is None else n_classes)
        if probabilities:
            pred = np.empty((n, width_out), dtype=np.float32)
            conf = None
        else:
            pred = np.empty(n, dtype=np.int32)
            conf = np.empty(n, dtype=np.float32)
        novelty = np.empty(n, dtype=np.float64) if need_novelty else None
        state = None
        if self._children is None and self._k_ref and width_out > 1 and n > 0:
            sites = self._sites.compact()
            target = self._labels_ref if labels_ref is None else labels_ref
            state = self._partition_state(sites, target, width_out)
        for slot in tiles(n, d + width_out + self._k_ref):
            raw = _read(array, slot)
            if not np.isfinite(raw).all():
                raise ValueError("X_new contains NaN or infinite values.")
            vote, nov = self._vote_raw(
                raw,
                labels_ref=labels_ref,
                n_classes=width_out,
                fine_map=fine_map,
                fine_n_classes=fine_n_classes,
                need_proba=(probabilities or need_novelty),
                need_novelty=need_novelty,
                state=state,
            )
            if need_novelty:
                novelty[slot] = nov
            if probabilities:
                pred[slot] = vote
            else:
                pred[slot] = vote.argmax(axis=1)
                conf[slot] = vote.max(axis=1)
        return pred, conf, novelty

    def _transfer_cut(self, X_new: np.ndarray, n_clusters: Optional[int], *, need_novelty: bool = True):
        """Labels, confidence, novelty and number of clusters at one level of the hierarchy."""
        with _native.thread_scope(self.n_threads):
            return self._transfer_level(X_new, n_clusters, need_novelty)

    def _transfer_level(self, X_new: np.ndarray, n_clusters: Optional[int], need_novelty: bool):
        if getattr(self, "_graph_only", False):
            raise ValueError("predict()/predict_proba() is not available on a model fitted via fit_graph() without feature coordinates.")
        if self._sites is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        if n_clusters is None:
            pred, conf, novelty = self._transfer(X_new, probabilities=False, need_novelty=need_novelty)
            return pred, conf, novelty, self.n_clusters_
        requested = _validate_n_clusters(n_clusters)
        if requested > self.n_clusters_ and self._candidate_joins is not None and len(self._candidate_joins):
            mapping = self._fine_to_cut_map(requested)
            n_cats = min(self.n_clusters_ + len(self._candidate_joins), requested)
            if self._children is not None:
                pred, conf, novelty = self._transfer(
                    X_new, probabilities=False, fine_map=mapping, fine_n_classes=n_cats, need_novelty=need_novelty
                )
                return pred, conf, novelty, n_cats
            ref_labels = mapping[self._candidate_labels_ref]
            pred, conf, novelty = self._transfer(
                X_new, probabilities=False, labels_ref=ref_labels, n_classes=n_cats, need_novelty=need_novelty
            )
            return pred, conf, novelty, n_cats
        pred, conf, novelty = self._transfer(X_new, probabilities=False, need_novelty=need_novelty)
        pred = self._leaf_to_coarse_map(requested)[pred]
        return pred, conf, novelty, min(self.n_clusters_, requested)

    def predict_proba(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return normalized leaf votes and relative distance, without refitting."""
        with _native.thread_scope(self.n_threads):
            probs, _, novelty = self._transfer(X_new, probabilities=True, need_novelty=True)
        return probs, novelty

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Transfer labels, optionally matching the IDs of ``cut(n_clusters)``."""
        return self._transfer_cut(X_new, n_clusters, need_novelty=False)[0]

def fissure(X: np.ndarray, device: str = "auto", n_threads: Optional[int] = None) -> np.ndarray:
    """Fit FISSURE and return flat cluster labels."""
    return Fissure(device=device, n_threads=n_threads).fit_predict(X)
