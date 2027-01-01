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
from ._knn import CAPACITY, query_knn, resolve_device
from . import _view
from pathlib import Path
from ._graph_embed import fit_graph_with_fissure
from ._io import load_model, save_model
from ._pbx import is_pbx_source, load_pbx_matrix, load_pbx_matrix_with_ref, rows_of
from ._parts import Part, assemble, doubled, elsewhere, keep_all, level, moved, name, names, places, tell_few_rows, within
from ._propose import contract, propose, refine
from ._stats import _Blocks, _SeenPy, coarsen
from ._support import Rows, _QR_TILE, _read, quadrature, tiles

# Votes are given in single precision.
_CLOSE = 8.0 * float(np.finfo(np.float32).eps)
# A smaller share of a row's vote is lost when it is rounded next to the others.
_FAINT = 0.5 * float(np.finfo(np.float32).eps)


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




def _py_ballot(w, sites, x, count, near, width, k, z, owner):
    """Exact pure-Python mirror of csrc/ballot.hpp: packed rows on mixed boundary sites adopt
    the nearest site carrying the winning vote-weighted label (leaving each row out of its own site)."""
    n_sites = len(sites)
    mixed = np.zeros(n_sites, dtype=bool)
    indptr, indices = w.indptr, w.indices
    for s in range(n_sites):
        if count[s] > 1:
            nbrs = indices[indptr[s]:indptr[s + 1]]
            if nbrs.size and np.any(z[nbrs] != z[s]):
                mixed[s] = True
    asks = np.flatnonzero(mixed[owner])
    if asks.size == 0:
        return
    eps = np.finfo(np.float64).eps
    k_q = min(n_sites, int(k) + 1)
    sites_f = np.asarray(sites, dtype=np.float64)
    s_norm2 = np.einsum("ij,ij->i", sites_f, sites_f)
    for start in range(0, len(asks), 4096):
        batch = asks[start:start + 4096]
        pts = np.asarray(x._normalized(batch), dtype=np.float64)
        d2_mat = np.maximum(0.0, np.einsum("ij,ij->i", pts, pts)[:, None] + s_norm2[None, :] - 2.0 * (pts @ sites_f.T))
        part_idx = np.argpartition(d2_mat, k_q - 1, axis=1)[:, :k_q] if k_q < n_sites else np.broadcast_to(np.arange(n_sites), (len(batch), n_sites))
        for r_pos, row_i in enumerate(batch):
            own = int(owner[row_i])
            ids = part_idx[r_pos]
            d2s = d2_mat[r_pos, ids].copy()
            own_mask = (ids == own)
            if np.any(own_mask):
                m_own = float(count[own])
                farther = m_own / (m_own - 1.0)
                d2s[own_mask] *= farther * farther
            ord_k = np.lexsort((ids, d2s))[:min(int(k), len(ids))]
            sq = d2s[ord_k]
            js = ids[ord_k]
            n_v = len(sq)
            first = sq[0]
            half = 0.5 * (sq[(n_v - 1) // 2] + sq[n_v // 2]) - first
            scale = max(half, eps * (first + eps))
            c_adj = count[js] - (js == own).astype(np.int64)
            lw = np.log(np.maximum(c_adj, 1.0)) - 0.5 * ((sq - first) / scale + np.maximum(0.0, sq - near[js]) / width[js])
            top = float(np.max(lw))
            wt = np.exp(lw - top) * np.where(sq > 0.0, first / np.where(sq > 0.0, sq, 1.0), 1.0)
            best_sum, best_site = -1.0, own
            seen_lbl = set()
            for t in range(n_v):
                lbl = int(z[js[t]])
                if lbl in seen_lbl:
                    continue
                seen_lbl.add(lbl)
                s_wt = float(wt[z[js] == lbl].sum())
                if s_wt > best_sum:
                    best_sum = s_wt
                    best_site = int(js[t])
            owner[row_i] = best_site


def _py_surroundings(w, place):
    """Exact pure-Python mirror of csrc/strides.hpp surroundings()."""
    w_csr = w.tocsr()
    n, d = place.shape
    mean = np.zeros((n, d), dtype=np.float64)
    mass = np.zeros(n, dtype=np.float64)
    noise = np.zeros(n, dtype=np.float64)
    ptr, col, val = w_csr.indptr, w_csr.indices, w_csr.data
    for i in range(n):
        a, b = ptr[i], ptr[i + 1]
        ci, wi = col[a:b], val[a:b]
        m = ci != i
        ci, wi = ci[m], wi[m]
        tot = float(wi.sum())
        mass[i] = tot
        if tot > 0.0:
            u = (wi @ place[ci]) / tot
            mean[i] = u
            diff = place[ci] - u
            sq = np.einsum("ij,ij->i", diff, diff)
            noise[i] = float(np.sum((wi / tot) ** 2 * sq))
    return mean, mass, noise


def _py_strides(w, place, mean, mass, label):
    """Exact pure-Python mirror of csrc/strides.hpp strides()."""
    w_csr = w.tocsr()
    w_csr.sort_indices()
    n = w_csr.shape[0]
    k = int(label.max()) + 1
    sums = np.zeros((4, k, k), dtype=np.float64)
    ptr, col, val = w_csr.indptr, w_csr.indices, w_csr.data
    for i in range(n):
        ai, bi = ptr[i], ptr[i + 1]
        ci, wi = col[ai:bi], val[ai:bi]
        for idx_p in range(len(ci)):
            j = int(ci[idx_p])
            if j <= i:
                continue
            wp = float(wi[idx_p])
            step = place[i] - place[j]
            turn = mean[i] - mean[j]
            middle = 0.5 * (mean[i] + mean[j])
            aj, bj = ptr[j], ptr[j + 1]
            cj, wj = col[aj:bj], val[aj:bj]
            sh = {}
            mi, mj = mass[i], mass[j]
            for l, wl in zip(ci, wi):
                l = int(l)
                if l != i:
                    sh[l] = sh.get(l, 0.0) + float(wl) / mi
            for l, wl in zip(cj, wj):
                l = int(l)
                if l != j:
                    sh[l] = sh.get(l, 0.0) - float(wl) / mj
            noise = 0.0
            aligned = 0.0
            for l, s_val in sh.items():
                if s_val == 0.0:
                    continue
                gap = place[l] - middle
                lean = float(gap @ step)
                s2 = s_val * s_val
                noise += s2 * float(gap @ gap)
                aligned += s2 * lean * lean
            sq = float(step @ step)
            lean_t = float(turn @ step)
            along = (lean_t * lean_t - aligned) / sq if sq > 0.0 else 0.0
            across = float(turn @ turn) - noise - along
            li, lj = int(label[i]), int(label[j])
            for a0, b0 in ((li, lj), (lj, li)):
                sums[0, a0, b0] += wp
                sums[1, a0, b0] += wp * along
                sums[2, a0, b0] += wp * across
                sums[3, a0, b0] += wp * sq
    return sums


def _py_leads(w, label, k=None):
    """Exact pure-Python mirror of csrc/strides.hpp leads()."""
    w_csr = w.tocsr()
    n = w_csr.shape[0]
    k = int(label.max()) + 1 if k is None else int(k)
    sums = np.zeros((2, k, k), dtype=np.float64)
    ptr, col, val = w_csr.indptr, w_csr.indices, w_csr.data
    shares = [{} for _ in range(n)]
    for i in range(n):
        a, b = ptr[i], ptr[i + 1]
        ci, wi = col[a:b], val[a:b]
        m = (ci != i) & (wi > 0.0)
        ci, wi = ci[m], wi[m]
        tot = float(wi.sum())
        if tot > 0.0:
            sh = shares[i]
            for l, wl in zip(label[ci], wi):
                li = int(l)
                sh[li] = sh.get(li, 0.0) + float(wl) / tot
    for i in range(n):
        a, b = ptr[i], ptr[i + 1]
        li = int(label[i])
        for p in range(a, b):
            j = int(col[p])
            lj = int(label[j])
            if j <= i or li == lj:
                continue
            wp = float(val[p])
            s = shares[i].get(lj, 0.0) + shares[j].get(li, 0.0)
            for a0, b0 in ((li, lj), (lj, li)):
                sums[0, a0, b0] += wp * s
                sums[1, a0, b0] += wp * s * s
    return sums


class _PyHalf:
    def __init__(self, w):
        self.w = w

    def surroundings(self, place):
        return _py_surroundings(self.w, place)


class _PyGroup(_view.Group):
    """Pure-Python mirror of _native/_core.py _Group."""

    matmul = staticmethod(np.matmul)
    eigh = staticmethod(np.linalg.eigh)

    def __init__(self, table, ids, rows):
        self.table, self.ids, self.rows = table, ids, rows
        self.owner = table.owner if ids is None else table.within(ids, rows)
        self.sites = table.sites if ids is None else table.sites[ids]
        self.weight = table.count if ids is None else table.count[ids]
        self.spread = None if table.spread is None else (table.spread if ids is None else table.spread[ids])
        self.w = table.w if ids is None else table.w[ids][:, ids].tocsr()
        self.half = None
        pts = self.sites.copy()
        sc = table.top[1] / table.x.unit
        if sc != 1.0:
            pts *= sc
        super().__init__(pts, self.weight, table.pieces)

    def walk(self, ids):
        sp = None if self.spread is None else self.spread[ids]
        w_h, _, _, _, _, st_h = graph(self.sites[ids], self.weight[ids], self.table.dev, max(1, min(self.rank, len(ids) - 1)), return_state=True, spread=sp)
        self.half = _PyHalf(w_h)
        return np.unique(propose(w_h, st_h), return_inverse=True)[1]

    def see(self, axes, shift):
        table, n = self.table, len(self.owner)
        d_in = axes.shape[0]
        raw_norm = np.empty((n, d_in), dtype=np.float64)
        for sl in tiles(n, d_in):
            raw_norm[sl] = table.x._normalized(sl if self.rows is None else self.rows[sl])
        rows = (raw_norm @ axes - shift[self.owner]).astype(np.float32)
        x = Rows(rows)
        sites, owner, count, spread = quadrature(x, table.dev, return_spread=True)
        if len(sites) <= 1:
            label = np.zeros(1, dtype=np.int32)
        else:
            ev = x.span()
            wv, en, vr, _, cl, st = graph(sites, count, table.dev, len(ev), return_state=True, spread=spread)
            coarse = propose(wv, st)
            proposal = refine(wv, coarse)
            seen_ = _SeenPy(rows, proposal[owner])
            seen_.square /= x.unit ** 2
            seen_.sum /= x.unit
            if spread is not None:
                seen_.square -= np.bincount(proposal, weights=np.asarray(count) * spread, minlength=len(seen_.square))
            with table.open(self.ids, self.rows, own=False) as full:
                label = coarsen(full.x, len(full.values), owner, coarse, proposal, wv, en, vr, cl, spread, None, seen_, sites=sites)[0]
        votes = np.zeros((len(shift), int(label.max()) + 1), dtype=np.int64)
        for sl in tiles(n, 1):
            at = self.owner[sl].astype(np.int64) * votes.shape[1] + label[owner[sl]]
            votes += np.bincount(at, minlength=votes.size).reshape(votes.shape)
        return votes.argmax(axis=1)

    def around(self, place):
        return _py_surroundings(self.w, place)

    def contacts(self):
        wc = self.w.tocsr()
        return wc.data, wc.indices, wc.indptr

    def strides(self, place, mean, mass, part):
        return _py_strides(self.w, place, mean, mass, part)

    def leads(self, part, k=None):
        return _py_leads(self.w, part, k)


class _PyTable(_view.Table):
    """Pure-Python mirror of _native/_core.py _Table."""

    def __init__(self, x, values, sites, owner, count, spread, w, energy, variation, clock, state, dev, top=None, graph_spread=None):
        self.x, self.values, self.sites, self.owner, self.count, self.spread = x, values, sites, owner, count, spread
        self.graph_spread = spread if graph_spread is None else graph_spread
        self.w, self.energy, self.variation, self.clock, self.state, self.dev = w, energy, variation, clock, state, dev
        self.frame, self.square = (x.origin, x.unit, x.mean), float(values.sum())
        self.top = self.frame if top is None else top

    def merge(self, part=None, passage=None):
        if self.w is None or len(self.count) <= 1:
            z = np.zeros(len(self.count), dtype=np.int32)
            return z, z, z, 0, [], np.zeros(len(self.count))
        coarse = propose(self.w, self.state) if part is None else np.ascontiguousarray(part, dtype=np.int32)
        proposal = refine(self.w, coarse) if part is None else coarse
        pts = self.sites
        sc = self.top[1] / self.x.unit
        if sc != 1.0:
            pts = pts * sc
        z, tested, merges, reach = coarsen(
            self.x, len(self.values), self.owner, coarse, proposal,
            self.w, self.energy, self.variation, self.clock, self.graph_spread, passage, None, sites=pts,
        )
        return coarse, proposal, z, tested, merges, reach

    def touching(self, label):
        tc = contract(self.w, label).tocsr()
        return tc.indptr, tc.indices

    def fallen(self):
        if self.w is None or len(self.count) <= 1:
            return np.zeros(len(self.count), dtype=np.int32)
        return sparse.csgraph.connected_components(self.w, directed=False)[1].astype(np.int32)

    def view(self, ids, rows):
        return _PyGroup(self, ids, rows)

    def within(self, ids, rows):
        return np.searchsorted(ids, self.owner[rows]).astype(self.owner.dtype)

    def where(self, ids):
        return self.sites if ids is None else self.sites[ids]

    def split(self, label, ids, rows):
        owner = self.owner if ids is None else self.within(ids, rows)
        k = int(label.max()) + 1
        home_of = label[owner]
        out = []
        for g in range(k):
            s_g = np.flatnonzero(label == g)
            r_g = np.flatnonzero(home_of == g)
            if ids is not None:
                s_g, r_g = ids[s_g], rows[r_g]
            out.append((s_g, r_g))
        return out

    def open(self, ids, rows, own):
        from contextlib import nullcontext
        if ids is None:
            return nullcontext(self)
        own_x = Rows(self.x.raw[rows])
        local = self.within(ids, rows)
        values = own_x.span()
        sites = self.sites[ids]
        count = self.count[ids]
        spread = None if self.spread is None else self.spread[ids]
        if len(ids) <= 1:
            w = energy = variation = clock = state = None
            g_spread = spread
        elif own:
            w, energy, variation, _, clock, state = graph(sites, count, self.dev, len(values), return_state=True, spread=spread)
            scale = self.top[1] / own_x.unit
            energy = energy / (scale ** 2)
            variation = variation / scale
            g_spread = None if spread is None else spread * (scale ** 2)
        else:
            length = self.x.unit / own_x.unit
            w, energy, variation = [m[ids][:, ids].tocsr() for m in (self.w, self.energy / (length ** 2), self.variation / length)]
            for m in (w, energy, variation):
                m.sort_indices()
            clock = self.clock
            state = np.unique(self.state[ids], return_inverse=True)[1]
            g_spread = None if self.graph_spread is None else self.graph_spread[ids] * (length ** 2)
        return nullcontext(_PyTable(own_x, values, sites, local, count, spread, w, energy, variation, clock, state, self.dev, self.top, g_spread))


def _infer(x, dimension, owner, graph):
    """Proposals, groups, pairs tested and merges of one connected table."""
    *walk, state, spread = graph
    coarse = propose(walk[0], state)
    proposal = refine(walk[0], coarse)
    z, tested, merges, reach = coarsen(x, dimension, owner, coarse, proposal, *walk, spread)
    if z.max() > 0:
        parts, more = _settle(x, owner, graph, z)
        touching = contract(walk[0], name(parts, len(z))).tocsr()
        into, joins = level(parts, touching.indptr, touching.indices, reach)
        z, proposal, merges = assemble(parts, into, joins, len(z))
        tested += more
    return proposal, z, tested, merges


def _settle(x, owner, graph, z):
    """Take every group for the whole table until nothing splits any more.

    A group found among many others is judged on the scale of all of them.
    What holds for a table has to hold for each of its groups, on its own
    rows and its own contacts. Returns the parts and the pairs tested.
    """
    w, energy, variation, clock, state, spread = graph
    home_of = z[owner]
    todo = [(np.flatnonzero(z == g), g, np.flatnonzero(home_of == g)) for g in reversed(range(int(z.max()) + 1))]
    parts, tested = [], 0
    while todo:
        sites, home, rows = todo.pop()
        own = Rows(x.raw[rows])
        local = np.searchsorted(sites, owner[rows]).astype(owner.dtype)
        values = own.span()
        proposal = label = np.zeros(len(sites), dtype=np.int32)
        merges = []
        if len(sites) > 1:
            length = x.unit / own.unit
            among = [m[sites][:, sites].tocsr() for m in (w, energy / length**2, variation / length)]
            for m in among:
                m.sort_indices()
            states = np.unique(state[sites], return_inverse=True)[1]
            within = None if spread is None else spread[sites] * length**2
            coarse = propose(among[0], states)
            proposal = refine(among[0], coarse)
            label, pairs, merges, _ = coarsen(own, len(values), local, coarse, proposal, *among, clock, within)
            tested += pairs
        groups = int(label.max()) + 1
        if groups > 1:
            found = label[local]
            todo += [(sites[label == g], home, rows[found == g]) for g in reversed(range(groups))]
            continue
        n, scale = len(rows), own.unit / x.unit
        centre = (own.mean * own.unit + (own.origin - x.origin)) / x.unit - x.mean
        error = scale * scale * float(values.sum()) / (n * (n - 1.0)) if n > 1 else 0.0
        parts.append(Part(sites, home, n, centre, error, proposal, merges))
    return parts, tested


def _compose_components(children, origin, unit, mean, touch=None):
    """Compose fits of separate groups of rows into one canonical hierarchy and fine forest.

    Within-group contact merges precede all others and follow the exact global
    normalized-contact order via a topological min-heap. Disconnected
    components then meet by Ward. Groups of one connected table first become
    whole and then meet in the order of their own contacts, which ``touch``
    gives as the contacts of the sites and the group of every site.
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
            pairs, increase = _ward(mass, centres)
            for i, j in pairs[np.argsort(increase, kind="stable")]:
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

        if len(sites) < len(owner):
            return None
        table_w = _PyTable(x, eigenvalues, sites, owner, count, spread, w, energy, variation, clock, state, "cpu")
        families_w, comparisons = table_w.leaves()
        z, z_cand, merges = assemble(*names(families_w), len(sites))
        candidates = int(z_cand.max()) + 1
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


def _keep(device, dev, own, sites, count, rows, state, frame, proposal, merges):
    """One group of a packed table as a model of its own, on the sites that it has there."""
    rho, tau, width = state
    origin, unit, mean = frame
    sites, rows = sites[own], rows[own]
    z = np.zeros(len(own), np.int32)
    _, mass, centres = _canonical_order(z, sites, rows)
    fine, merges = within(own, proposal, merges)
    fine_ref, joins, margins, fine_centres = _fine_hierarchy_full(fine, merges, sites, rows)
    centres = (centres + mean) * unit + origin
    fine_centres = centres if fine_centres is None else (fine_centres + mean) * unit + origin
    site_res = z, np.empty((0, 4)), mass, centres, np.empty(0), fine_ref, joins, margins, fine_centres, 0, int(fine.max()) + 1
    return _assemble_child_from_sites(device, dev, int(rows.sum()), sites, count[own], rho[own], tau[own], min(width, len(own)), *frame, site_res)


class Fissure:
    """Infer connected populations and a hierarchy without a resolution knob.

    ``device`` may be ``"cpu"``, ``"cuda"`` or ``"auto"``. CUDA accelerates
    Euclidean neighbour searches; the graph and its decisions are shared.
    All observations participate in fitting. Beyond the packed graph capacity
    (65,536 sites) the graph is a deterministic Voronoi approximation.
    Disconnected components of the reversible contact graph are independent
    Markov chains and are inferred on their own empirical supports.
    """

    def __init__(self, device: str = "auto", n_threads: Optional[int] = None) -> None:
        self.device = device
        if n_threads is not None:
            if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
                raise ValueError(f"n_threads must be a positive integer or None, got {n_threads!r}.")
            n_threads = int(n_threads)
        self.n_threads = n_threads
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
        self._pbx_ref = None
        self._graph_only = False

    def fit(self, X: np.ndarray) -> "Fissure":
        """Fit on a finite, non-empty observations-by-features matrix."""
        self._fit_impl(X, _allow_parallel=True)
        self._graph_only = False
        if not getattr(self, "_from_graph", False):
            tell_few_rows(self)
        return self

    def _fit_impl(self, X: np.ndarray, *, _allow_parallel: bool = True, _others=()) -> "Fissure":
        pbx_ref = None
        if is_pbx_source(X):
            X, pbx_ref = load_pbx_matrix_with_ref(X)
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
            self._pbx_ref = pbx_ref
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
            rho, tau = shell(dist)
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

                children, child_owners = self._fit_components(array, child_idx, dev, _allow_parallel, _others)
                self._compose(children, child_owners, child_idx, cc_canon, sites, owner, count, (rho, tau, width), (origin, unit, mean), dev)
                self.stats_["n_components"] = n_cc
                self._pbx_ref = pbx_ref
                return self

            table = _PyTable(x, eigenvalues, sites, owner, count, spread, w, energy, variation, clock, state, dev)
            frame = origin, unit, mean
            among = [(moved(told, there, frame), c) for there, told, _, c in _others]
            reach = _others[-1][2][_others[-1][3]] * (_others[-1][0][1] / unit) ** 2 if _others else None
            z, z_cand, merges, comparisons = table.named(among, reach, len(sites))
            candidates = int(z_cand.max()) + 1
            if len(sites) < n_obs and z.max() > 0:
                before, owner = owner, owner.copy()
                _py_ballot(w, sites, x, count, rho ** 2, tau, width, z, owner)
                left = np.flatnonzero(before != owner)
                row_count = keep_all(z_cand, owner, left, before[left])
                rank, _, _ = _canonical_order(z, sites, row_count)
                held = np.bincount(rank[z], weights=places(row_count, count, spread))
                again = doubled(np.bincount(rank[z]), held, CAPACITY)
                if again.any():
                    # In canonical order, those with a table of their own first.
                    rank = np.argsort(np.argsort(~again, kind="stable"))[rank].astype(np.int32)
                    z, fitted = rank[z], int(np.count_nonzero(again))
                    group = z[owner]
                    child_idx = np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group, minlength=len(again)))[:-1])
                    told = elsewhere(z, count, sites, spread)
                    told = frame, told, _Blocks.told(told, contract(w, z)).level(np.arange(len(again)))
                    state = rho, tau, width
                    kept = [_keep(self.device, dev, np.flatnonzero(z == c), sites, count, row_count, state, frame, z_cand, merges)
                            for c in range(fitted, len(again))]
                    del energy, variation, dist, x, table
                    children = [Fissure(device=self.device)._fit_impl(array[rows], _allow_parallel=False, _others=(*_others, (*told, c)))
                                for c, rows in enumerate(child_idx[:fitted])]
                    # The rows of the others speak through their sites, numbered in their group.
                    place = np.empty(len(z), np.int64)
                    for c in range(fitted, len(again)):
                        own = np.flatnonzero(z == c)
                        place[own] = np.arange(len(own))
                    owners = [None] * fitted + [place[owner[rows]] for rows in child_idx[fitted:]]
                    self._compose(children + kept, owners, child_idx, z, sites, owner, count, state, frame, dev, (w, z))
                    self.stats_["n_merges_tested"] += comparisons
                    self.stats_["n_refined"] = fitted
                    self._pbx_ref = pbx_ref
                    return self
            else:
                row_count = count
            z, tree, leaf_mass, leaf_centres_norm, join_scores = _hierarchy(w, z, sites, row_count)
            cand_ref, cand_joins, cand_margins, cand_centres_norm = _fine_hierarchy_full(z_cand, merges, sites, row_count)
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
        self._pbx_ref = pbx_ref
        return self

    def _compose(self, children, child_owners, child_idx, group, sites, owner, count, state, frame, dev, touch=None):
        """Adopt the fits of the groups of all rows as one model."""
        n_obs = len(owner)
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
        ) = _compose_components(children, *frame, touch)
        labels = np.empty(n_obs, dtype=np.int32)
        candidates = sum(c.stats_["n_candidates"] for c in children)
        fine = np.empty(n_obs, dtype=np.min_scalar_type(candidates - 1)) if cand_joins is not None else None
        for child, idx, own, leaf, cand in zip(children, child_idx, child_owners, leaf_maps, cand_maps or leaf_maps):
            # What a child says of its sites, or of its rows.
            told, small = child._labels_ref if own is not None else child.labels_, child._candidate_labels_ref if own is not None else child._candidate_labels
            small = told if small is None else small
            labels[idx] = leaf[told] if own is None else leaf[told][own]
            if fine is not None:
                fine[idx] = cand[small] if own is None else cand[small][own]
            # Drop redundant O(N) observation arrays on child sub-models.
            child.labels_ = child._candidate_labels = None
        fine_ref = None
        if fine is not None:
            fine_ref = np.full(len(sites), candidates, dtype=np.int32)
            for slot in tiles(n_obs, 1):
                np.minimum.at(fine_ref, owner[slot], fine[slot])
        self.labels_, self._candidate_labels = labels, fine
        self.n_clusters_, self.linkage_ = len(leaf_mass), tree
        self.stats_ = {
            "K": self.n_clusters_,
            "n_observations": n_obs,
            "n_graph_sites": len(sites),
            "n_candidates": candidates,
            "n_merges_tested": sum(c.stats_["n_merges_tested"] for c in children),
            "n_certified_splits": self.n_clusters_ - 1,
        }
        self._origin_, self._scale_, self._mean_ = frame
        self._device_resolved_ = dev
        self._is_megascale = len(sites) < n_obs or any(c._is_megascale for c in children)
        self._X_ref, self._counts_ref = sites, count
        self._labels_ref = self._cc_labels_ref = group
        self._candidate_labels_ref, self._candidate_joins, self._cand_margins_ = fine_ref, cand_joins, cand_margins
        self._rho_ref, self._tau2_ref, self._k_ref = state
        self._children, self._cc_leaf_maps, self._cc_cand_maps = children, leaf_maps, cand_maps
        self._leaf_mass_, self._leaf_centres_raw_ = leaf_mass, leaf_centres_raw
        self._cand_centres_raw_, self._join_scores_ = cand_centres_raw, join_scores

    def _fit_components(self, array, child_idx, dev: str, allow_parallel: bool, others=()):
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

        use_pool = allow_parallel and not others and workers > 1 and parallel_work >= CAPACITY // 16
        if not use_pool or not _POOL_LOCK.acquire(blocking=False):
            for c, idx in enumerate(child_idx):
                children[c] = Fissure(device=self.device)._fit_impl(
                    array[idx], _allow_parallel=False, _others=others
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
                    rho_c, tau_c = shell(frozen_knn)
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

    def fit_graph(self, adjacency) -> "Fissure":
        """Cluster a precomputed sparse or dense non-negative adjacency/connectivities graph."""
        labels, n_clusters, linkage, stats = fit_graph_with_fissure(
            Fissure, adjacency, device=self.device, n_threads=self.n_threads
        )
        self.labels_ = labels
        self.n_clusters_ = n_clusters
        self.linkage_ = linkage
        self.stats_ = stats
        self._graph_only = True
        self._X_ref = None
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
        """Save this fitted model to a pickle-free .npz archive."""
        return save_model(self, path)

    @classmethod
    def load(cls, path, *, device: Optional[str] = None, n_threads: Optional[int] = None) -> "Fissure":
        """Reload a fitted model saved with Fissure.save() without pickle."""
        return load_model(cls, path, device=device, n_threads=n_threads)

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

    def _subball_cover(self, Xg):
        """Exact deterministic multi-ball cover of cluster sites (zero approximation; tightens triangle-inequality d_min)."""
        m = len(Xg)
        if m <= 1:
            return Xg[:1].copy(), np.zeros(1, dtype=np.float64)
        # At most 8 farthest-point seeds (deterministic from point farthest from cluster mean);
        # every site attaches to its nearest seed and each sub-ball gets its exact max radius.
        b_max = min(8, max(1, m // 16))
        if b_max == 1:
            mu = Xg.mean(axis=0, keepdims=True)
            rad = float(np.sqrt(np.max(np.einsum("ij,ij->i", Xg - mu, Xg - mu))))
            return mu, np.array([rad], dtype=np.float64)
        mu0 = Xg.mean(axis=0)
        d0 = np.einsum("ij,ij->i", Xg - mu0[None, :], Xg - mu0[None, :])
        seeds = [int(np.argmax(d0))]
        min_d2 = np.einsum("ij,ij->i", Xg - Xg[seeds[0]][None, :], Xg - Xg[seeds[0]][None, :])
        owner = np.zeros(m, dtype=np.int32)
        for b in range(1, b_max):
            nxt = int(np.argmax(min_d2))
            if not (min_d2[nxt] > 0.0):
                break
            seeds.append(nxt)
            dn = np.einsum("ij,ij->i", Xg - Xg[nxt][None, :], Xg - Xg[nxt][None, :])
            closer = dn < min_d2
            owner[closer] = b
            min_d2[closer] = dn[closer]
        nb = len(seeds)
        centers = np.empty((nb, Xg.shape[1]), dtype=np.float64)
        rads = np.zeros(nb, dtype=np.float64)
        for b in range(nb):
            sub = Xg[owner == b]
            c = sub.mean(axis=0)
            centers[b] = c
            dif = sub - c[None, :]
            rads[b] = float(np.sqrt(np.max(np.einsum("ij,ij->i", dif, dif))))
        return centers, rads

    def _partition_state(self, target, width_out):
        """Stateless per-partition within-cluster local-shell scales & exact triangle-inequality envelopes."""
        cache = self.__dict__.get("_part_cache")
        if cache is None:
            cache = {}
            self._part_cache = cache
        key = (id(target), int(width_out), len(target))
        cached = cache.get(key)
        if cached is not None and cached[0] is target:
            return cached[1]
        X_ref = self._X_ref
        n_ref = len(X_ref)
        order = np.argsort(target, kind="mergesort")
        counts = np.bincount(target, minlength=width_out)
        starts = np.empty(width_out + 1, dtype=np.int64)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        idx_by_g = [order[starts[g]:starts[g + 1]] for g in range(width_out)]
        dim_x = X_ref.shape[1]

        rho_in = np.zeros(n_ref, dtype=np.float64)
        tau2_in = np.zeros(n_ref, dtype=np.float64)
        seff_in = np.zeros(n_ref, dtype=np.float64)
        ball_c = []
        ball_r = []
        ball_g = []
        c_g = np.ones(width_out, dtype=np.float64)
        k_by_g = np.zeros(width_out, dtype=np.int32)
        cmax_g = np.zeros(width_out, dtype=np.float64)
        rmax_g = np.zeros(width_out, dtype=np.float64)
        smax_g = np.zeros(width_out, dtype=np.float64)
        pop_mask = np.zeros(width_out, dtype=bool)
        sub_arrays = {}

        tiny = float(np.finfo(np.float64).eps)
        d1_other = None

        for g in range(width_out):
            idx_g = idx_by_g[g]
            m_g = len(idx_g)
            if m_g == 0:
                continue
            pop_mask[g] = True
            k_g = min(self._k_ref, m_g)
            k_by_g[g] = k_g
            Xg = np.ascontiguousarray(X_ref[idx_g], dtype=np.float64)
            sub_arrays[g] = Xg
            bc, br = self._subball_cover(Xg)
            ball_c.append(bc)
            ball_r.append(br)
            ball_g.append(np.full(len(br), g, dtype=np.int32))
            d_eff = self._intrinsic_dim(Xg)
            cg = float((0.5 * (k_g + 1)) ** (2.0 / d_eff) - 1.0) if m_g > 1 else 1.0
            c_g[g] = cg
            cmax_g[g] = float(np.max(self._counts_ref[idx_g]))

            if m_g >= 2:
                k_int = min(self._k_ref, m_g - 1)
                _, d_self = query_knn(Xg, Xg, k_int + 1, self._device_resolved_)
                rg_i, tg_i = shell(d_self[:, 1:])
                rho_in[idx_g] = rg_i
                tau2_in[idx_g] = tg_i
                se_i = np.maximum(tg_i, cg * (rg_i * rg_i))
                se_i = np.maximum(se_i, tiny)
                seff_in[idx_g] = se_i
            else:
                if d1_other is None:
                    if n_ref >= 2:
                        _, d2_all = query_knn(X_ref, X_ref, 2, self._device_resolved_)
                        d1_other = d2_all[:, 1]
                    else:
                        d1_other = np.ones(n_ref, dtype=np.float64)
                i0 = int(idx_g[0])
                r0 = float(d1_other[i0])
                rho_in[i0] = r0
                tau2_in[i0] = max(r0 * r0, tiny)
                seff_in[i0] = max(r0 * r0, tiny)
            rmax_g[g] = float(np.max(rho_in[idx_g]))
            smax_g[g] = float(np.max(seff_in[idx_g]))

        ref_e = rho_in * rho_in + tau2_in
        bc_all = np.vstack(ball_c) if ball_c else np.zeros((0, dim_x), dtype=np.float64)
        br_all = np.concatenate(ball_r) if ball_r else np.zeros(0, dtype=np.float64)
        bg_all = np.concatenate(ball_g) if ball_g else np.zeros(0, dtype=np.int32)
        bn2_all = np.einsum("ij,ij->i", bc_all, bc_all)[None, :]
        out = {
            "idx_by_g": idx_by_g,
            "sub_arrays": sub_arrays,
            "rho_in": rho_in,
            "tau2_in": tau2_in,
            "seff_in": seff_in,
            "ref_e": ref_e,
            "bc_all": bc_all,
            "bn2_all": bn2_all,
            "br_all": br_all,
            "bg_all": bg_all,
            "c_g": c_g,
            "k_by_g": k_by_g,
            "cmax_g": cmax_g,
            "rmax_g": rmax_g,
            "smax_g": smax_g,
            "pop_mask": pop_mask,
        }
        if len(cache) >= 2:
            keep = {k: v for k, v in cache.items() if v[0] is self._labels_ref}
            cache.clear()
            cache.update(keep)
        cache[key] = (target, out)
        return out

    def _vote(self, x, labels_ref=None, n_classes=None, *, need_novelty=True, state=None, exact_all=False):
        """Unified continuous within-cluster local-shell affinity & novelty with exact branch-and-bound."""
        if x.shape[1] == 0:
            nov = np.zeros(len(x), np.float64) if need_novelty else None
            return np.ones((len(x), 1), np.float32), nov
        bound = math.sqrt(np.finfo(float).max / max(1, x.shape[1]) / max(1, self._k_ref))
        bound *= min(1.0, math.sqrt(self._tau2_ref.min()))
        if np.max(np.abs(x)) >= bound - np.max(np.abs(self._X_ref)):
            raise ValueError("X_new is outside the numerical range of this reference.")
        n_q = len(x)
        if not self._k_ref:
            nov = np.linalg.norm(x - self._X_ref[0], axis=1) if need_novelty else None
            return np.ones((n_q, 1), np.float32), nov
        target = self._labels_ref if labels_ref is None else labels_ref
        width_out = self.n_clusters_ if n_classes is None else n_classes
        ids_glob, dist_glob = query_knn(self._X_ref, x, self._k_ref, self._device_resolved_)
        rho, width = shell(dist_glob)
        rho2 = rho * rho

        if width_out <= 1 or n_q == 0:
            probs = np.ones((n_q, max(1, width_out)), dtype=np.float32)
            if not need_novelty:
                return probs, None
            dg2 = dist_glob * dist_glob
            ref_e = self._rho_ref[ids_glob] ** 2 + self._tau2_ref[ids_glob]
            return probs, np.sqrt(dg2.sum(axis=1) / ref_e.sum(axis=1))

        if state is None:
            state = self._partition_state(target, width_out)

        rho_in = state["rho_in"]
        seff_in = state["seff_in"]
        ref_e = state["ref_e"]
        idx_by_g = state["idx_by_g"]
        sub_arrays = state["sub_arrays"]
        c_g = state["c_g"]
        k_by_g = state["k_by_g"]
        pop_mask = state["pop_mask"]
        tiny = float(np.finfo(np.float64).eps)

        def _eval_group_rows(g, rows, g_ids, g_dist):
            d2 = g_dist * g_dist
            r_q = rho[rows]
            r_q2 = rho2[rows]
            w_eff = np.maximum(np.maximum(width[rows], c_g[g] * r_q2), tiny)
            f2 = rho_in[g_ids] ** 2
            s2 = seff_in[g_ids]
            sc = np.log(self._counts_ref[g_ids]) - 0.5 * (
                (d2 - r_q2[:, None]) / w_eff[:, None] + np.maximum(0.0, d2 - f2) / s2
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                log_r2 = np.where(
                    g_dist > 0.0,
                    np.where(r_q[:, None] > 0.0, 2.0 * np.log(r_q[:, None] / g_dist), -np.inf),
                    0.0,
                )
            lw = sc + log_r2
            m_lw = lw.max(axis=1)
            fin = np.isfinite(m_lw)
            log_wg = np.full(len(rows), -np.inf, dtype=np.float64)
            if np.any(fin):
                log_wg[fin] = m_lw[fin] + np.log(np.exp(lw[fin] - m_lw[fin, None]).sum(axis=1))
            nu_g = np.sqrt(d2.sum(axis=1) / ref_e[g_ids].sum(axis=1)) if need_novelty else None
            return log_wg, nu_g

        q_norm2 = np.einsum("ij,ij->i", x, x)[:, None]
        bc_all = state["bc_all"]
        d_min = np.full((n_q, width_out), np.inf, dtype=np.float64)
        if len(bc_all):
            b_d = np.sqrt(np.maximum(0.0, q_norm2 + state["bn2_all"] - 2.0 * (x @ bc_all.T)))
            b_lb = np.maximum(0.0, b_d - state["br_all"][None, :])
            np.minimum.at(d_min, (slice(None), state["bg_all"]), b_lb)
        d_min2 = d_min * d_min
        w_eff_all = np.maximum(np.maximum(width[:, None], rho2[:, None] * c_g[None, :]), tiny)
        loc_min = np.maximum(0.0, d_min2 - rho2[:, None]) / w_eff_all
        ref_min = np.maximum(0.0, d_min2 - (state["rmax_g"][None, :] ** 2)) / np.maximum(state["smax_g"][None, :], tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_r2_max = np.where(
                d_min > rho[:, None],
                np.where(rho[:, None] > 0.0, 2.0 * np.log(rho[:, None] / d_min), -np.inf),
                0.0,
            )
            log_kc = np.where(pop_mask, np.log(np.maximum(1.0, k_by_g * state["cmax_g"])), -np.inf)
        U = log_kc[None, :] - 0.5 * (loc_min + ref_min) + log_r2_max
        U[:, ~pop_mask] = -np.inf

        log_W = np.full((n_q, width_out), -np.inf, dtype=np.float64)
        nu_mat = np.zeros((n_q, width_out), dtype=np.float64) if need_novelty else None
        L_star = np.full(n_q, -np.inf, dtype=np.float64)
        done = np.zeros((n_q, width_out), dtype=bool)
        t_glob = target[ids_glob]

        for g in range(width_out):
            if not pop_mask[g]:
                continue
            if k_by_g[g] == self._k_ref:
                pure_r = np.flatnonzero((t_glob == g).all(axis=1))
                if len(pure_r):
                    lw_p, nu_p = _eval_group_rows(g, pure_r, ids_glob[pure_r], dist_glob[pure_r])
                    log_W[pure_r, g] = lw_p
                    if need_novelty:
                        nu_mat[pure_r, g] = nu_p
                    done[pure_r, g] = True
                    np.maximum.at(L_star, pure_r, lw_p)

        # Harvest exact subset lower bound on L_star from every site already fetched in ids_glob
        d2_gl = dist_glob * dist_glob
        f2_gl = rho_in[ids_glob] ** 2
        s2_gl = seff_in[ids_glob]
        w_gl = np.maximum(np.maximum(width[:, None], rho2[:, None] * c_g[t_glob]), tiny)
        sc_gl = np.log(self._counts_ref[ids_glob]) - 0.5 * ((d2_gl - rho2[:, None]) / w_gl + np.maximum(0.0, d2_gl - f2_gl) / s2_gl)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr_gl = np.where(dist_glob > 0.0, np.where(rho[:, None] > 0.0, 2.0 * np.log(rho[:, None] / dist_glob), -np.inf), 0.0)
        L_star = np.maximum(L_star, (sc_gl + lr_gl).max(axis=1))
        g0 = t_glob[:, 0]
        for g in np.unique(g0):
            r_need = np.flatnonzero((g0 == g) & (~done[:, g]))
            if not len(r_need):
                continue
            idx_g = idx_by_g[g]
            li, ld = query_knn(sub_arrays[g], x[r_need], int(k_by_g[g]), self._device_resolved_)
            lw_g, nu_g = _eval_group_rows(g, r_need, idx_g[li], ld)
            log_W[r_need, g] = lw_g
            if need_novelty:
                nu_mat[r_need, g] = nu_g
            done[r_need, g] = True
            L_star[r_need] = np.maximum(L_star[r_need], lw_g)

        margin = np.inf if exact_all else (math.log(max(1, width_out)) - math.log(0.5 * tiny))
        for g in range(width_out):
            if not pop_mask[g]:
                continue
            if exact_all:
                r_need = np.flatnonzero(~done[:, g])
            else:
                r_need = np.flatnonzero((~done[:, g]) & (U[:, g] >= L_star - margin))
            if not len(r_need):
                continue
            idx_g = idx_by_g[g]
            li, ld = query_knn(sub_arrays[g], x[r_need], int(k_by_g[g]), self._device_resolved_)
            lw_g, nu_g = _eval_group_rows(g, r_need, idx_g[li], ld)
            log_W[r_need, g] = lw_g
            if need_novelty:
                nu_mat[r_need, g] = nu_g
            done[r_need, g] = True
            L_star[r_need] = np.maximum(L_star[r_need], lw_g)

        row_max = log_W.max(axis=1, keepdims=True)
        W = np.exp(log_W - row_max)
        probs = W / W.sum(axis=1, keepdims=True)
        if not need_novelty:
            return probs.astype(np.float32), None
        novelty = (probs * nu_mat).sum(axis=1)
        return probs.astype(np.float32), novelty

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
                if len(asked):
                    vote = own[asked, None] * child._vote_raw(raw[asked], need_novelty=False)[0]
                    probs[asked[:, None], dest[None, :]] = vote
                    best[asked] = np.maximum(best[asked], vote.max(axis=1))
        total = share.sum(axis=1, keepdims=True, dtype=np.float64)
        return (probs / np.where(total > 0.0, total, 1.0)).astype(np.float32)

    def _vote_raw(self, raw, *, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None, need_proba=True, need_novelty=True, state=None):
        """Evaluate unified within-cluster votes on a raw float64 tile, composing disconnected components."""
        if self._children is None:
            return self._vote(self._transform(raw), labels_ref=labels_ref, n_classes=n_classes, need_novelty=need_novelty, state=state)
        p_comp, _ = self._vote(
            self._transform(raw),
            labels_ref=self._cc_labels_ref,
            n_classes=len(self._children),
            need_novelty=False,
        )
        use_fine = fine_map is not None
        if not (use_fine or need_proba or need_novelty):
            return self._leading(raw, p_comp), None
        p_comp = np.where(p_comp < _FAINT, 0.0, p_comp)
        width_out = fine_n_classes if use_fine else self.n_clusters_
        probs = np.zeros((len(raw), width_out), dtype=np.float64)
        novelty = np.zeros(len(raw), dtype=np.float64) if need_novelty else None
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
                p_sub, nov_sub = child._vote_raw(raw[active], need_novelty=need_novelty)
                dest = self._cc_leaf_maps[ci]
                probs[active[:, None], dest[None, :]] += wc[active, None] * p_sub
            if need_novelty:
                novelty[active] += wc[active] * nov_sub
        row_sum = probs.sum(axis=1, keepdims=True)
        probs /= np.where(row_sum > 0.0, row_sum, 1.0)
        return probs.astype(np.float32), novelty

    def _transfer(self, X_new, *, probabilities, labels_ref=None, n_classes=None, fine_map=None, fine_n_classes=None, need_novelty=True):
        if getattr(self, "_graph_only", False):
            raise ValueError("predict()/predict_proba() is not available on a model fitted via fit_graph() without feature coordinates.")
        if self._X_ref is None:
            raise RuntimeError("Fissure instance is not fitted yet.")
        if is_pbx_source(X_new):
            X_new = load_pbx_matrix(X_new, pbx_ref=getattr(self, '_pbx_ref', None))
        array = rows_of(X_new)
        d = self._X_ref.shape[1]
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
            target = self._labels_ref if labels_ref is None else labels_ref
            state = self._partition_state(target, width_out)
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
                need_proba=probabilities or need_novelty,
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
        if getattr(self, "_graph_only", False):
            raise ValueError("predict()/predict_proba() is not available on a model fitted via fit_graph() without feature coordinates.")
        if self._X_ref is None:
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
        probs, _, novelty = self._transfer(X_new, probabilities=True, need_novelty=True)
        return probs, novelty

    def predict(self, X_new: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Transfer labels, optionally matching the IDs of ``cut(n_clusters)``."""
        labels, _, _, _ = self._transfer_cut(X_new, n_clusters, need_novelty=False)
        return labels

def fissure(X: np.ndarray, device: str = "auto", n_threads: Optional[int] = None) -> np.ndarray:
    """Fit FISSURE and return flat cluster labels."""
    return Fissure(device=device, n_threads=n_threads).fit_predict(X)
