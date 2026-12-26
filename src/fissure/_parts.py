"""Groups that stay whole on their own: how far apart they are reported, and how they came together."""

from __future__ import annotations

import heapq
import math

import numpy as np


class Part:
    """Sites that stay one group on their own rows and contacts.

    ``home`` is the group of the first pass they come from, ``centre`` their
    mean and ``error`` its expected squared error. ``proposal`` and ``merges``
    tell how they came together.
    """

    __slots__ = ("sites", "home", "count", "centre", "error", "proposal", "merges")

    def __init__(self, sites, home, count, centre, error, proposal, merges):
        self.sites, self.home, self.count, self.centre, self.error = sites, home, count, centre, error
        self.proposal, self.merges = proposal, merges


def name(parts, n):
    """The part of every site."""
    label = np.empty(n, np.int32)
    for i, part in enumerate(parts):
        label[part.sites] = i
    return label


def level(parts, ptr, col, reach):
    """Report parts of one group apart from half the typical distance of two rows on.

    ``ptr`` and ``col`` list the parts that each part touches and ``reach`` is,
    for every group, the squared distance up to which two of its parts are
    reported as one. That holds for equal parts. In general the rows of the
    union have to be close to the centre of either part, in mean square: a small
    part beside a large one is as far from nearly all of them as the two are
    apart, one of two equal parts only from half of them. The closest pair
    joins first. Returns the part that each part has joined and the joins in
    order, with their negative share of that distance.
    """
    k = len(parts)
    links = [{int(j) for j in col[ptr[i]:ptr[i + 1]] if j != i and parts[j].home == parts[i].home} for i in range(k)]
    count, error, centre = [p.count for p in parts], [p.error for p in parts], [p.centre for p in parts]
    age, into, joins = [0] * k, list(range(k)), []

    def entry(i, j):
        i, j = min(i, j), max(i, j)
        gap, limit = centre[i] - centre[j], float(reach[parts[i].home])
        others = max(count[i], count[j]) / (count[i] + count[j])
        apart = 2.0 * others * (float(gap @ gap) - error[i] - error[j])
        share = apart / limit if limit > 0.0 else math.inf if apart > 0.0 else 0.0
        return share, i, j, age[i], age[j]

    heap = [entry(i, j) for i in range(k) for j in links[i] if i < j]
    heapq.heapify(heap)
    while heap and heap[0][0] <= 1.0:
        share, i, j, a, b = heapq.heappop(heap)
        if into[i] != i or into[j] != j or age[i] != a or age[j] != b:
            continue
        joins.append((i, j, 0.0 - max(0.0, share)))
        n, m = count[i], count[j]
        gap = centre[j] - centre[i]
        scatter = error[i] * n * (n - 1.0) + error[j] * m * (m - 1.0) + float(gap @ gap) * n * m / (n + m)
        count[i], centre[i], error[i] = n + m, centre[i] + gap * (m / (n + m)), scatter / ((n + m) * (n + m - 1.0))
        into[j], age[i] = i, age[i] + 1
        for h in links[j] - {i}:
            links[h].discard(j)
            links[h].add(i)
        links[i] = (links[i] | links[j]) - {i, j}
        for h in links[i]:
            heapq.heappush(heap, entry(i, h))
    for i in range(k):
        while into[i] != into[into[i]]:
            into[i] = into[into[i]]
    return into, joins


def assemble(parts, into, joins, n):
    """Labels, proposals and merges of the whole table from those of its parts."""
    order = {i: g for g, i in enumerate(sorted(set(into)))}
    z, fine, leaves = np.empty(n, np.int32), np.empty(n, np.int32), [0]
    for i, part in enumerate(parts):
        z[part.sites], fine[part.sites] = order[into[i]], leaves[-1] + part.proposal
        leaves.append(leaves[-1] + int(part.proposal.max()) + 1)
    merges, top = [], []
    for part, first, last in zip(parts, leaves, leaves[1:]):
        # A node is a leaf, or a merge counted from the last leaf on.
        shift = leaves[-1] + len(merges) - (last - first)
        merges += [(*(v + (first if v < last - first else shift) for v in pair), margin) for *pair, margin in part.merges]
        top.append(leaves[-1] + len(merges) - 1 if part.merges else first)
    for i, j, margin in joins:
        merges.append((top[i], top[j], margin))
        top[i] = leaves[-1] + len(merges) - 1
    return z, fine, merges
