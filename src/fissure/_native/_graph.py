"""Neighbourhood scale and the reversible contact measure of a set of sites."""

from __future__ import annotations

import math

import numpy as np

from . import _native


def _prediction_width(dilation, n, pilot, dimension):
    """Balance relative sampling error k0/k with first-order boundary bias.

    Conditional on a uniform ball, mean log(R/r) estimates 1/d. Restrict d to
    [1, affine rank]. Estimate the local dilation beyond ambient using the
    fraction of the support not already covered by this pilot.
    """
    ambient = 1.0 / dimension
    local = min(1.0, max(ambient, dilation)) if dilation >= 0.0 else ambient
    covered = pilot / (n - 1)
    inverse = covered * ambient + (1.0 - covered) * local
    mass = 2.0 * math.log(n)
    return math.ceil(min(n - 1, mass * (n / mass) ** (inverse / (1.0 + inverse))))


def wilkinson_tol(sites, dk):
    """Exact Wilkinson direct-difference floating-point tie tolerance on normalized sites."""
    gamma = (sites.shape[1] + 4) * np.finfo(np.float64).eps
    sdk = np.sqrt(np.maximum(dk, 0.0))
    return gamma * (2.0 * sdk * (2.0 * np.linalg.norm(sites, axis=1) + sdk) + dk)


def contacts(sites, count, dimension, spread=None):
    """Return the contact measure and the frozen prediction scale of each site."""
    n = len(sites)
    pilot = min(n - 1, math.ceil(2.0 * math.log(n)))
    pilot_probe = min(n - 1, pilot + 1)
    # Allocation estimate only. A wider supported width is always honoured.
    room = min(n - 1, max(math.ceil(pilot * math.sqrt(pilot)), pilot_probe))
    while True:
        idx = np.empty((n, room), np.uint16)
        plain = idx if spread is None else np.empty((n, room), np.uint16)
        radii, dilation = np.empty((n, pilot_probe)), np.empty(1)
        _native.call("fissure_neighbours", sites.ref, spread, room, pilot, pilot_probe, idx, radii, plain, dilation)
        width, inverse = np.empty(n), np.empty(n)
        population, state = np.empty(n, np.int64), np.empty(n, np.int64)
        _native.call(
            "fissure_balance",
            sites.ref,
            spread,
            idx,
            radii,
            n,
            room,
            pilot_probe,
            float(dimension),
            width,
            population,
            inverse,
            state,
        )
        del radii
        columns = math.ceil(width.max())
        probe_columns = min(n - 1, columns + 1)
        frozen = _prediction_width(float(dilation[0]), n, pilot, dimension)
        if max(probe_columns, frozen) <= room:
            break
        room = max(probe_columns, frozen)
    rho, tau = np.empty(n), np.empty(n)
    _native.call("fissure_shell", sites.ref, plain, room, frozen, rho, tau)
    del plain
    return _native.Contacts(sites, spread, count, idx, columns, width, population, inverse, state), frozen, rho, tau


def query(reference, points, k):
    """Exact nearest references of each point; equal distances use the lower id."""
    idx, d2 = np.empty((len(points), k), np.int32), np.empty((len(points), k))
    if len(points):
        _native.call("fissure_nearest", reference.ref, points.ref, None, k, idx, d2)
    return idx, np.sqrt(d2)


def shell(dist, sites=None):
    """Local scale of a query from its sorted reference distances."""
    rho = dist[:, 0]
    shell2 = np.median((dist - rho[:, None]) * (dist + rho[:, None]), axis=1)
    if sites is not None:
        shell2 = np.where(shell2 <= wilkinson_tol(sites, rho * rho), 0.0, shell2)
    eps = np.finfo(np.float64).eps
    return rho.copy(), np.maximum(shell2, eps * (rho**2 + eps))
