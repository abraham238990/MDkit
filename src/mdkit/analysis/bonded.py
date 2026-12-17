"""Analysis of bonded systems: bond lengths, whole molecules, radius of gyration.

All functions accept a single configuration ``(N, dim)`` or a trajectory
``(n_frames, N, dim)`` and a :class:`~mdkit.system.topology.Topology`.
"""

from __future__ import annotations

import numpy as np

from mdkit.system.boundary import minimum_image


def _as_frames(positions):
    pos = np.asarray(positions, dtype=float)
    if pos.ndim == 2:
        return pos[None], True
    if pos.ndim != 3:
        raise ValueError("positions must have shape (N, dim) or (n_frames, N, dim)")
    return pos, False


def bond_lengths(positions, topology, box_size: float) -> np.ndarray:
    """Length of every bond (minimum image). Shape ``(M,)`` or ``(n_frames, M)``."""
    pos, single = _as_frames(positions)
    if topology.n_bonds == 0:
        out = np.zeros((pos.shape[0], 0))
    else:
        if topology.max_index >= pos.shape[1]:
            raise ValueError("topology refers to particles beyond the positions array")
        i, j = topology.pairs[:, 0], topology.pairs[:, 1]
        dr = minimum_image(pos[:, i] - pos[:, j], box_size)
        out = np.linalg.norm(dr, axis=2)
    return out[0] if single else out


def unwrap_molecules(positions, topology, box_size: float) -> np.ndarray:
    """Make every molecule whole by following its bonds across periodic boundaries.

    Each bonded particle is placed at the minimum-image displacement from its
    parent in the bond graph. Needs every bond to be shorter than ``box_size/2``.
    Unbonded particles are returned unchanged; the molecules themselves may end
    up partly outside the primary cell, which is what centre-of-mass and shape
    calculations need.
    """
    pos, single = _as_frames(positions)
    _, child, parent = topology.spanning_forest(pos.shape[1])
    out = pos.copy()
    for c, p in zip(child, parent):  # parents always precede their children
        out[:, c] = out[:, p] + minimum_image(pos[:, c] - pos[:, p], box_size)
    return out[0] if single else out


def _molecule_groups(topology, n_particles, min_size=2):
    labels = topology.molecule_labels(n_particles)
    groups = [np.flatnonzero(labels == m) for m in range(labels.max() + 1)]
    return [g for g in groups if g.size >= min_size]


def molecule_centers_of_mass(positions, topology, box_size: float, masses=None) -> np.ndarray:
    """Centre of mass of every molecule (unwrapped). Shape ``(n_mol, dim)`` or per frame."""
    pos, single = _as_frames(positions)
    n = pos.shape[1]
    m = np.ones(n) if masses is None else np.asarray(masses, dtype=float)
    whole = unwrap_molecules(pos, topology, box_size)
    groups = _molecule_groups(topology, n)
    out = (
        np.stack([np.einsum("a,fad->fd", m[g], whole[:, g]) / m[g].sum() for g in groups], axis=1)
        if groups
        else np.zeros((pos.shape[0], 0, pos.shape[2]))
    )
    return out[0] if single else out


def radius_of_gyration(positions, topology, box_size: float, masses=None) -> np.ndarray:
    r"""Radius of gyration of every molecule.

    .. math:: R_g^2 = \frac{\sum_i m_i |r_i - r_{cm}|^2}{\sum_i m_i}

    Shape ``(n_mol,)`` for one configuration or ``(n_frames, n_mol)`` for a
    trajectory. Only molecules with at least two particles are reported.
    """
    pos, single = _as_frames(positions)
    n = pos.shape[1]
    m = np.ones(n) if masses is None else np.asarray(masses, dtype=float)
    whole = unwrap_molecules(pos, topology, box_size)
    cols = []
    for g in _molecule_groups(topology, n):
        w = m[g] / m[g].sum()
        com = np.einsum("a,fad->fd", w, whole[:, g])
        d2 = np.sum((whole[:, g] - com[:, None, :]) ** 2, axis=2)
        cols.append(np.sqrt(d2 @ w))
    out = np.stack(cols, axis=1) if cols else np.zeros((pos.shape[0], 0))
    return out[0] if single else out


def end_to_end_distance(positions, topology, box_size: float) -> np.ndarray:
    """End-to-end distance of every *linear* molecule (two particles with one bond).

    Molecules that are not simple chains (rings, branched) give ``nan``.
    Shape ``(n_mol,)`` or ``(n_frames, n_mol)``.
    """
    pos, single = _as_frames(positions)
    n = pos.shape[1]
    deg = topology.degree(n)
    whole = unwrap_molecules(pos, topology, box_size)
    cols = []
    for g in _molecule_groups(topology, n):
        ends = g[deg[g] == 1]
        is_chain = ends.size == 2 and np.all(deg[g] <= 2)
        if is_chain:
            cols.append(np.linalg.norm(whole[:, ends[0]] - whole[:, ends[1]], axis=1))
        else:
            cols.append(np.full(pos.shape[0], np.nan))
    out = np.stack(cols, axis=1) if cols else np.zeros((pos.shape[0], 0))
    return out[0] if single else out
