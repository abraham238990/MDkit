"""Radial distribution function g(r)."""

from __future__ import annotations

import math

import numpy as np

from mdkit.system.boundary import minimum_image


def radial_distribution(
    trajectory: np.ndarray, box_size: float, n_bins: int = 100, r_max: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute g(r) from a trajectory of shape (n_frames, N, dim).

    Works in 2D and 3D, normalizing by the ideal-gas shell content. The
    trajectory is not modified. ``r_max`` defaults to (and may not exceed) L/2.

    Returns
    -------
    r : bin centers, g : g(r)
    """
    traj = np.asarray(trajectory, dtype=float)
    if traj.ndim == 2:
        traj = traj[None]
    n_frames, n, dim = traj.shape
    r_max = box_size / 2 if r_max is None else float(r_max)
    if r_max > box_size / 2 + 1e-12:
        raise ValueError("r_max cannot exceed box_size / 2")

    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins)
    iu = np.triu_indices(n, k=1)

    for frame in traj:
        dr = minimum_image(frame[iu[0]] - frame[iu[1]], box_size)
        r = np.linalg.norm(dr, axis=1)
        counts += np.histogram(r, bins=edges)[0]

    if dim == 3:
        shell = 4.0 / 3.0 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    else:
        shell = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)

    density = n / box_size**dim
    # each pair counted once -> factor 2 for the (i, j) and (j, i) pairs
    g = 2.0 * counts / (n_frames * n * density * shell)
    return 0.5 * (edges[1:] + edges[:-1]), g
