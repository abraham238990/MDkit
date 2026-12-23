"""Radial distribution function g(r)."""

from __future__ import annotations

import math

import numpy as np

from mdkit.system.boundary import box_volume, minimum_image, minimum_image_radius


def radial_distribution(
    trajectory: np.ndarray, box_size, n_bins: int = 100, r_max: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute g(r) for a periodic trajectory in 2D or 3D.

    ``box_size`` accepts the legacy cubic length, orthorhombic edge lengths,
    or a lattice matrix. By default, the histogram ends at the unique-image
    radius (half the shortest nonzero lattice vector).
    """
    traj = np.asarray(trajectory, dtype=float)
    if traj.ndim == 2:
        traj = traj[None]
    if traj.ndim != 3 or traj.shape[2] not in (2, 3):
        raise ValueError("trajectory must have shape (n_frames, N, dim), with dim = 2 or 3")
    if traj.shape[0] < 1 or traj.shape[1] < 2:
        raise ValueError("trajectory must contain at least one frame and two particles")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    volume = box_volume(box_size, traj.shape[2])
    unique_radius = minimum_image_radius(box_size, traj.shape[2])
    r_max = unique_radius if r_max is None else float(r_max)
    if not np.isfinite(r_max) or r_max <= 0 or r_max > unique_radius + 1e-12:
        raise ValueError("r_max must be positive and cannot exceed the unique-image radius")

    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins)
    iu = np.triu_indices(traj.shape[1], k=1)
    for frame in traj:
        dr = minimum_image(frame[iu[0]] - frame[iu[1]], box_size)
        distances = np.linalg.norm(dr, axis=1)
        counts += np.histogram(distances, bins=edges)[0]

    if traj.shape[2] == 3:
        shell = 4.0 / 3.0 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    else:
        shell = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    n = traj.shape[1]
    density = n / volume
    g = 2.0 * counts / (traj.shape[0] * n * density * shell)
    return 0.5 * (edges[1:] + edges[:-1]), g
