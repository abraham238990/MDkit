"""Periodic boundary helpers for orthorhombic and triclinic simulation cells."""

from __future__ import annotations

from itertools import product

import numpy as np


def as_box_matrix(box, dim: int | None = None) -> np.ndarray:
    """Return a validated lattice matrix whose columns are the box vectors.

    ``box`` may be a scalar (legacy cubic/square API), a vector of orthogonal
    edge lengths, or a ``(dim, dim)`` matrix. For row-wise particle coordinates,
    Cartesian positions are ``fractional @ box.T``.
    """
    value = np.asarray(box, dtype=float)
    if value.ndim == 0:
        if dim is None:
            raise ValueError("dim is required when box is a scalar")
        if not np.isfinite(value) or value <= 0:
            raise ValueError("box length must be finite and positive")
        matrix = np.eye(dim) * float(value)
    elif value.ndim == 1:
        if dim is None:
            dim = value.size
        if value.shape != (dim,) or not np.all(np.isfinite(value)) or np.any(value <= 0):
            raise ValueError("box lengths must be finite, positive, and match the system dimension")
        matrix = np.diag(value)
    elif value.ndim == 2:
        if dim is None:
            dim = value.shape[0]
        if value.shape != (dim, dim) or not np.all(np.isfinite(value)):
            raise ValueError("box matrix must be a finite square matrix matching the system dimension")
        matrix = value.copy()
    else:
        raise ValueError("box must be a scalar, a vector of edge lengths, or a square matrix")

    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values[-1] <= np.finfo(float).eps * singular_values[0] * 100:
        raise ValueError("box matrix must be nonsingular and reasonably well-conditioned")
    return matrix


def box_volume(box, dim: int | None = None) -> float:
    """Return the positive area/volume of a periodic cell."""
    matrix = as_box_matrix(box, dim)
    return float(abs(np.linalg.det(matrix)))


def fractional_coordinates(positions: np.ndarray, box) -> np.ndarray:
    """Convert Cartesian row vectors to fractional coordinates."""
    positions = np.asarray(positions, dtype=float)
    matrix = as_box_matrix(box, positions.shape[-1])
    return positions @ np.linalg.inv(matrix).T


def wrap_positions(positions: np.ndarray, box) -> np.ndarray:
    """Wrap positions into the primary parallelepiped ``[0, 1)^dim``."""
    positions = np.asarray(positions, dtype=float)
    matrix = as_box_matrix(box, positions.shape[-1])
    diagonal = np.diag(matrix)
    # Preserve the exact values of positions that are already inside the
    # original axis-aligned box. This also keeps legacy cubic round trips exact.
    if np.all(matrix == np.diag(diagonal)) and np.all(diagonal > 0.0):
        return np.mod(positions, diagonal)
    fractional = positions @ np.linalg.inv(matrix).T
    fractional -= np.floor(fractional)
    return fractional @ matrix.T


def _minimum_image_offsets(matrix: np.ndarray) -> np.ndarray:
    """Build a finite, guaranteed search set for the closest lattice image."""
    dim = matrix.shape[0]
    inverse = np.linalg.inv(matrix)
    # The farthest vertex of the centred fractional unit cell bounds the
    # distance of the initially rounded image.
    vertices = np.asarray(list(product((-0.5, 0.5), repeat=dim)), dtype=float)
    cartesian_vertices = vertices @ matrix.T
    initial_bound = float(np.max(np.linalg.norm(cartesian_vertices, axis=1)))
    reciprocal_row_norms = np.linalg.norm(inverse, axis=1)
    bounds = np.floor(initial_bound * reciprocal_row_norms + 0.5 + 1e-12).astype(int)
    n_candidates = int(np.prod(2 * bounds + 1))
    if n_candidates > 10000:
        raise ValueError(
            "triclinic box is too skewed for the exact minimum-image search; "
            "reduce the lattice basis or use a less skewed equivalent cell"
        )
    return np.asarray(
        list(product(*(range(-int(b), int(b) + 1) for b in bounds))), dtype=float
    )


def minimum_image(dr: np.ndarray, box) -> np.ndarray:
    """Map displacement vectors to their nearest periodic images.

    For triclinic cells this solves the nearest-lattice-vector problem rather
    than merely rounding fractional coordinates. The latter shortcut can pick
    the wrong image for sufficiently skewed cells.
    """
    displacement = np.asarray(dr, dtype=float)
    if displacement.ndim == 0 or displacement.shape[-1] not in (2, 3):
        raise ValueError("displacements must have a final dimension of 2 or 3")
    matrix = as_box_matrix(box, displacement.shape[-1])
    flat = displacement.reshape(-1, displacement.shape[-1])
    inverse = np.linalg.inv(matrix)
    fractional = flat @ inverse.T

    gram = matrix.T @ matrix
    if np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-12, atol=1e-14):
        fractional -= np.rint(fractional)
        result = fractional @ matrix.T
        return result.reshape(displacement.shape)

    offsets = _minimum_image_offsets(matrix)
    nearest = np.rint(fractional)
    residual = fractional - nearest
    result = np.empty_like(flat)
    chunk_size = max(1, 250_000 // max(1, offsets.shape[0]))
    for start in range(0, flat.shape[0], chunk_size):
        stop = min(flat.shape[0], start + chunk_size)
        candidates = (residual[start:stop, None, :] - offsets[None, :, :]) @ matrix.T
        distance2 = np.einsum("nki,nki->nk", candidates, candidates)
        best = np.argmin(distance2, axis=1)
        result[start:stop] = candidates[np.arange(stop - start), best]
    return result.reshape(displacement.shape)


def minimum_image_radius(box, dim: int | None = None) -> float:
    """Return half the shortest nonzero lattice-vector length.

    A spherical cutoff no larger than this value has a unique minimum image
    throughout the interaction sphere.
    """
    matrix = as_box_matrix(box, dim)
    dim = matrix.shape[0]
    gram = matrix.T @ matrix
    if np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-12, atol=1e-14):
        return 0.5 * float(np.min(np.sqrt(np.diag(gram))))

    inverse = np.linalg.inv(matrix)
    best = float(np.min(np.linalg.norm(matrix, axis=0)))
    bounds = np.ceil(best * np.linalg.norm(inverse, axis=1) + 1e-12).astype(int)
    n_candidates = int(np.prod(2 * bounds + 1))
    if n_candidates > 100000:
        raise ValueError(
            "triclinic box is too skewed to determine its shortest lattice vector; "
            "reduce the lattice basis"
        )
    vectors = np.asarray(
        list(product(*(range(-int(b), int(b) + 1) for b in bounds))), dtype=float
    )
    vectors = vectors[np.any(vectors != 0.0, axis=1)]
    lengths = np.linalg.norm(vectors @ matrix.T, axis=1)
    return 0.5 * float(np.min(lengths))


def face_heights(box) -> np.ndarray:
    """Perpendicular distances between opposite faces of a periodic cell."""
    matrix = as_box_matrix(box)
    return 1.0 / np.linalg.norm(np.linalg.inv(matrix), axis=1)
