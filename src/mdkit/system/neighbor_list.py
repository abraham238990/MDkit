"""Reusable Verlet neighbor lists for finite-range pair interactions."""

from __future__ import annotations

from itertools import product

import numpy as np


class VerletNeighborList:
    r"""Candidate pair list shared by finite-range pair interactions.

    The list stores every pair within ``cutoff + skin`` and is rebuilt when a
    particle has moved more than ``skin / 2`` from its reference position.
    Potentials apply their own physical cutoff and bonded-pair exclusions after
    retrieving the candidates. One list can therefore be shared by Lennard-
    Jones, Coulomb and Morse interactions with different cutoffs.

    Construction uses periodic cell lists rather than an ``N x N`` distance
    matrix. With a reasonably homogeneous particle distribution, building the
    list scales approximately linearly with the number of particles plus the
    number of candidate pairs. Dense cells can still produce quadratic local
    work, as expected for a highly clustered system.

    Parameters
    ----------
    cutoff : float
        Largest physical cutoff supported by this list. Every potential using
        the list must have a finite cutoff no larger than this value.
    skin : float
        Buffer added to the physical cutoff.

    Notes
    -----
    The list uses periodic cells in both 2D and 3D. The existing minimum-image
    restriction ``cutoff + skin <= box_size / 2`` is enforced at build time.
    """

    def __init__(self, cutoff: float, skin: float):
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        if not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if not np.isfinite(self.skin) or self.skin <= 0:
            raise ValueError("skin must be finite and positive")

        self._pairs: tuple[np.ndarray, np.ndarray] | None = None
        self._reference_positions: np.ndarray | None = None
        self._n_particles: int | None = None
        self._box_size: float | None = None
        self._dim: int | None = None
        self.n_rebuilds = 0

    @property
    def n_pairs(self) -> int:
        """Number of candidate pairs in the current list (zero before building)."""
        return 0 if self._pairs is None else int(self._pairs[0].size)

    def _is_valid(self, system) -> bool:
        if (
            self._pairs is None
            or self._reference_positions is None
            or self._n_particles != system.n_particles
            or self._box_size != system.box_size
            or self._dim != system.dim
        ):
            return False

        displacement = system.minimum_image(system.positions - self._reference_positions)
        displacement2 = np.einsum("ij,ij->i", displacement, displacement)
        max_displacement = float(np.sqrt(np.max(displacement2, initial=0.0)))
        return 2.0 * max_displacement <= self.skin

    @staticmethod
    def _flatten_cell(cell, n_cells: int) -> int:
        """Flatten a cell coordinate without allocating a cell-grid array."""
        flat = 0
        for coordinate in cell:
            flat = flat * n_cells + int(coordinate)
        return flat

    def _cell_pairs(self, system, list_cutoff: float) -> tuple[np.ndarray, np.ndarray]:
        """Build unique candidates with periodic linked cells."""
        positions = system.positions
        n_particles, dim = positions.shape
        if n_particles < 2:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty.copy()

        # The cell width is at least the list radius. Consequently, any pair
        # closer than list_cutoff can only occupy the same or adjacent cells.
        n_cells = int(np.floor(system.box_size / list_cutoff))
        n_cells = max(2, n_cells)
        cell_width = system.box_size / n_cells
        coordinates = np.floor(positions / cell_width).astype(np.intp)
        coordinates = np.minimum(coordinates, n_cells - 1)

        flat_ids = np.zeros(n_particles, dtype=np.intp)
        for axis in range(dim):
            flat_ids = flat_ids * n_cells + coordinates[:, axis]

        order = np.argsort(flat_ids, kind="stable")
        sorted_ids = flat_ids[order]
        split_points = np.flatnonzero(np.diff(sorted_ids)) + 1
        occupied = {}
        starts = np.r_[0, split_points]
        ends = np.r_[split_points, n_particles]
        for start, end in zip(starts, ends):
            occupied[int(sorted_ids[start])] = order[start:end]

        offsets = tuple(product((-1, 0, 1), repeat=dim))
        cutoff2 = list_cutoff * list_cutoff
        pair_i: list[np.ndarray] = []
        pair_j: list[np.ndarray] = []

        for cell_id, particles_a in occupied.items():
            cell_coord = np.unravel_index(cell_id, (n_cells,) * dim)
            neighboring_ids = {
                self._flatten_cell(
                    tuple((cell_coord[d] + offset[d]) % n_cells for d in range(dim)),
                    n_cells,
                )
                for offset in offsets
            }

            for neighbor_id in sorted(neighboring_ids):
                # Each unordered cell pair is visited once. For two cells,
                # particle indices remain in their original group order.
                if neighbor_id not in occupied or neighbor_id < cell_id:
                    continue
                particles_b = occupied[neighbor_id]

                if neighbor_id == cell_id:
                    if particles_a.size < 2:
                        continue
                    local_i, local_j = np.triu_indices(particles_a.size, k=1)
                    i, j = particles_a[local_i], particles_a[local_j]
                else:
                    i = np.repeat(particles_a, particles_b.size)
                    j = np.tile(particles_b, particles_a.size)

                displacement = system.minimum_image(positions[i] - positions[j])
                distance2 = np.einsum("ij,ij->i", displacement, displacement)
                keep = distance2 < cutoff2
                if np.any(keep):
                    kept_i, kept_j = i[keep], j[keep]
                    pair_i.append(np.minimum(kept_i, kept_j))
                    pair_j.append(np.maximum(kept_i, kept_j))

        if not pair_i:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty.copy()
        return np.concatenate(pair_i), np.concatenate(pair_j)

    def _build(self, system) -> None:
        list_cutoff = self.cutoff + self.skin
        if list_cutoff > system.box_size / 2:
            raise ValueError(
                f"cutoff + neighbor_skin ({list_cutoff}) must be <= "
                f"box_size/2 ({system.box_size / 2:.3f})"
            )

        self._pairs = self._cell_pairs(system, list_cutoff)
        self._reference_positions = system.positions.copy()
        self._n_particles = system.n_particles
        self._box_size = system.box_size
        self._dim = system.dim
        self.n_rebuilds += 1

    def get_pairs(self, system, required_cutoff: float | None = None):
        """Return candidate ``(i, j)`` arrays, rebuilding the list if necessary."""
        if required_cutoff is not None:
            required_cutoff = float(required_cutoff)
            if not np.isfinite(required_cutoff) or required_cutoff <= 0:
                raise ValueError("required_cutoff must be finite and positive")
            if required_cutoff > self.cutoff:
                raise ValueError(
                    f"potential cutoff ({required_cutoff}) exceeds neighbor-list cutoff "
                    f"({self.cutoff})"
                )

        if self.cutoff + self.skin > system.box_size / 2:
            raise ValueError(
                f"cutoff + neighbor_skin ({self.cutoff + self.skin}) must be <= "
                f"box_size/2 ({system.box_size / 2:.3f})"
            )
        if not self._is_valid(system):
            self._build(system)
        return self._pairs

    def __repr__(self) -> str:
        return (
            f"VerletNeighborList(cutoff={self.cutoff:g}, skin={self.skin:g}, "
            f"n_pairs={self.n_pairs})"
        )
