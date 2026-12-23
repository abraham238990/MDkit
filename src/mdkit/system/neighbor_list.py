"""Periodic Cell Lists and reusable Verlet neighbor lists.

The implementation is designed for finite-range pair interactions. Cell-pair
traversal is unique by construction and candidate distances are evaluated in
bounded chunks, so a highly occupied cell does not require a single large
Cartesian-product temporary array.
"""

from __future__ import annotations

from itertools import product

import numpy as np


class VerletNeighborList:
    r"""Candidate pairs for one finite-range interaction class.

    Pairs within ``cutoff + skin`` are stored. The list is rebuilt when the
    sum of the two largest particle displacements since the previous build
    exceeds ``skin``. This is the usual Verlet safety condition: the two
    particles of a pair can approach one another by at most the sum of their
    displacements.

    Candidate pairs are generated from periodic linked cells in fractional
    coordinates. Cell-pair traversal is unique, and distance checks are
    performed in chunks controlled by ``max_pairs_per_chunk``. For a roughly
    homogeneous fluid, the work is approximately O(N + K), where K is the
    number of stored candidate pairs. A dense cluster can still have K=O(N²);
    no neighbor-list method can avoid storing or evaluating that many nearby
    pairs when most particles lie inside the interaction range.

    Parameters
    ----------
    cutoff : float
        Largest physical cutoff supported by this list.
    skin : float
        Buffer added to the physical cutoff.
    adaptive : bool, default=True
        Use the sum of the two largest displacements as the rebuild criterion.
        When False, use the more conservative historical ``2 * max_disp``
        criterion, preserving the behavior used in MDkit 1.1.0.
    max_pairs_per_chunk : int, default=65536
        Upper bound for temporary candidate-pair blocks during construction.
    """

    def __init__(
        self,
        cutoff: float,
        skin: float,
        *,
        adaptive: bool = True,
        max_pairs_per_chunk: int = 65536,
    ):
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        if not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if not np.isfinite(self.skin) or self.skin <= 0:
            raise ValueError("skin must be finite and positive")
        if (
            not isinstance(max_pairs_per_chunk, (int, np.integer))
            or max_pairs_per_chunk < 1
        ):
            raise ValueError("max_pairs_per_chunk must be a positive integer")

        self.adaptive = bool(adaptive)
        self.max_pairs_per_chunk = int(max_pairs_per_chunk)
        self._pairs: tuple[np.ndarray, np.ndarray] | None = None
        self._reference_positions: np.ndarray | None = None
        self._n_particles: int | None = None
        self._box_matrix: np.ndarray | None = None
        self._dim: int | None = None

        self.n_rebuilds = 0
        self.n_checks = 0
        self.last_max_displacement = 0.0
        self.last_displacement_sum = 0.0
        self.last_candidate_checks = 0
        self.last_occupied_cells = 0
        self.last_max_cell_occupancy = 0
        self.last_cell_counts: tuple[int, ...] | None = None
        self.last_rebuild_reason = "not built"

    @property
    def n_pairs(self) -> int:
        """Number of candidate pairs in the current list (zero before building)."""
        return 0 if self._pairs is None else int(self._pairs[0].size)

    def _is_valid(self, system) -> bool:
        if (
            self._pairs is None
            or self._reference_positions is None
            or self._n_particles != system.n_particles
            or self._box_matrix is None
            or not np.array_equal(self._box_matrix, system.box_matrix)
            or self._dim != system.dim
        ):
            return False

        displacement = system.minimum_image(system.positions - self._reference_positions)
        displacement2 = np.einsum("ij,ij->i", displacement, displacement)
        magnitudes = np.sqrt(displacement2)
        self.last_max_displacement = float(np.max(magnitudes, initial=0.0))
        if magnitudes.size > 1:
            largest = np.partition(magnitudes, -2)[-2:]
            self.last_displacement_sum = float(np.sum(largest))
        else:
            self.last_displacement_sum = self.last_max_displacement

        if self.adaptive:
            return self.last_displacement_sum <= self.skin * (1.0 + 1e-12)
        return 2.0 * self.last_max_displacement <= self.skin * (1.0 + 1e-12)

    @staticmethod
    def _flatten_cell(cell, counts: tuple[int, ...]) -> int:
        """Flatten a cell coordinate for a grid with per-axis cell counts."""
        flat = 0
        for coordinate, count in zip(cell, counts):
            flat = flat * count + int(coordinate)
        return flat

    def _iter_cell_pair_chunks(self, particles_a, particles_b, same_cell: bool):
        """Yield unique particle pairs without large Cartesian temporaries."""
        chunk_size = self.max_pairs_per_chunk
        if same_cell:
            # Walking one triangular row at a time avoids creating the full
            # N_cell x N_cell upper-triangle arrays for a dense cell.
            n_local = particles_a.size
            for row in range(n_local - 1):
                particle_i = particles_a[row]
                row_particles = particles_a[row + 1 :]
                for start in range(0, row_particles.size, chunk_size):
                    particle_j = row_particles[start : start + chunk_size]
                    yield np.full(particle_j.size, particle_i, dtype=np.intp), particle_j
            return

        # A flat index maps to one element of the Cartesian product. This
        # keeps temporary arrays bounded even if two neighboring cells are
        # both densely occupied.
        n_b = particles_b.size
        total = particles_a.size * n_b
        for start in range(0, total, chunk_size):
            flat = np.arange(start, min(start + chunk_size, total), dtype=np.intp)
            local_a = flat // n_b
            local_b = flat % n_b
            yield particles_a[local_a], particles_b[local_b]

    def _cell_pairs(self, system, list_cutoff: float) -> tuple[np.ndarray, np.ndarray]:
        """Build unique candidates with fractional linked cells.

        The number of bins along direction i is no greater than
        ``floor(face_height_i / list_cutoff)``. Therefore a pair closer than
        ``list_cutoff`` cannot skip an entire fractional cell along any axis,
        including for triclinic cells.
        """
        positions = system.positions
        n_particles, dim = positions.shape
        if n_particles < 2:
            empty = np.empty(0, dtype=np.intp)
            self.last_candidate_checks = 0
            self.last_occupied_cells = 0
            self.last_max_cell_occupancy = 0
            self.last_cell_counts = tuple(1 for _ in range(dim))
            return empty, empty.copy()

        heights = system.cell_heights
        counts = tuple(max(1, int(np.floor(height / list_cutoff))) for height in heights)
        fractional = system.fractional_positions()
        coordinates = np.floor(fractional * np.asarray(counts)[None, :]).astype(np.intp)
        for axis, count in enumerate(counts):
            coordinates[:, axis] %= count

        flat_ids = np.zeros(n_particles, dtype=np.intp)
        for axis, count in enumerate(counts):
            flat_ids = flat_ids * count + coordinates[:, axis]

        order = np.argsort(flat_ids, kind="stable")
        sorted_ids = flat_ids[order]
        split_points = np.flatnonzero(np.diff(sorted_ids)) + 1
        starts = np.r_[0, split_points]
        ends = np.r_[split_points, n_particles]
        occupied = {
            int(sorted_ids[start]): order[start:end]
            for start, end in zip(starts, ends)
        }
        self.last_occupied_cells = len(occupied)
        self.last_max_cell_occupancy = max((p.size for p in occupied.values()), default=0)
        self.last_cell_counts = counts

        offsets = tuple(product((-1, 0, 1), repeat=dim))
        cutoff2 = list_cutoff * list_cutoff
        pair_i: list[np.ndarray] = []
        pair_j: list[np.ndarray] = []
        candidate_checks = 0

        # Each occupied cell is visited once, and each unordered cell pair is
        # processed only in its canonical (lower ID, higher ID) orientation.
        # Consequently no global np.unique/sort pass is needed afterwards.
        for cell_id, particles_a in occupied.items():
            cell_coord = np.unravel_index(cell_id, counts)
            neighboring_ids = {
                self._flatten_cell(
                    tuple((cell_coord[d] + offset[d]) % counts[d] for d in range(dim)),
                    counts,
                )
                for offset in offsets
            }

            for neighbor_id in sorted(neighboring_ids):
                if neighbor_id < cell_id or neighbor_id not in occupied:
                    continue
                particles_b = occupied[neighbor_id]
                same_cell = neighbor_id == cell_id

                for i, j in self._iter_cell_pair_chunks(particles_a, particles_b, same_cell):
                    if i.size == 0:
                        continue
                    candidate_checks += i.size
                    displacement = system.minimum_image(positions[i] - positions[j])
                    distance2 = np.einsum("ij,ij->i", displacement, displacement)
                    keep = distance2 < cutoff2
                    if np.any(keep):
                        kept_i, kept_j = i[keep], j[keep]
                        pair_i.append(np.minimum(kept_i, kept_j))
                        pair_j.append(np.maximum(kept_i, kept_j))

        self.last_candidate_checks = candidate_checks
        if not pair_i:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty.copy()
        # Cell-pair traversal is unique by construction, so concatenation is
        # sufficient; avoiding np.unique is a substantial saving for large K.
        return np.concatenate(pair_i), np.concatenate(pair_j)

    def _build(self, system) -> None:
        list_cutoff = self.cutoff + self.skin
        if list_cutoff > system.minimum_image_radius + 1e-12:
            raise ValueError(
                f"cutoff + neighbor_skin ({list_cutoff}) must be <= "
                f"the unique-image radius ({system.minimum_image_radius:.6g})"
            )

        was_built = self._pairs is not None
        geometry_changed = was_built and (
            self._n_particles != system.n_particles
            or self._box_matrix is None
            or not np.array_equal(self._box_matrix, system.box_matrix)
            or self._dim != system.dim
        )
        self._pairs = self._cell_pairs(system, list_cutoff)
        self._reference_positions = system.positions.copy()
        self._n_particles = system.n_particles
        self._box_matrix = system.box_matrix
        self._dim = system.dim
        self.n_rebuilds += 1
        if not was_built:
            self.last_rebuild_reason = "initial build"
        elif geometry_changed:
            self.last_rebuild_reason = "system geometry or particle count changed"
        else:
            self.last_rebuild_reason = "particle displacement threshold reached"

    def get_pairs(self, system, required_cutoff: float | None = None):
        """Return candidate ``(i, j)`` arrays, rebuilding when necessary."""
        if required_cutoff is not None:
            required_cutoff = float(required_cutoff)
            if not np.isfinite(required_cutoff) or required_cutoff <= 0:
                raise ValueError("required_cutoff must be finite and positive")
            if required_cutoff > self.cutoff:
                raise ValueError(
                    f"potential cutoff ({required_cutoff}) exceeds neighbor-list cutoff "
                    f"({self.cutoff})"
                )

        if self.cutoff + self.skin > system.minimum_image_radius + 1e-12:
            raise ValueError(
                f"cutoff + neighbor_skin ({self.cutoff + self.skin}) must be <= "
                f"the unique-image radius ({system.minimum_image_radius:.6g})"
            )

        self.n_checks += 1
        if not self._is_valid(system):
            self._build(system)
        return self._pairs

    def statistics(self) -> dict:
        """Return counters from the latest build and validity check."""
        return {
            "cutoff": self.cutoff,
            "skin": self.skin,
            "adaptive": self.adaptive,
            "n_pairs": self.n_pairs,
            "n_rebuilds": self.n_rebuilds,
            "n_checks": self.n_checks,
            "last_max_displacement": self.last_max_displacement,
            "last_displacement_sum": self.last_displacement_sum,
            "last_candidate_checks": self.last_candidate_checks,
            "last_occupied_cells": self.last_occupied_cells,
            "last_max_cell_occupancy": self.last_max_cell_occupancy,
            "last_cell_counts": self.last_cell_counts,
            "last_rebuild_reason": self.last_rebuild_reason,
        }

    def __repr__(self) -> str:
        return (
            f"VerletNeighborList(cutoff={self.cutoff:g}, skin={self.skin:g}, "
            f"n_pairs={self.n_pairs}, adaptive={self.adaptive})"
        )


class NeighborListManager:
    """Keep separate Verlet lists for different interaction classes.

    The manager avoids accidentally sharing one large-cutoff list between
    unrelated potentials. Repeated requests with the same interaction label,
    cutoff and skin return the same list; different labels or cutoffs get
    independent lists.

    Example
    -------
    >>> manager = NeighborListManager(skin=0.3)
    >>> lj_pairs = manager.for_interaction("lennard-jones", cutoff=2.5)
    >>> coulomb_pairs = manager.for_interaction("coulomb", cutoff=3.0)
    >>> lj_pairs is manager.for_interaction("lennard-jones", cutoff=2.5)
    True
    """

    def __init__(
        self,
        skin: float = 0.3,
        *,
        adaptive: bool = True,
        max_pairs_per_chunk: int = 65536,
    ):
        skin = float(skin)
        if not np.isfinite(skin) or skin <= 0:
            raise ValueError("skin must be finite and positive")
        if (
            not isinstance(max_pairs_per_chunk, (int, np.integer))
            or max_pairs_per_chunk < 1
        ):
            raise ValueError("max_pairs_per_chunk must be a positive integer")
        self.skin = skin
        self.adaptive = bool(adaptive)
        self.max_pairs_per_chunk = int(max_pairs_per_chunk)
        self._lists: dict[tuple[str, float, float], VerletNeighborList] = {}

    def for_interaction(
        self,
        interaction: str,
        cutoff: float,
        *,
        skin: float | None = None,
    ) -> VerletNeighborList:
        """Return the cached list for an interaction label and cutoff."""
        if not isinstance(interaction, str) or not interaction.strip():
            raise ValueError("interaction must be a non-empty string")
        cutoff = float(cutoff)
        selected_skin = self.skin if skin is None else float(skin)
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if not np.isfinite(selected_skin) or selected_skin <= 0:
            raise ValueError("skin must be finite and positive")
        key = (interaction.strip().casefold(), cutoff, selected_skin)
        neighbor_list = self._lists.get(key)
        if neighbor_list is None:
            neighbor_list = VerletNeighborList(
                cutoff,
                selected_skin,
                adaptive=self.adaptive,
                max_pairs_per_chunk=self.max_pairs_per_chunk,
            )
            self._lists[key] = neighbor_list
        return neighbor_list

    def statistics(self) -> dict:
        """Return list statistics grouped by interaction key."""
        return {
            f"{name} (cutoff={cutoff:g}, skin={skin:g})": neighbor_list.statistics()
            for (name, cutoff, skin), neighbor_list in self._lists.items()
        }

    def clear(self) -> None:
        """Forget cached list objects. Potentials already holding a list keep it."""
        self._lists.clear()

    def __len__(self) -> int:
        return len(self._lists)

    def __repr__(self) -> str:
        return f"NeighborListManager(n_lists={len(self)}, skin={self.skin:g})"
