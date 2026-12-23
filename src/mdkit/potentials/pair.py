"""Shared machinery for finite- and infinite-range pair potentials."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult
from mdkit.system.neighbor_list import VerletNeighborList


class PairPotential(Potential):
    """Base class for central pair interactions evaluated with minimum images."""

    def __init__(
        self,
        cutoff: float | None = None,
        neighbor_skin: float | None = None,
        neighbor_list: VerletNeighborList | None = None,
        exclude_bonded: bool = True,
        exclusion_depth: int = 1,
        one_four_scale: float | None = None,
        block_size: int = 256,
    ):
        self.cutoff = None if cutoff is None else float(cutoff)
        if self.cutoff is not None and (
            not np.isfinite(self.cutoff) or self.cutoff <= 0
        ):
            raise ValueError("cutoff must be finite and positive, or None")
        if neighbor_skin is not None and neighbor_list is not None:
            raise ValueError("pass neighbor_skin or neighbor_list, not both")
        if neighbor_skin is not None:
            if self.cutoff is None:
                raise ValueError("neighbor_skin requires a finite cutoff")
            neighbor_list = VerletNeighborList(self.cutoff, neighbor_skin)
        if neighbor_list is not None:
            if not isinstance(neighbor_list, VerletNeighborList):
                raise TypeError("neighbor_list must be a VerletNeighborList")
            if self.cutoff is None:
                raise ValueError("neighbor_list requires a finite potential cutoff")
            if self.cutoff > neighbor_list.cutoff:
                raise ValueError(
                    "potential cutoff cannot exceed the neighbor-list cutoff"
                )

        if not isinstance(exclusion_depth, (int, np.integer)) or exclusion_depth < 1:
            raise ValueError("exclusion_depth must be a positive integer")
        self.neighbor_list = neighbor_list
        self.neighbor_skin = None if neighbor_list is None else neighbor_list.skin
        self.exclude_bonded = bool(exclude_bonded)
        self.exclusion_depth = int(exclusion_depth)
        if one_four_scale is not None and (
            not np.isfinite(one_four_scale) or one_four_scale < 0
        ):
            raise ValueError("one_four_scale must be finite and non-negative")
        self.one_four_scale = None if one_four_scale is None else float(one_four_scale)
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.block_size = int(block_size)
        self._exclusion_cache = None
        self._one_four_cache = None

    @property
    def n_rebuilds(self) -> int:
        """Number of builds performed by the attached neighbor list."""
        return 0 if self.neighbor_list is None else self.neighbor_list.n_rebuilds

    def _candidate_pairs(self, system):
        if self.neighbor_list is not None:
            return self.neighbor_list.get_pairs(system, self.cutoff)
        return np.triu_indices(system.n_particles, k=1)

    def _excluded_keys(self, system):
        topology = system.topology if self.exclude_bonded else None
        if topology is None or topology.n_bonds == 0:
            return None
        depth = max(2, self.exclusion_depth) if self.one_four_scale is not None else self.exclusion_depth
        key = (id(topology), topology.version, system.n_particles, depth)
        if self._exclusion_cache is None or self._exclusion_cache[0] != key:
            pairs = topology.excluded_pairs(depth)
            keys = pairs[:, 0] * system.n_particles + pairs[:, 1]
            self._exclusion_cache = (key, np.sort(keys))
        return self._exclusion_cache[1]

    def _one_four_keys(self, system):
        topology = system.topology if self.exclude_bonded and self.one_four_scale is not None else None
        if topology is None or topology.n_bonds == 0:
            return None
        key = (id(topology), topology.version, system.n_particles)
        if self._one_four_cache is None or self._one_four_cache[0] != key:
            pairs = topology.one_four_pairs
            pair_keys = pairs[:, 0] * system.n_particles + pairs[:, 1]
            self._one_four_cache = (key, np.sort(pair_keys))
        return self._one_four_cache[1]

    def _pair_energy(self, r, system, i, j):
        raise NotImplementedError

    def _pair_force(self, r, system, i, j):
        """Return signed radial force magnitude, positive when repulsive."""
        raise NotImplementedError

    def _candidate_pair_blocks(self, system):
        if self.neighbor_list is not None:
            yield self.neighbor_list.get_pairs(system, self.cutoff)
            return
        n = system.n_particles
        for start in range(0, n - 1, self.block_size):
            rows = np.arange(start, min(n - 1, start + self.block_size), dtype=np.intp)
            cols = np.arange(n, dtype=np.intp)
            row_grid = np.broadcast_to(rows[:, None], (rows.size, n))
            col_grid = np.broadcast_to(cols[None, :], (rows.size, n))
            upper = col_grid > row_grid
            yield row_grid[upper], col_grid[upper]

    def compute(self, system) -> PotentialResult:
        n = system.n_particles
        forces = np.zeros_like(system.positions)
        if n < 2:
            return PotentialResult(0.0, forces, 0.0)
        if self.cutoff is not None and self.cutoff > system.minimum_image_radius + 1e-12:
            raise ValueError(
                f"cutoff ({self.cutoff}) must be <= the unique-image radius "
                f"(box_size/2 for cubic cells; current value {system.minimum_image_radius:.6g})"
            )

        excluded = self._excluded_keys(system)
        one_four = self._one_four_keys(system)
        total_energy = 0.0
        total_virial = 0.0
        for i, j in self._candidate_pair_blocks(system):
            if i.size == 0:
                continue
            displacement = system.minimum_image(system.positions[i] - system.positions[j])
            distance2 = np.einsum("ij,ij->i", displacement, displacement)
            mask = distance2 > 0.0
            if self.cutoff is not None:
                mask &= distance2 < self.cutoff**2
            pair_keys = i * n + j
            if excluded is not None and excluded.size and np.any(mask):
                candidates = pair_keys[mask]
                locations = np.searchsorted(excluded, candidates)
                in_range = locations < excluded.size
                is_excluded = np.zeros(candidates.size, dtype=bool)
                is_excluded[in_range] = excluded[locations[in_range]] == candidates[in_range]
                selected = np.flatnonzero(mask)
                mask[selected[is_excluded]] = False
            if not np.any(mask):
                continue
            i_sel, j_sel = i[mask], j[mask]
            displacement = displacement[mask]
            distance = np.sqrt(distance2[mask])
            if np.any(distance <= 1e-12):
                raise ValueError("pair potentials are undefined for overlapping particles")
            energy = np.asarray(self._pair_energy(distance, system, i_sel, j_sel), dtype=float)
            radial_force = np.asarray(self._pair_force(distance, system, i_sel, j_sel), dtype=float)
            scales = np.ones(distance.shape, dtype=float)
            if one_four is not None and one_four.size:
                keys = i_sel * n + j_sel
                locations = np.searchsorted(one_four, keys)
                valid = locations < one_four.size
                is_one_four = np.zeros(keys.size, dtype=bool)
                is_one_four[valid] = one_four[locations[valid]] == keys[valid]
                scales[is_one_four] = self.one_four_scale
            energy *= scales
            radial_force *= scales
            pair_forces = (radial_force / distance)[:, None] * displacement
            np.add.at(forces, i_sel, pair_forces)
            np.add.at(forces, j_sel, -pair_forces)
            total_energy += float(np.sum(energy))
            total_virial += float(np.einsum("ij,ij->", displacement, pair_forces))
        return PotentialResult(total_energy, forces, total_virial)

    def metadata(self) -> dict:
        return {
            "cutoff": self.cutoff,
            "neighbor_skin": self.neighbor_skin,
            "neighbor_list_cutoff": (
                None if self.neighbor_list is None else self.neighbor_list.cutoff
            ),
            "exclude_bonded": self.exclude_bonded,
            "exclusion_depth": self.exclusion_depth,
            "one_four_scale": self.one_four_scale,
            "direct_block_size": self.block_size,
        }
