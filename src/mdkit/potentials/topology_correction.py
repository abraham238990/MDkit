"""Topological exception corrections for periodic Ewald electrostatics."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import PotentialResult


class EwaldTopologyCorrection:
    r"""Apply molecular exclusions/scaling to the full Ewald pair interaction.

    Ewald/PME/PPPM calculate the periodic Coulomb interaction for every charge pair.
    For a topological exception with scale ``s``, the correction

    ``(s - 1) * k_e * q_i * q_j / r_ij``

    changes the minimum-image intramolecular direct interaction from its
    unscaled value to ``s`` times that value while leaving periodic image
    contributions intact.  This is the standard pair-exception correction for
    conducting-boundary Ewald electrostatics.

    The correction is deliberately separate from the real-space neighbour
    list: exceptions are evaluated even when their minimum-image separation is
    beyond the real-space cutoff, because the reciprocal contribution is
    long-ranged.
    """

    def __init__(
        self,
        *,
        exclude_bonded: bool = True,
        exclusion_depth: int = 2,
        one_four_scale: float | None = None,
    ):
        if not isinstance(exclusion_depth, (int, np.integer)) or exclusion_depth < 1:
            raise ValueError("exclusion_depth must be a positive integer")
        if one_four_scale is not None and (
            not np.isfinite(one_four_scale) or float(one_four_scale) < 0.0
        ):
            raise ValueError("one_four_scale must be finite and non-negative")
        self.exclude_bonded = bool(exclude_bonded)
        self.exclusion_depth = int(exclusion_depth)
        self.one_four_scale = (
            None if one_four_scale is None else float(one_four_scale)
        )
        self._cache_key = None
        self._pairs = np.empty((0, 2), dtype=np.intp)
        self._scales = np.empty(0, dtype=float)

    def _exceptions(self, system):
        topology = system.topology if self.exclude_bonded else None
        if topology is None or topology.n_bonds == 0:
            self._cache_key = None
            self._pairs = np.empty((0, 2), dtype=np.intp)
            self._scales = np.empty(0, dtype=float)
            return self._pairs, self._scales

        depth = (
            max(2, self.exclusion_depth)
            if self.one_four_scale is not None
            else self.exclusion_depth
        )
        key = (id(topology), topology.version, system.n_particles, depth, self.one_four_scale)
        if key == self._cache_key:
            return self._pairs, self._scales

        excluded = topology.excluded_pairs(depth)
        scale_by_key: dict[int, float] = {
            int(i) * system.n_particles + int(j): 0.0 for i, j in excluded
        }
        if self.one_four_scale is not None:
            for i, j in topology.one_four_pairs:
                pair_key = int(i) * system.n_particles + int(j)
                # An explicit exclusion takes precedence over a 1-4 scaling.
                scale_by_key.setdefault(pair_key, self.one_four_scale)

        if scale_by_key:
            keys = np.fromiter(sorted(scale_by_key), dtype=np.int64)
            self._pairs = np.column_stack(
                (keys // system.n_particles, keys % system.n_particles)
            ).astype(np.intp, copy=False)
            self._scales = np.fromiter(
                (scale_by_key[int(key)] for key in keys), dtype=float, count=keys.size
            )
        else:
            self._pairs = np.empty((0, 2), dtype=np.intp)
            self._scales = np.empty(0, dtype=float)
        self._cache_key = key
        return self._pairs, self._scales

    def compute(self, system, charges: np.ndarray, coulomb_constant: float) -> PotentialResult:
        pairs, scales = self._exceptions(system)
        forces = np.zeros_like(system.positions)
        if pairs.size == 0 or coulomb_constant == 0.0:
            return PotentialResult(0.0, forces, 0.0)

        i, j = pairs.T
        dr = system.minimum_image(system.positions[i] - system.positions[j])
        r2 = np.einsum("ij,ij->i", dr, dr)
        charge_products = charges[i] * charges[j]
        active = (scales != 1.0) & (charge_products != 0.0)
        if np.any(active & (r2 <= 1e-24)):
            raise ValueError(
                "Ewald topological correction is singular for overlapping charged particles"
            )
        if not np.any(active):
            return PotentialResult(0.0, forces, 0.0)

        i, j = i[active], j[active]
        dr, r2 = dr[active], r2[active]
        delta_scale = scales[active] - 1.0
        prefactor = coulomb_constant * charge_products[active] * delta_scale
        r = np.sqrt(r2)
        pair_energy = prefactor / r
        pair_forces = (prefactor / (r2 * r))[:, None] * dr
        np.add.at(forces, i, pair_forces)
        np.add.at(forces, j, -pair_forces)
        virial = float(np.sum(pair_energy))
        return PotentialResult(float(np.sum(pair_energy)), forces, virial)

    def metadata(self) -> dict:
        return {
            "exclude_bonded": self.exclude_bonded,
            "exclusion_depth": self.exclusion_depth,
            "one_four_scale": self.one_four_scale,
            "exception_correction": "(scale - 1) * k_e * q_i * q_j / r_minimum_image",
        }
