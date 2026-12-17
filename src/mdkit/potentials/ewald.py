"""Three-dimensional Ewald summation for neutral periodic charge systems."""

from __future__ import annotations

from itertools import product
from math import erfc as scalar_erfc

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult
from mdkit.potentials.topology_correction import EwaldTopologyCorrection
from mdkit.system.neighbor_list import VerletNeighborList


class Ewald(Potential):
    r"""Classical Ewald summation with a direct reciprocal-space structure factor.

    The method is for neutral, three-dimensional, cubic periodic systems and
    uses conducting (tin-foil) boundary conditions. The real-space term uses
    minimum-image pairs inside ``real_cutoff``; the reciprocal term is summed
    explicitly over integer wave vectors from ``-kmax`` to ``+kmax``.

    This is an Ewald reference implementation, not PME/PPPM: reciprocal-space
    work scales as ``O(N * N_k)`` and is intended for small/medium validation
    systems. It deliberately rejects net-charged cells rather than silently
    introducing an undocumented neutralizing background. Optional topology
    exceptions remove 1-2/1-3 interactions and scale 1-4 interactions through
    analytic corrections to the full periodic pair interaction.
    """

    def __init__(
        self,
        alpha: float = 0.30,
        real_cutoff: float = 4.5,
        kmax: int = 5,
        coulomb_constant: float = 1.0,
        neighbor_skin: float | None = None,
        neighbor_list: VerletNeighborList | None = None,
        exclude_bonded: bool = True,
        exclusion_depth: int = 2,
        one_four_scale: float | None = None,
    ):
        self.alpha = float(alpha)
        self.real_cutoff = float(real_cutoff)
        self.kmax = int(kmax)
        self.coulomb_constant = float(coulomb_constant)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(self.real_cutoff) or self.real_cutoff <= 0:
            raise ValueError("real_cutoff must be finite and positive")
        if not isinstance(kmax, (int, np.integer)) or kmax < 1:
            raise ValueError("kmax must be a positive integer")
        if not np.isfinite(self.coulomb_constant) or self.coulomb_constant < 0:
            raise ValueError("coulomb_constant must be finite and non-negative")
        if neighbor_skin is not None and neighbor_list is not None:
            raise ValueError("supply neighbor_skin or neighbor_list, not both")
        if neighbor_skin is not None:
            self.neighbor_list = VerletNeighborList(self.real_cutoff, neighbor_skin)
        else:
            self.neighbor_list = neighbor_list
        if self.neighbor_list is not None and not isinstance(
            self.neighbor_list, VerletNeighborList
        ):
            raise TypeError("neighbor_list must be a VerletNeighborList")
        if self.neighbor_list is not None and self.neighbor_list.cutoff < self.real_cutoff:
            raise ValueError("neighbor-list cutoff must be >= real_cutoff")
        self._k_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.topology_correction = EwaldTopologyCorrection(
            exclude_bonded=exclude_bonded,
            exclusion_depth=exclusion_depth,
            one_four_scale=one_four_scale,
        )

    def _reciprocal_vectors(self, box_size: float):
        cached = self._k_cache.get(box_size)
        if cached is not None:
            return cached
        # Keep only the current box: NPT volume moves would otherwise grow this cache.
        self._k_cache.clear()
        integer_vectors = np.array(
            [v for v in product(range(-self.kmax, self.kmax + 1), repeat=3) if v != (0, 0, 0)],
            dtype=float,
        )
        k_vectors = (2.0 * np.pi / box_size) * integer_vectors
        k2 = np.einsum("ij,ij->i", k_vectors, k_vectors)
        weights = np.exp(-k2 / (4.0 * self.alpha**2)) / k2
        self._k_cache[box_size] = (k_vectors, weights, k2)
        return k_vectors, weights, k2

    def compute(self, system) -> PotentialResult:
        if system.dim != 3:
            raise ValueError("Ewald currently supports 3D systems only")
        q = np.asarray(system.charges, dtype=float)
        if q.shape != (system.n_particles,) or not np.all(np.isfinite(q)):
            raise ValueError("system.charges must contain one finite value per particle")
        qscale = max(1.0, float(np.sum(np.abs(q))))
        if abs(float(np.sum(q))) > 1e-10 * qscale:
            raise ValueError("Ewald requires a neutral cell (sum of particle charges must be zero)")
        if self.real_cutoff > 0.5 * system.box_size:
            raise ValueError("real_cutoff must be <= box_size/2 for the minimum-image real sum")

        n = system.n_particles
        forces = np.zeros_like(system.positions)
        if self.neighbor_list is None:
            i, j = np.triu_indices(n, k=1)
        else:
            i, j = self.neighbor_list.get_pairs(system, required_cutoff=self.real_cutoff)
        dr = system.minimum_image(system.positions[i] - system.positions[j])
        r2 = np.einsum("ij,ij->i", dr, dr)
        inside_cutoff = r2 < self.real_cutoff**2
        overlap = inside_cutoff & (r2 <= 1e-24) & (q[i] * q[j] != 0.0)
        if np.any(overlap):
            raise ValueError(
                "Ewald real-space interaction is singular for overlapping charged particles"
            )
        inside = inside_cutoff & (r2 > 1e-24)
        i, j, dr, r2 = i[inside], j[inside], dr[inside], r2[inside]
        r = np.sqrt(r2)
        products = q[i] * q[j]
        ar = self.alpha * r
        erfc_values = np.fromiter((scalar_erfc(float(x)) for x in ar), dtype=float, count=ar.size)
        exponential = np.exp(-(ar**2))
        real_energy = self.coulomb_constant * products * erfc_values / r
        real_coeff = self.coulomb_constant * products * (
            erfc_values / (r2 * r) + 2.0 * self.alpha / np.sqrt(np.pi) * exponential / r2
        )
        real_pair_forces = real_coeff[:, None] * dr
        np.add.at(forces, i, real_pair_forces)
        np.add.at(forces, j, -real_pair_forces)
        real_virial = float(np.sum(np.einsum("ij,ij->i", dr, real_pair_forces)))

        volume = system.volume
        k_vectors, weights, k2 = self._reciprocal_vectors(system.box_size)
        phases = system.positions @ k_vectors.T
        phase_factors = np.exp(1j * phases)
        structure = q @ phase_factors
        amplitudes = np.abs(structure) ** 2
        reciprocal_terms = (2.0 * np.pi * self.coulomb_constant / volume) * weights * amplitudes
        reciprocal_energy = float(np.sum(reciprocal_terms))

        imag_factors = np.imag(phase_factors * np.conjugate(structure)[None, :])
        force_kernel = weights[:, None] * k_vectors
        reciprocal_forces = (
            (4.0 * np.pi * self.coulomb_constant / volume)
            * q[:, None]
            * (imag_factors @ force_kernel)
        )
        forces += reciprocal_forces
        reciprocal_virial = float(
            np.sum(reciprocal_terms * (1.0 - k2 / (2.0 * self.alpha**2)))
        )

        self_energy = -self.coulomb_constant * self.alpha / np.sqrt(np.pi) * float(np.dot(q, q))
        energy = float(np.sum(real_energy) + reciprocal_energy + self_energy)
        virial = real_virial + reciprocal_virial
        correction = self.topology_correction.compute(system, q, self.coulomb_constant)
        energy += correction.energy
        forces += correction.forces
        virial += correction.virial
        return PotentialResult(energy, forces, float(virial))

    def metadata(self):
        return {
            "method": "Ewald direct reciprocal sum",
            "alpha": self.alpha,
            "real_cutoff": self.real_cutoff,
            "kmax": self.kmax,
            "coulomb_constant": self.coulomb_constant,
            "boundary_condition": "conducting (tin-foil)",
            "neutralizing_background": False,
            **self.topology_correction.metadata(),
        }


EwaldSummation = Ewald
