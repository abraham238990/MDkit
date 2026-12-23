"""Particle-Mesh Ewald (PME) electrostatics for 3D periodic systems.

The reciprocal-space structure factor is evaluated on a cardinal B-spline
charge mesh and transformed with NumPy FFTs. Forces are obtained by
differentiating the mesh energy with respect to the particle assignment
weights, so the reported force is the exact derivative of the discretized
mesh energy (up to floating-point round-off).

This is a compact reference PME implementation, not a replacement for the
highly optimized implementations in established MD engines. Neutral cells are
the default; a uniform neutralizing background and a spherical finite-dielectric
surface correction can be requested explicitly.
"""

from __future__ import annotations

from itertools import product
from math import erfc as scalar_erfc

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult
from mdkit.potentials.electrostatics_common import (
    correction_metadata,
    macroscopic_corrections,
    normalize_surface_dielectric,
    validate_charges,
)
from mdkit.potentials.topology_correction import EwaldTopologyCorrection
from mdkit.system.neighbor_list import VerletNeighborList


class ParticleMeshEwald(Potential):
    r"""Particle-Mesh Ewald electrostatics for 3D periodic cells.

    Parameters
    ----------
    alpha : Ewald splitting parameter.
    real_cutoff : real-space Ewald cutoff (must be <= the unique-image radius).
    mesh : integer or 3-tuple, number of grid points per axis.
    order : cardinal B-spline assignment order. Currently 4 is supported.
    coulomb_constant : Coulomb prefactor in the selected unit system.
    neighbor_skin, neighbor_list : optional shared Verlet list for real space.
    exclude_bonded, exclusion_depth : apply graph-based intramolecular exclusions.
    one_four_scale : optional scale applied to pairs at graph distance three.

    Notes
    -----
    PME reduces reciprocal work from an explicit O(N * N_k) structure-factor
    sum to charge assignment + 3D FFTs. Topological exceptions are applied as
    analytic minimum-image corrections to the total periodic pair interaction.
    Orthorhombic and triclinic cells are handled in fractional mesh coordinates
    and with the corresponding reciprocal lattice. A uniform neutralizing
    background and a spherical finite-dielectric surface correction are optional.
    """

    def __init__(
        self,
        alpha: float = 0.30,
        real_cutoff: float = 4.5,
        mesh: int | tuple[int, int, int] = 32,
        order: int = 4,
        coulomb_constant: float = 1.0,
        neighbor_skin: float | None = None,
        neighbor_list: VerletNeighborList | None = None,
        exclude_bonded: bool = True,
        exclusion_depth: int = 2,
        one_four_scale: float | None = None,
        neutralizing_background: bool = False,
        surface_dielectric: float | str = "tin-foil",
    ):
        self.alpha = float(alpha)
        self.real_cutoff = float(real_cutoff)
        self.mesh = (int(mesh),) * 3 if isinstance(mesh, (int, np.integer)) else tuple(mesh)
        self.order = int(order)
        self.coulomb_constant = float(coulomb_constant)
        self.neutralizing_background = bool(neutralizing_background)
        self.surface_dielectric = normalize_surface_dielectric(surface_dielectric)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(self.real_cutoff) or self.real_cutoff <= 0:
            raise ValueError("real_cutoff must be finite and positive")
        if len(self.mesh) != 3 or any(
            not isinstance(m, (int, np.integer)) or m < 8 for m in self.mesh
        ):
            raise ValueError("mesh must contain three integers >= 8")
        if self.order != 4:
            raise ValueError(
                "only fourth-order cardinal B-spline assignment is currently supported"
            )
        if not np.isfinite(self.coulomb_constant) or self.coulomb_constant < 0:
            raise ValueError("coulomb_constant must be finite and non-negative")
        if neighbor_skin is not None and neighbor_list is not None:
            raise ValueError("supply neighbor_skin or neighbor_list, not both")
        if neighbor_skin is not None:
            neighbor_list = VerletNeighborList(self.real_cutoff, neighbor_skin)
        if neighbor_list is not None and not isinstance(neighbor_list, VerletNeighborList):
            raise TypeError("neighbor_list must be a VerletNeighborList")
        if neighbor_list is not None and neighbor_list.cutoff < self.real_cutoff:
            raise ValueError("neighbor-list cutoff must be >= real_cutoff")
        self.neighbor_list = neighbor_list
        self._mesh_cache: dict[
            tuple[bytes, tuple[int, int, int], float], tuple[np.ndarray, ...]
        ] = {}
        self.topology_correction = EwaldTopologyCorrection(
            exclude_bonded=exclude_bonded,
            exclusion_depth=exclusion_depth,
            one_four_scale=one_four_scale,
        )

    @staticmethod
    def _assignment_weights(fraction: np.ndarray):
        t = fraction
        weights = np.stack(
            (
                (1.0 - t) ** 3 / 6.0,
                (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
                (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
                t**3 / 6.0,
            ),
            axis=2,
        )
        derivatives = np.stack(
            (
                -0.5 * (1.0 - t) ** 2,
                1.5 * t**2 - 2.0 * t,
                -1.5 * t**2 + t + 0.5,
                0.5 * t**2,
            ),
            axis=2,
        )
        return weights, derivatives

    def _influence(self, box_matrix: np.ndarray):
        box_key = np.ascontiguousarray(box_matrix, dtype=float).tobytes()
        key = (box_key, self.mesh, self.alpha)
        cached = self._mesh_cache.get(key)
        if cached is not None:
            return cached
        self._mesh_cache.clear()
        frequencies = [np.fft.fftfreq(m) * m for m in self.mesh]
        mx, my, mz = np.meshgrid(*frequencies, indexing="ij")
        integer_grid = np.stack((mx, my, mz), axis=-1)
        reciprocal_grid = 2.0 * np.pi * (integer_grid @ np.linalg.inv(box_matrix))
        kx, ky, kz = (reciprocal_grid[..., axis] for axis in range(3))
        k2 = kx * kx + ky * ky + kz * kz
        # Fourier transform of the fourth-order cardinal B-spline assignment.
        deconvolution = (
            np.sinc(mx / self.mesh[0]) ** self.order
            * np.sinc(my / self.mesh[1]) ** self.order
            * np.sinc(mz / self.mesh[2]) ** self.order
        )
        influence = np.zeros(self.mesh, dtype=float)
        nonzero = k2 > 0.0
        influence[nonzero] = (
            np.exp(-k2[nonzero] / (4.0 * self.alpha**2))
            / (k2[nonzero] * deconvolution[nonzero] ** 2)
        )
        result = (influence, kx, ky, kz)
        self._mesh_cache[key] = result
        return result

    def _assign_charges(self, positions: np.ndarray, charges: np.ndarray, box_matrix: np.ndarray):
        fractional = positions @ np.linalg.inv(box_matrix).T
        fractional -= np.floor(fractional)
        scaled = fractional * np.asarray(self.mesh, dtype=float)[None, :]
        base = np.floor(scaled).astype(np.intp)
        frac = scaled - base
        weights, derivatives = self._assignment_weights(frac)
        grid = np.zeros(self.mesh, dtype=float)
        indices = [
            (base[:, axis, None] + np.arange(4)[None, :] - 1) % self.mesh[axis]
            for axis in range(3)
        ]
        # Fourth-order assignment: 4^3 contributions per particle.
        for a, b, c in product(range(4), repeat=3):
            np.add.at(
                grid,
                (indices[0][:, a], indices[1][:, b], indices[2][:, c]),
                charges * weights[:, 0, a] * weights[:, 1, b] * weights[:, 2, c],
            )
        return grid, indices, weights, derivatives

    def _reciprocal(self, system, charges):
        volume = system.volume
        box_matrix = system.box_matrix
        influence, kx, ky, kz = self._influence(box_matrix)
        grid, indices, weights, derivatives = self._assign_charges(
            system.positions, charges, box_matrix
        )
        rho_k = np.fft.fftn(grid)
        reciprocal_terms = (
            2.0 * np.pi * self.coulomb_constant / volume
        ) * influence * (rho_k.real**2 + rho_k.imag**2)
        reciprocal_energy = float(np.sum(reciprocal_terms))
        k2 = kx * kx + ky * ky + kz * kz
        reciprocal_virial = float(
            np.sum(reciprocal_terms * (1.0 - k2 / (2.0 * self.alpha**2)))
        )

        # dU/d(grid charge) is the mesh electrostatic potential.
        mesh_potential = (
            4.0 * np.pi * self.coulomb_constant / volume
        ) * np.prod(self.mesh) * np.fft.ifftn(influence * rho_k).real

        fractional_forces = np.zeros_like(system.positions)
        mesh_scale = np.asarray(self.mesh, dtype=float)
        # Differentiate the same assignment function used to deposit charges.
        # First obtain force components in fractional coordinates; transform
        # them back to Cartesian coordinates after the mesh sum.
        for a, b, c in product(range(4), repeat=3):
            ix, iy, iz = indices[0][:, a], indices[1][:, b], indices[2][:, c]
            phi = mesh_potential[ix, iy, iz]
            wx, wy, wz = weights[:, 0, a], weights[:, 1, b], weights[:, 2, c]
            dx, dy, dz = derivatives[:, 0, a], derivatives[:, 1, b], derivatives[:, 2, c]
            fractional_forces[:, 0] -= charges * phi * dx * wy * wz * mesh_scale[0]
            fractional_forces[:, 1] -= charges * phi * wx * dy * wz * mesh_scale[1]
            fractional_forces[:, 2] -= charges * phi * wx * wy * dz * mesh_scale[2]
        forces = fractional_forces @ np.linalg.inv(box_matrix)
        return reciprocal_energy, forces, reciprocal_virial

    def _real_space(self, system, charges):
        n = system.n_particles
        if self.neighbor_list is None:
            i, j = np.triu_indices(n, k=1)
        else:
            i, j = self.neighbor_list.get_pairs(system, required_cutoff=self.real_cutoff)
        dr = system.minimum_image(system.positions[i] - system.positions[j])
        r2 = np.einsum("ij,ij->i", dr, dr)
        inside = (r2 < self.real_cutoff**2) & (r2 > 1e-24)
        overlap = (r2 < self.real_cutoff**2) & (r2 <= 1e-24) & (charges[i] * charges[j] != 0.0)
        if np.any(overlap):
            raise ValueError(
                "PME real-space interaction is singular for overlapping charged particles"
            )
        i, j, dr, r2 = i[inside], j[inside], dr[inside], r2[inside]
        if r2.size == 0:
            return 0.0, np.zeros_like(system.positions), 0.0
        r = np.sqrt(r2)
        qq = charges[i] * charges[j]
        ar = self.alpha * r
        erfc_values = np.fromiter((scalar_erfc(float(v)) for v in ar), dtype=float, count=ar.size)
        exponential = np.exp(-(ar**2))
        prefactor = self.coulomb_constant * qq
        energy = prefactor * erfc_values / r
        coeff = prefactor * (
            erfc_values / (r2 * r)
            + 2.0 * self.alpha / np.sqrt(np.pi) * exponential / r2
        )
        pair_forces = coeff[:, None] * dr
        forces = np.zeros_like(system.positions)
        np.add.at(forces, i, pair_forces)
        np.add.at(forces, j, -pair_forces)
        virial = float(np.sum(np.einsum("ij,ij->i", dr, pair_forces)))
        return float(np.sum(energy)), forces, virial

    def compute(self, system) -> PotentialResult:
        if system.dim != 3:
            raise ValueError("PME currently supports 3D systems only")
        q, _, _ = validate_charges(
            system.charges, system.n_particles, self.neutralizing_background
        )
        if self.real_cutoff > system.minimum_image_radius + 1e-12:
            raise ValueError(
                "real_cutoff must be <= the unique-image radius "
                "(box_size/2 for cubic cells)"
            )
        real_energy, real_forces, real_virial = self._real_space(system, q)
        reciprocal_energy, reciprocal_forces, reciprocal_virial = self._reciprocal(system, q)
        self_energy = -self.coulomb_constant * self.alpha / np.sqrt(np.pi) * float(np.dot(q, q))
        energy = real_energy + reciprocal_energy + self_energy
        forces = real_forces + reciprocal_forces
        # Under uniform scaling the fractional coordinates, and therefore the
        # mesh-assigned structure factor, remain invariant. The reciprocal
        # virial consequently has the same analytic kernel as direct Ewald.
        virial = real_virial + reciprocal_virial
        correction = self.topology_correction.compute(system, q, self.coulomb_constant)
        energy += correction.energy
        forces += correction.forces
        virial += correction.virial
        macro_energy, macro_forces, macro_virial = macroscopic_corrections(
            system,
            q,
            coulomb_constant=self.coulomb_constant,
            alpha=self.alpha,
            neutralizing_background=self.neutralizing_background,
            surface_dielectric=self.surface_dielectric,
        )
        energy += macro_energy
        forces += macro_forces
        virial += macro_virial
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {
            "method": "Particle-Mesh Ewald (PME)",
            "alpha": self.alpha,
            "real_cutoff": self.real_cutoff,
            "mesh": list(self.mesh),
            "assignment_order": self.order,
            "coulomb_constant": self.coulomb_constant,
            "boundary_condition": "conducting (tin-foil)" if not np.isfinite(self.surface_dielectric) else "spherical finite-dielectric",
            **correction_metadata(self.neutralizing_background, self.surface_dielectric),
            **self.topology_correction.metadata(),
        }



class ParticleParticleParticleMesh(ParticleMeshEwald):
    r"""Particle-particle particle-mesh (PPPM) electrostatics.

    PPPM uses the same Ewald real-space term, cardinal B-spline charge
    assignment, reciprocal influence function, and mesh energy as :class:`PME`.
    Its mesh forces are evaluated with spectral ``ik`` differentiation of the
    reciprocal potential, followed by B-spline interpolation to particles.
    This provides an alternative force evaluation whose accuracy can be
    checked against direct Ewald and PME by increasing the mesh resolution.

    The method supports 3D orthorhombic and triclinic cells. The same optional
    neutralizing-background and spherical surface corrections as PME apply.
    """

    def _reciprocal(self, system, charges):
        volume = system.volume
        box_matrix = system.box_matrix
        influence, kx, ky, kz = self._influence(box_matrix)
        grid, indices, weights, _ = self._assign_charges(
            system.positions, charges, box_matrix
        )
        rho_k = np.fft.fftn(grid)
        amplitude2 = rho_k.real**2 + rho_k.imag**2
        reciprocal_terms = (
            2.0 * np.pi * self.coulomb_constant / volume
        ) * influence * amplitude2
        reciprocal_energy = float(np.sum(reciprocal_terms))
        k2 = kx * kx + ky * ky + kz * kz
        reciprocal_virial = float(
            np.sum(reciprocal_terms * (1.0 - k2 / (2.0 * self.alpha**2)))
        )

        # Differentiate the reciprocal potential in Cartesian k-space.
        # Multiplication by i*k in Fourier space is the spectral derivative.
        mesh_scale = float(np.prod(self.mesh))
        prefactor = 4.0 * np.pi * self.coulomb_constant / volume * mesh_scale
        gradients = [
            prefactor * np.fft.ifftn(1j * component * influence * rho_k).real
            for component in (kx, ky, kz)
        ]

        forces = np.zeros_like(system.positions)
        for a, b, c in product(range(4), repeat=3):
            ix = indices[0][:, a]
            iy = indices[1][:, b]
            iz = indices[2][:, c]
            assignment = weights[:, 0, a] * weights[:, 1, b] * weights[:, 2, c]
            for axis in range(3):
                forces[:, axis] -= charges * assignment * gradients[axis][ix, iy, iz]

        return reciprocal_energy, forces, reciprocal_virial

    def metadata(self):
        details = super().metadata()
        details["method"] = "Particle-Particle Particle-Mesh (PPPM, ik differentiation)"
        details["force_interpolation"] = "spectral ik differentiation + B-spline interpolation"
        return details


PME = ParticleMeshEwald
PPPM = ParticleParticleParticleMesh
