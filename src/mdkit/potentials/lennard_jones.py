"""Lennard-Jones potential with optional cutoff and energy shift."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class LennardJones(Potential):
    r"""U(r) = 4 eps [ (sigma/r)^12 - (sigma/r)^6 ].

    Parameters
    ----------
    epsilon, sigma : well depth and length scale.
    cutoff : interaction cutoff r_c (default 2.5 sigma). ``None`` disables truncation.
    shift : if True (default) the energy is shifted so that U(r_c) = 0,
        which makes the truncated energy continuous. Forces are not altered.

    Notes
    -----
    Pair distances use the minimum image convention, so the cutoff must not
    exceed half the box edge. The O(N^2) evaluation is fully vectorized with NumPy.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        sigma: float = 1.0,
        cutoff: float | None = 2.5,
        shift: bool = True,
    ):
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        self.cutoff = None if cutoff is None else float(cutoff)
        self.shift = bool(shift) and self.cutoff is not None
        self._u_shift = self.pair_energy(self.cutoff) if self.shift else 0.0

    # ----------------------------------------------------------- pair functions
    def pair_energy(self, r):
        """Unshifted pair energy U(r)."""
        sr6 = (self.sigma / np.asarray(r, dtype=float)) ** 6
        return 4.0 * self.epsilon * (sr6**2 - sr6)

    def pair_force(self, r):
        """Radial force F(r) = -dU/dr (positive = repulsive)."""
        r = np.asarray(r, dtype=float)
        sr6 = (self.sigma / r) ** 6
        return 24.0 * self.epsilon * (2.0 * sr6**2 - sr6) / r

    # ------------------------------------------------------------------ system
    def compute(self, system) -> PotentialResult:
        if self.cutoff is not None and self.cutoff > system.box_size / 2:
            raise ValueError(
                f"cutoff ({self.cutoff}) must be <= box_size/2 ({system.box_size / 2:.3f})"
            )

        pos = system.positions
        dr = system.minimum_image(pos[:, None, :] - pos[None, :, :])
        r2 = np.einsum("ijk,ijk->ij", dr, dr)
        np.fill_diagonal(r2, np.inf)

        mask = np.isfinite(r2)  # excludes the i == j diagonal
        if self.cutoff is not None:
            mask &= r2 < self.cutoff**2
        inv_r2 = np.where(mask, 1.0 / r2, 0.0)
        sr6 = (self.sigma**2 * inv_r2) ** 3

        # F_ij vector = 24 eps (2 sr12 - sr6) / r^2 * dr_ij
        coeff = 24.0 * self.epsilon * (2.0 * sr6**2 - sr6) * inv_r2
        forces = np.einsum("ij,ijk->ik", coeff, dr)

        pair_u = 4.0 * self.epsilon * (sr6**2 - sr6) - np.where(mask, self._u_shift, 0.0)
        energy = 0.5 * float(np.sum(np.where(mask, pair_u, 0.0)))
        # virial = sum_{i<j} r_ij . F_ij = 0.5 * sum_{i!=j} coeff * r^2
        virial = 0.5 * float(np.sum(coeff * np.where(mask, r2, 0.0)))
        return PotentialResult(energy, forces, virial)
