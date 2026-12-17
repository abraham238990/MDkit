"""Harmonic bonds between pairs of particles."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class HarmonicBond(Potential):
    r"""Harmonic spring for every bond in ``system.topology``.

    .. math::
        U(r) = \tfrac12 k\,(r - r_0)^2, \qquad
        \vec F_i = -k\,(r - r_0)\,\hat r_{ij}

    Parameters
    ----------
    k, r0 : default force constant (energy / length^2) and rest length. They
        apply to every bond whose own ``k``/``r0`` was left as ``None`` in the
        :class:`~mdkit.system.topology.Topology`; per-bond values always win.

    Notes
    -----
    * Bond lengths use the minimum image convention, so every bond must stay
      shorter than half the box edge. The rest length must therefore be below
      ``box_size / 2`` (checked). A bond stretched beyond that limit would be
      silently folded by the periodic wrap, so use boxes several times larger
      than ``r0`` and a time step that resolves the bonds (the engine warns
      when it does not, see :meth:`max_frequency`).
    * The potential depends only on the topology, so it can coexist with
      :class:`~mdkit.potentials.lennard_jones.LennardJones` through
      ``LennardJones() + HarmonicBond(...)``.
    """

    def __init__(self, k: float | None = None, r0: float | None = None):
        for name, value in (("k", k), ("r0", r0)):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite, non-negative number")
        self.k = None if k is None else float(k)
        self.r0 = None if r0 is None else float(r0)

    # ----------------------------------------------------------- single bond
    @staticmethod
    def pair_energy(r, k, r0):
        """U(r) = k (r - r0)^2 / 2."""
        return 0.5 * k * (np.asarray(r, dtype=float) - r0) ** 2

    @staticmethod
    def pair_force(r, k, r0):
        """Radial force F(r) = -dU/dr = -k (r - r0) (positive = repulsive)."""
        return -k * (np.asarray(r, dtype=float) - r0)

    # ---------------------------------------------------------------- system
    def _topology(self, system):
        topo = system.topology
        if topo is None:
            raise ValueError(
                "HarmonicBond needs bonds: attach a Topology with system.topology = ..."
            )
        return topo

    def parameters(self, system) -> tuple[np.ndarray, np.ndarray]:
        """Effective per-bond ``(k, r0)`` after applying this potential's defaults."""
        topo = self._topology(system)
        k = np.where(np.isnan(topo.k), np.nan if self.k is None else self.k, topo.k)
        r0 = np.where(np.isnan(topo.r0), np.nan if self.r0 is None else self.r0, topo.r0)
        if np.any(np.isnan(k)) or np.any(np.isnan(r0)):
            raise ValueError(
                "some bonds have no k or r0: set them on the bonds or pass defaults "
                "to HarmonicBond(k=..., r0=...)"
            )
        return k, r0

    def compute(self, system) -> PotentialResult:
        topo = self._topology(system)
        pos = system.positions
        forces = np.zeros_like(pos)
        if topo.n_bonds == 0:
            return PotentialResult(0.0, forces, 0.0)

        i, j = topo.pairs[:, 0], topo.pairs[:, 1]
        k, r0 = self.parameters(system)
        if np.any(r0 >= system.box_size / 2):
            raise ValueError(
                f"bond rest length ({r0.max():.3f}) must be smaller than box_size/2 "
                f"({system.box_size / 2:.3f}) for the minimum image convention"
            )
        dr = system.minimum_image(pos[i] - pos[j])
        r = np.sqrt(np.einsum("ij,ij->i", dr, dr))

        stretch = r - r0
        coeff = -k * stretch / np.where(r > 0, r, 1.0)  # force on i = coeff * dr_ij
        pair_force = coeff[:, None] * dr
        n = system.n_particles
        for d in range(system.dim):
            forces[:, d] = np.bincount(i, pair_force[:, d], n) - np.bincount(j, pair_force[:, d], n)
        energy = 0.5 * float(np.sum(k * stretch**2))
        virial = float(np.sum(coeff * r * r))  # sum r_ij . F_ij = -sum k (r - r0) r
        return PotentialResult(energy, forces, virial)

    # -------------------------------------------------------------- stability
    def max_frequency(self, system) -> float | None:
        """Upper bound of the fastest bond vibration (angular frequency).

        Gershgorin bound on the mass-weighted bond stiffness matrix:
        ``omega^2 <= max_i [ sum_b k_b/m_i + sum_b k_b/sqrt(m_i m_j) ]`` over the bonds
        ``b = (i, j)`` of particle ``i``. It is exact for equal masses in a
        dimer (``sqrt(2k/m)``) and for a long uniform chain (``sqrt(4k/m)``) and
        slightly conservative for unequal masses.
        """
        topo = system.topology
        if topo is None or topo.n_bonds == 0:
            return None
        k, _ = self.parameters(system)
        i, j = topo.pairs[:, 0], topo.pairs[:, 1]
        m = system.masses
        cross = k / np.sqrt(m[i] * m[j])
        row = np.zeros(system.n_particles)
        np.add.at(row, i, k / m[i] + cross)
        np.add.at(row, j, k / m[j] + cross)
        return float(np.sqrt(np.max(row)))

    def metadata(self) -> dict:
        return {"default_k": self.k, "default_r0": self.r0}
