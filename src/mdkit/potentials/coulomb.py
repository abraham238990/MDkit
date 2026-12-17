"""Direct pairwise Coulomb interactions with optional cutoff shifting."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.pair import PairPotential
from mdkit.system.neighbor_list import VerletNeighborList


class Coulomb(PairPotential):
    r"""Coulomb pair potential using the minimum-image convention.

    .. math::
        U_{ij}(r) = k_e q_i q_j / r

    ``system.charges`` supplies the particle charges. The default force-shifted
    cutoff makes both the energy and radial force vanish continuously at
    ``cutoff``. ``shift="energy"`` subtracts only the energy at the cutoff, and
    ``shift="none"`` leaves the pair expression unchanged.

    This is a direct, finite-cutoff pair model, not an Ewald or PME solver. A
    minimum-image sum with ``cutoff=None`` is not a full long-range periodic
    electrostatics treatment. For bulk ionic systems, use a validated long-range
    method before interpreting thermodynamic or structural results. The same
    1/r form is used in 2D and 3D; in 2D it represents the 3D Coulomb law
    restricted to a plane, not the logarithmic interaction of a strictly
    two-dimensional electrostatic field.

    Parameters
    ----------
    coulomb_constant : float
        Electrostatic prefactor ``k_e``. Use 1 in a consistent reduced unit
        system, or the appropriate value for the chosen unit convention.
    cutoff : float or None
        Finite interaction cutoff. ``None`` evaluates all unique pairs.
    shift : {"force", "energy", "none"}
        Cutoff treatment. Defaults to force shifting when a finite cutoff exists.
    neighbor_skin, neighbor_list : optional
        A private Verlet list can be created with ``neighbor_skin`` or a shared
        :class:`~mdkit.system.neighbor_list.VerletNeighborList` can be supplied.
    exclude_bonded, exclusion_depth :
        Exclude pairs separated by at most this many bonds in ``system.topology``.
    """

    def __init__(
        self,
        coulomb_constant: float = 1.0,
        cutoff: float | None = None,
        shift: str = "force",
        neighbor_skin: float | None = None,
        neighbor_list: VerletNeighborList | None = None,
        exclude_bonded: bool = True,
        exclusion_depth: int = 1,
        one_four_scale: float | None = None,
        block_size: int = 256,
    ):
        self.coulomb_constant = float(coulomb_constant)
        if not np.isfinite(self.coulomb_constant) or self.coulomb_constant < 0:
            raise ValueError("coulomb_constant must be finite and non-negative")
        if shift not in ("force", "energy", "none"):
            raise ValueError("shift must be 'force', 'energy', or 'none'")
        if cutoff is None and shift != "none":
            # A shift is defined relative to a finite cutoff.
            shift = "none"
        self.shift = shift
        super().__init__(
            cutoff=cutoff,
            neighbor_skin=neighbor_skin,
            neighbor_list=neighbor_list,
            exclude_bonded=exclude_bonded,
            exclusion_depth=exclusion_depth,
            one_four_scale=one_four_scale,
            block_size=block_size,
        )

    def _charge_products(self, system, i, j):
        charges = np.asarray(system.charges, dtype=float)
        if charges.shape != (system.n_particles,) or not np.all(np.isfinite(charges)):
            raise ValueError("system.charges must contain one finite value per particle")
        return charges[i] * charges[j]

    def pair_energy(self, r, q_i, q_j):
        """Pair energy for distance ``r`` and charges ``q_i`` and ``q_j``."""
        r = np.asarray(r, dtype=float)
        product = np.asarray(q_i, dtype=float) * np.asarray(q_j, dtype=float)
        value = self.coulomb_constant * product / r
        if self.cutoff is not None and self.shift in ("energy", "force"):
            value = value - self.coulomb_constant * product / self.cutoff
        if self.cutoff is not None and self.shift == "force":
            value = value + (
                self.coulomb_constant * product * (r - self.cutoff) / self.cutoff**2
            )
        return value

    def pair_force(self, r, q_i, q_j):
        """Signed radial force magnitude (positive means repulsion)."""
        r = np.asarray(r, dtype=float)
        product = np.asarray(q_i, dtype=float) * np.asarray(q_j, dtype=float)
        value = self.coulomb_constant * product / r**2
        if self.cutoff is not None and self.shift == "force":
            value = value - self.coulomb_constant * product / self.cutoff**2
        return value

    def _pair_energy(self, r, system, i, j):
        products = self._charge_products(system, i, j)
        return self.pair_energy(r, products, 1.0)

    def _pair_force(self, r, system, i, j):
        products = self._charge_products(system, i, j)
        return self.pair_force(r, products, 1.0)

    def metadata(self) -> dict:
        return {
            **super().metadata(),
            "coulomb_constant": self.coulomb_constant,
            "shift": self.shift,
            "charge_source": "ParticleSystem.charges",
        }


CoulombPotential = Coulomb
