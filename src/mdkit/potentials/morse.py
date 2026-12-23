"""Morse pair potential for anharmonic bond-like interactions."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.pair import PairPotential
from mdkit.system.neighbor_list import VerletNeighborList


class Morse(PairPotential):
    r"""Morse potential evaluated between all pairs or within a cutoff.

    .. math::
        U(r) = D_e [1 - e^{-a(r-r_e)}]^2 - D_e

    It has a minimum ``-D_e`` at ``r_e`` and approaches zero for large ``r``.
    It can model anharmonic pair interactions and bond dissociation, although
    this implementation applies it to all eligible pairs rather than storing a
    separate per-bond Morse topology.
    """

    def __init__(
        self,
        depth: float = 1.0,
        alpha: float = 2.0,
        r_e: float = 1.0,
        cutoff: float | None = None,
        shift: bool = False,
        neighbor_skin: float | None = None,
        neighbor_list: VerletNeighborList | None = None,
        exclude_bonded: bool = False,
        exclusion_depth: int = 1,
    ):
        self.depth = float(depth)
        self.alpha = float(alpha)
        self.r_e = float(r_e)
        if not np.isfinite(self.depth) or self.depth <= 0:
            raise ValueError("depth must be finite and positive")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(self.r_e) or self.r_e <= 0:
            raise ValueError("r_e must be finite and positive")
        self.shift = bool(shift) and cutoff is not None
        super().__init__(
            cutoff=cutoff,
            neighbor_skin=neighbor_skin,
            neighbor_list=neighbor_list,
            exclude_bonded=exclude_bonded,
            exclusion_depth=exclusion_depth,
        )
        self._u_shift = float(self._raw_energy(self.cutoff)) if self.shift else 0.0

    def _raw_energy(self, r):
        exponential = np.exp(-self.alpha * (np.asarray(r, dtype=float) - self.r_e))
        return self.depth * (1.0 - exponential) ** 2 - self.depth

    def pair_energy(self, r):
        """Unshifted Morse pair energy."""
        value = self._raw_energy(r)
        return value - self._u_shift

    def pair_force(self, r):
        """Signed radial force magnitude (positive means repulsion)."""
        r = np.asarray(r, dtype=float)
        exponential = np.exp(-self.alpha * (r - self.r_e))
        return -2.0 * self.depth * self.alpha * exponential * (1.0 - exponential)

    def _pair_energy(self, r, system, i, j):
        return self.pair_energy(r)

    def _pair_force(self, r, system, i, j):
        return self.pair_force(r)

    def metadata(self) -> dict:
        return {
            **super().metadata(),
            "depth": self.depth,
            "alpha": self.alpha,
            "r_e": self.r_e,
            "shifted": self.shift,
        }
