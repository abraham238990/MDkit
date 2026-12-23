"""Common interface for pair potentials."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class PotentialResult(NamedTuple):
    """Output of a potential evaluation.

    energy : total potential energy U
    forces : (N, dim) array of forces on each particle
    virial : sum over pairs of r_ij . F_ij (used for the pressure)
    """

    energy: float
    forces: np.ndarray
    virial: float


class Potential:
    """Base class. New potentials only need to implement ``compute``.

    Potentials can be combined with ``+``: ``LennardJones() + HarmonicBond()``
    returns a :class:`~mdkit.potentials.composite.CompositePotential` whose
    energy, forces and virial are the sums of its components.
    """

    def compute(self, system) -> PotentialResult:
        raise NotImplementedError

    def max_frequency(self, system) -> float | None:
        """Upper bound of the fastest vibrational angular frequency, or ``None``.

        Stiff potentials (bonds) override this so that the engine can warn when
        the time step is too large to integrate their fastest motion.
        """
        return None

    def metadata(self) -> dict:
        """JSON-friendly parameters stored in the metadata of simulation results."""
        return {}

    def __add__(self, other):
        if not isinstance(other, Potential):
            return NotImplemented
        from mdkit.potentials.composite import CompositePotential

        return CompositePotential(self, other)

    def energy(self, system) -> float:
        return self.compute(system).energy

    def forces(self, system) -> np.ndarray:
        return self.compute(system).forces
