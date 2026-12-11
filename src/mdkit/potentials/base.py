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
    """Base class. New potentials only need to implement ``compute``."""

    def compute(self, system) -> PotentialResult:
        raise NotImplementedError

    def energy(self, system) -> float:
        return self.compute(system).energy

    def forces(self, system) -> np.ndarray:
        return self.compute(system).forces
