"""Non-interacting particles (ideal gas)."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class IdealGas(Potential):
    """Zero potential: no energy and no forces.

    Useful to validate integrators, thermostats and transport analysis against
    exact analytical results (ballistic motion, free Brownian motion).
    """

    def compute(self, system) -> PotentialResult:
        return PotentialResult(0.0, np.zeros_like(system.positions), 0.0)
