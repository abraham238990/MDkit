"""Common interface for time integrators."""

from __future__ import annotations

from mdkit.potentials.base import Potential, PotentialResult


class Integrator:
    """An integrator advances a system by one time step.

    ``step`` receives the potential result at time t (forces already computed)
    and returns the potential result at time t + dt, so forces are evaluated
    only once per step.
    """

    def step(
        self, system, potential: Potential, dt: float, current: PotentialResult
    ) -> PotentialResult:
        raise NotImplementedError
