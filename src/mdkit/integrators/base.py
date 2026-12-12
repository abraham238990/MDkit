"""Common interface for time integrators."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class Integrator:
    """Advance a particle system by one time step.

    ``step`` receives the forces at time ``t`` and returns the potential
    evaluation at ``t + dt``. Stateful algorithms may retain internal history
    (for example, half-step velocities or previous positions). Their
    ``reset`` method can be used before starting an unrelated trajectory.
    """

    def step(
        self, system, potential: Potential, dt: float, current: PotentialResult
    ) -> PotentialResult:
        raise NotImplementedError

    def reset(self) -> None:
        """Reset internal state. Stateless integrators need no action."""

    def temperature_degrees_of_freedom(self, system) -> int:
        """Return the degrees of freedom used to report kinetic temperature."""
        return system.degrees_of_freedom

    def metadata(self) -> dict:
        """Return optional integrator parameters for result metadata."""
        return {}

    @staticmethod
    def validate_timestep(dt: float) -> None:
        """Raise a clear error when a non-positive or non-finite step is used."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite, positive number")
