"""Position-Verlet integrator with synchronized velocity reconstruction."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator


class Verlet(Integrator):
    r"""Classical position-Verlet (Verlet) integrator.

    The positions follow the centered finite-difference recurrence

    .. math::
        \mathbf{r}_{n+1} = 2\mathbf{r}_n - \mathbf{r}_{n-1}
        + \mathbf{a}_n\Delta t^2.

    The method stores the previous *unwrapped* coordinates, which avoids
    artificial jumps when particles cross periodic boundaries. Since the
    simulation engine reports kinetic energy at integer time steps, the
    velocity is reconstructed from adjacent positions and endpoint
    accelerations:

    .. math::
        \mathbf{v}_{n+1} \approx \frac{\mathbf{r}_{n+1}-\mathbf{r}_n}{\Delta t}
        + \frac{\Delta t}{6}(2\mathbf{a}_{n+1}+\mathbf{a}_n).

    This is a second-order position-Verlet scheme. The initial previous
    position is generated from the supplied position and velocity, so the
    first step starts from the same full-step state as the other integrators.
    """

    def __init__(self):
        self._previous_positions: np.ndarray | None = None
        self._current_unwrapped_positions: np.ndarray | None = None
        self._system = None
        self._potential = None
        self._dt: float | None = None

    def reset(self) -> None:
        """Discard stored position history before starting a new trajectory."""
        self._previous_positions = None
        self._current_unwrapped_positions = None
        self._system = None
        self._potential = None
        self._dt = None

    def step(self, system, potential, dt, current):
        acceleration = current.forces / system.masses[:, None]

        needs_initialization = (
            self._previous_positions is None
            or self._current_unwrapped_positions is None
            or self._system is not system
            or self._potential is not potential
            or self._dt != dt
        )
        if needs_initialization:
            current_positions = system.positions.copy()
            self._current_unwrapped_positions = current_positions
            self._previous_positions = (
                current_positions
                - system.velocities * dt
                + 0.5 * acceleration * dt**2
            )
            self._system = system
            self._potential = potential
            self._dt = dt

        previous = self._previous_positions
        current_unwrapped = self._current_unwrapped_positions
        new_unwrapped = 2.0 * current_unwrapped - previous + acceleration * dt**2

        # Compute forces using wrapped coordinates, while retaining the
        # continuous coordinates internally for the finite differences.
        system.positions = new_unwrapped.copy()
        system.wrap()
        new = potential.compute(system)
        new_acceleration = new.forces / system.masses[:, None]

        system.velocities = (
            (new_unwrapped - current_unwrapped) / dt
            + (dt / 6.0) * (2.0 * new_acceleration + acceleration)
        )

        self._previous_positions = current_unwrapped
        self._current_unwrapped_positions = new_unwrapped
        return new
