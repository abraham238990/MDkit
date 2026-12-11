"""Leapfrog time integrator."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator


class Leapfrog(Integrator):
    r"""Second-order leapfrog integrator with full-step output velocities.

    The internal velocities are staggered by half a time step:

    .. math::
        \mathbf{v}_{n+1/2} = \mathbf{v}_{n-1/2} + \mathbf{a}_n\Delta t

        \mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_{n+1/2}\Delta t.

    At each step, ``system.velocities`` is synchronized to integer time for
    thermodynamic sampling, while the internal half-step velocity is retained
    for the next update.
    """

    def __init__(self):
        self._half_velocities: np.ndarray | None = None
        self._system = None
        self._potential = None
        self._dt: float | None = None

    def reset(self) -> None:
        """Discard the stored half-step velocities."""
        self._half_velocities = None
        self._system = None
        self._potential = None
        self._dt = None

    def step(self, system, potential, dt, current):
        acceleration = current.forces / system.masses[:, None]

        needs_initialization = (
            self._half_velocities is None
            or self._system is not system
            or self._potential is not potential
            or self._dt != dt
        )
        if needs_initialization:
            self._half_velocities = system.velocities + 0.5 * dt * acceleration
            self._system = system
            self._potential = potential
            self._dt = dt

        system.positions += dt * self._half_velocities
        system.wrap()
        new = potential.compute(system)
        new_acceleration = new.forces / system.masses[:, None]

        # Expose v(t + dt) to the engine, but keep v(t + 3dt/2) internally.
        system.velocities = self._half_velocities + 0.5 * dt * new_acceleration
        self._half_velocities = self._half_velocities + dt * new_acceleration
        return new
