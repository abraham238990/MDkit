"""Euler-Cromer (symplectic Euler) time integrator."""

from __future__ import annotations

from mdkit.integrators.base import Integrator


class EulerCromer(Integrator):
    r"""First-order, semi-implicit Euler integrator.

    Velocities are updated before positions:

    .. math::
        \mathbf{v}_{n+1} = \mathbf{v}_n + \mathbf{a}_n\Delta t

        \mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_{n+1}\Delta t

    The method is symplectic, but only first-order accurate in time. It is
    useful as a simple baseline when comparing integration schemes.
    """

    def step(self, system, potential, dt, current):
        acceleration = current.forces / system.masses[:, None]
        system.velocities += dt * acceleration
        system.positions += dt * system.velocities
        system.wrap()
        return potential.compute(system)
