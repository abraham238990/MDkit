"""Velocity Verlet integrator."""

from __future__ import annotations

from mdkit.integrators.base import Integrator


class VelocityVerlet(Integrator):
    r"""Time-reversible, symplectic, second-order integrator.

    .. math::
        r(t+\Delta t) = r(t) + v(t)\Delta t + \tfrac12 a(t)\Delta t^2

        v(t+\Delta t) = v(t) + \tfrac12 [a(t) + a(t+\Delta t)]\Delta t
    """

    def step(self, system, potential, dt, current):
        inv_m = 1.0 / system.masses[:, None]
        system.velocities += 0.5 * dt * current.forces * inv_m
        system.positions += dt * system.velocities
        system.wrap()
        new = potential.compute(system)
        system.velocities += 0.5 * dt * new.forces * inv_m
        return new
