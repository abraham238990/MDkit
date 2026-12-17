"""Single-chain Nosé-Hoover thermostat using symmetric operator splitting."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator
from mdkit.integrators.velocity_verlet import VelocityVerlet
from mdkit.properties.energy import kinetic_energy


class NoseHoover(Integrator):
    r"""Nosé-Hoover NVT thermostat with one thermostat degree of freedom.

    The thermostat mass is ``Q = dof * T * tau^2`` in reduced units. A symmetric
    thermostat/Velocity-Verlet/thermostat splitting is used. Single-chain
    Nosé-Hoover dynamics can be non-ergodic for small or nearly harmonic systems;
    Nosé-Hoover chains are not yet implemented.
    """

    ensemble = "NVT"

    def __init__(self, temperature: float, tau: float = 1.0):
        self.target_temperature = float(temperature)
        self.tau = float(tau)
        if not np.isfinite(self.target_temperature) or self.target_temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not np.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.xi = 0.0
        self._verlet = VelocityVerlet()

    def reset(self):
        self.xi = 0.0

    def step(self, system, potential, dt, current):
        self.validate_timestep(dt)
        dof = system.degrees_of_freedom
        if dof <= 0:
            raise ValueError("Nosé-Hoover requires at least one thermal degree of freedom")
        thermostat_mass = dof * self.target_temperature * self.tau**2

        # First thermostat half-kick, then exact half-step velocity scaling.
        kinetic = kinetic_energy(system)
        self.xi += 0.5 * dt * (2.0 * kinetic - dof * self.target_temperature) / thermostat_mass
        scale = np.exp(-0.5 * dt * self.xi)
        system.velocities *= scale

        updated = self._verlet.step(system, potential, dt, current)

        # Symmetric second scaling and thermostat half-kick.
        system.velocities *= scale
        kinetic = kinetic_energy(system)
        self.xi += 0.5 * dt * (2.0 * kinetic - dof * self.target_temperature) / thermostat_mass
        return updated

    def metadata(self):
        return {
            "thermostat": "Nose-Hoover",
            "chain_length": 1,
            "target_temperature": self.target_temperature,
            "thermostat_timescale": self.tau,
        }
