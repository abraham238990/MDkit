"""BAOAB integrator for Langevin dynamics (canonical ensemble)."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator


class LangevinBAOAB(Integrator):
    r"""Integrate Langevin equations with the symmetric BAOAB splitting.

    The Langevin equation for particle ``i`` is

    .. math::
        m_i \dot{v}_i = F_i - m_i\gamma v_i + R_i(t),

    where the random force obeys

    .. math::
        \langle R_i(t)\rangle = 0,\qquad
        \langle R_i(t)R_j(t')\rangle =
        2m_i\gamma k_B T\,\delta_{ij}\delta(t-t').

    MDkit uses reduced Lennard-Jones units, so ``k_B = 1``. The BAOAB
    sequence (B-A-O-A-B) combines conservative force updates, position
    updates and an exact Ornstein-Uhlenbeck thermostat step.

    Parameters
    ----------
    temperature
        Target temperature, in reduced units. Must be finite and non-negative.
    gamma
        Langevin friction coefficient, in inverse reduced time units. Must be
        finite and non-negative.
    seed
        Optional seed for the thermostat's random-number generator.

    Notes
    -----
    This implementation applies independent Langevin noise to all particle
    components and does not constrain the center-of-mass momentum. Therefore,
    the kinetic temperature is computed using ``N * dim`` degrees of freedom.
    The method is stochastic and is not expected to conserve total energy or
    total linear momentum at every step.
    """

    ensemble = "NVT"

    def __init__(self, temperature: float, gamma: float = 1.0, seed: int | None = None):
        self.target_temperature = float(temperature)
        self.gamma = float(gamma)
        if not np.isfinite(self.target_temperature) or self.target_temperature < 0:
            raise ValueError("temperature must be a finite, non-negative number")
        if not np.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be a finite, positive number")
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("seed must be a non-negative integer or None")

        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

    def temperature_degrees_of_freedom(self, system) -> int:
        """Return all unconstrained translational degrees of freedom."""
        return system.n_particles * system.dim

    def metadata(self) -> dict:
        """Return thermostat parameters for simulation-result metadata."""
        return {
            "thermostat": "Langevin",
            "splitting": "BAOAB",
            "target_temperature": self.target_temperature,
            "friction_coefficient": self.gamma,
            "random_seed": self.seed,
        }

    def reset(self) -> None:
        """Restart the random stream from the constructor seed."""
        self._rng = np.random.default_rng(self.seed)

    def step(self, system, potential, dt, current):
        self.validate_timestep(dt)
        inverse_mass = 1.0 / system.masses[:, None]

        # B: half-step update from the conservative forces.
        system.velocities += 0.5 * dt * current.forces * inverse_mass

        # A: half-step drift.
        system.positions += 0.5 * dt * system.velocities

        # O: exact Ornstein-Uhlenbeck update for the thermostat.
        decay = np.exp(-self.gamma * dt)
        variance_factor = max(0.0, 1.0 - decay * decay)
        noise_scale = np.sqrt(
            variance_factor * self.target_temperature * inverse_mass
        )
        random_noise = self._rng.standard_normal(system.velocities.shape)
        system.velocities *= decay
        system.velocities += noise_scale * random_noise

        # A: second half-step drift.
        system.positions += 0.5 * dt * system.velocities
        system.wrap()

        # B: evaluate the new forces and complete the velocity update.
        updated = potential.compute(system)
        system.velocities += 0.5 * dt * updated.forces * inverse_mass
        return updated


# Shorter public alias for users who do not need to specify the splitting.
Langevin = LangevinBAOAB
