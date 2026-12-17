"""Monte Carlo volume moves for canonical molecular-dynamics simulations."""

from __future__ import annotations

import numpy as np


class MonteCarloBarostat:
    r"""Isotropic Metropolis volume moves for NPT configurational sampling.

    Attach this barostat to :class:`SimulationEngine` together with a canonical
    (NVT) integrator. Proposals are symmetric in ``ln(V)`` and accepted with

    ``min(1, exp[-beta*(delta_U + P*delta_V) + N*delta_ln_V])``.

    Coordinates are scaled isotropically and velocities are left unchanged.
    This is a Monte Carlo barostat (not a Berendsen weak-coupling scheme), so
    volume fluctuations are sampled through an explicit Metropolis criterion.
    The barostat is currently isotropic and supports cubic/square boxes only.
    """

    def __init__(
        self,
        pressure: float,
        temperature: float,
        interval: int = 25,
        max_log_volume_change: float = 0.02,
        seed: int | None = None,
    ):
        self.pressure = float(pressure)
        self.temperature = float(temperature)
        self.interval = int(interval)
        self.max_log_volume_change = float(max_log_volume_change)
        if not np.isfinite(self.pressure):
            raise ValueError("pressure must be finite")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isinstance(interval, (int, np.integer)) or interval < 1:
            raise ValueError("interval must be a positive integer")
        if (not np.isfinite(self.max_log_volume_change)
                or self.max_log_volume_change <= 0):
            raise ValueError("max_log_volume_change must be finite and positive")
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("seed must be a non-negative integer or None")
        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.attempts = 0
        self.accepted = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempts if self.attempts else 0.0

    def attempt(self, system, potential, current):
        """Attempt one isotropic volume move; return the current potential result."""
        self.attempts += 1
        delta_ln_v = self._rng.uniform(
            -self.max_log_volume_change, self.max_log_volume_change
        )
        scale = float(np.exp(delta_ln_v / system.dim))
        old_box = system.box_size
        old_positions = system.positions.copy()
        old_volume = system.volume
        old_energy = current.energy

        system.box_size = old_box * scale
        system.positions = old_positions * scale
        system.wrap()
        try:
            candidate = potential.compute(system)
        except (ValueError, FloatingPointError, OverflowError):
            system.box_size = old_box
            system.positions = old_positions
            return current
        except BaseException:
            # Preserve the caller's system even when an unexpected exception
            # escapes from a user-defined potential.
            system.box_size = old_box
            system.positions = old_positions
            raise

        # Reject invalid trial states instead of allowing NaN values to leak
        # into the Metropolis comparison or the subsequent dynamics.
        if (
            not np.isfinite(candidate.energy)
            or not np.isfinite(candidate.virial)
            or not np.all(np.isfinite(candidate.forces))
        ):
            system.box_size = old_box
            system.positions = old_positions
            return current

        delta_volume = system.volume - old_volume
        log_acceptance = (
            -(candidate.energy - old_energy + self.pressure * delta_volume)
            / self.temperature
            + system.n_particles * delta_ln_v
        )
        random_value = max(float(self._rng.random()), np.finfo(float).tiny)
        if np.log(random_value) < min(0.0, log_acceptance):
            self.accepted += 1
            return candidate

        system.box_size = old_box
        system.positions = old_positions
        return current

    def metadata(self):
        return {
            "barostat": "MonteCarloBarostat",
            "target_pressure": self.pressure,
            "target_temperature": self.temperature,
            "volume_move_interval": self.interval,
            "max_log_volume_change": self.max_log_volume_change,
            "random_seed": self.seed,
        }
