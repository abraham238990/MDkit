"""Simulation engine coordinating systems, potentials and NVE/NVT integrators."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mdkit.integrators.base import Integrator
from mdkit.integrators.velocity_verlet import VelocityVerlet
from mdkit.potentials.base import Potential
from mdkit.properties import energy as props


@dataclass
class SimulationResult:
    """Time series sampled during a run (all in reduced units)."""

    time: np.ndarray
    kinetic: np.ndarray
    potential: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    momentum: np.ndarray  # (n_samples, dim)
    trajectory: np.ndarray | None = None  # (n_frames, N, dim), wrapped positions
    metadata: dict = field(default_factory=dict)

    @property
    def total(self) -> np.ndarray:
        return self.kinetic + self.potential

    def energy_drift(self) -> float:
        """Maximum |E(t) - E(0)| relative to a safe initial-energy scale."""
        e = self.total
        scale = max(abs(float(e[0])), np.finfo(float).eps)
        return float(np.max(np.abs(e - e[0])) / scale)


class SimulationEngine:
    """Run a simulation using the ensemble associated with its integrator.

    Deterministic integrators default to NVE. Integrators can declare another
    ensemble and provide the appropriate degrees of freedom for temperature
    reporting, keeping thermostat details outside the engine.
    """

    def __init__(
        self,
        system,
        potential: Potential,
        integrator: Integrator | None = None,
        dt: float = 0.005,
    ):
        self.system = system
        self.potential = potential
        self.integrator = integrator or VelocityVerlet()
        self.ensemble = getattr(self.integrator, "ensemble", "NVE")
        self.dt = float(dt)
        self.integrator.validate_timestep(self.dt)
        self.time = 0.0
        self._state = potential.compute(system)

    def _sample(self):
        s = self.system
        dof = self.integrator.temperature_degrees_of_freedom(s)
        return (
            self.time,
            props.kinetic_energy(s),
            self._state.energy,
            props.temperature(s, degrees_of_freedom=dof),
            props.pressure(s, self._state.virial),
            props.total_momentum(s),
        )

    def run(
        self, steps: int, sample_every: int = 10, save_trajectory_every: int | None = None
    ) -> SimulationResult:
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        if not isinstance(sample_every, (int, np.integer)) or sample_every <= 0:
            raise ValueError("sample_every must be a positive integer")
        if save_trajectory_every is not None and (
            not isinstance(save_trajectory_every, (int, np.integer))
            or save_trajectory_every <= 0
        ):
            raise ValueError("save_trajectory_every must be a positive integer or None")

        rows = [self._sample()]
        frames = [self.system.positions.copy()] if save_trajectory_every else None

        for step in range(1, steps + 1):
            self._state = self.integrator.step(self.system, self.potential, self.dt, self._state)
            self.time += self.dt
            if step % sample_every == 0:
                rows.append(self._sample())
            if save_trajectory_every and step % save_trajectory_every == 0:
                frames.append(self.system.positions.copy())

        t, k, u, temp, p, mom = (np.array(col) for col in zip(*rows, strict=True))
        metadata = {
            "n_particles": self.system.n_particles,
            "dim": self.system.dim,
            "box_size": self.system.box_size,
            "density": self.system.density,
            "dt": self.dt,
            "steps": steps,
            "integrator": type(self.integrator).__name__,
            "ensemble": self.ensemble,
            "degrees_of_freedom": self.integrator.temperature_degrees_of_freedom(
                self.system
            ),
            "potential": type(self.potential).__name__,
            "epsilon": getattr(self.potential, "epsilon", None),
            "sigma": getattr(self.potential, "sigma", None),
            "cutoff": getattr(self.potential, "cutoff", None),
            "shifted": getattr(self.potential, "shift", None),
        }
        metadata.update(self.integrator.metadata())

        return SimulationResult(
            time=t,
            kinetic=k,
            potential=u,
            temperature=temp,
            pressure=p,
            momentum=mom,
            trajectory=None if frames is None else np.array(frames),
            metadata=metadata,
        )
