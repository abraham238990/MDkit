"""Run identical systems with different integrators and compare their results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mdkit.integrators import EulerCromer, Integrator, Leapfrog, Verlet, VelocityVerlet
from mdkit.potentials.base import Potential
from mdkit.simulation.engine import SimulationEngine, SimulationResult


@dataclass
class IntegratorComparison:
    """Results and diagnostics from a controlled integrator comparison.

    ``results`` maps each integrator label to its complete simulation result.
    ``runtime_seconds`` contains wall-clock timings for the corresponding run.
    Timings are descriptive rather than rigorous benchmarks because they can
    vary with hardware, system load and Python environment.
    """

    results: dict[str, SimulationResult]
    runtime_seconds: dict[str, float]

    @property
    def summary(self) -> list[dict[str, float | str]]:
        """Return comparable numerical diagnostics for every method."""
        rows: list[dict[str, float | str]] = []
        for name, result in self.results.items():
            total_energy = result.total
            energy_scale = max(abs(float(np.mean(total_energy))), np.finfo(float).eps)
            momentum_norm = np.linalg.norm(result.momentum, axis=1)
            rows.append(
                {
                    "integrator": name,
                    "energy_drift": result.energy_drift(),
                    "relative_energy_fluctuation": float(np.std(total_energy) / energy_scale),
                    "mean_temperature": float(np.mean(result.temperature)),
                    "temperature_std": float(np.std(result.temperature)),
                    "max_momentum_norm": float(np.max(momentum_norm)),
                    "runtime_seconds": self.runtime_seconds[name],
                }
            )
        return rows

    def by_name(self, name: str) -> SimulationResult:
        """Get the simulation result for one integrator label."""
        try:
            return self.results[name]
        except KeyError as exc:
            available = ", ".join(self.results)
            raise KeyError(f"Unknown integrator {name!r}. Available: {available}") from exc


def compare_integrators(
    system,
    potential: Potential,
    dt: float,
    steps: int,
    integrators: Iterable[Integrator] | Mapping[str, Integrator] | None = None,
    sample_every: int = 1,
    save_trajectories: bool = False,
) -> IntegratorComparison:
    """Compare integrators from identical initial conditions.

    Parameters
    ----------
    system
        Initial particle system. It is copied before each simulation, so the
        supplied object is not advanced or modified.
    potential
        Potential shared by all runs. ``compute(system)`` should be a
        deterministic calculation that does not mutate the potential.
    dt, steps
        Time step and number of integration steps. They are identical for all
        methods to make the comparison controlled.
    integrators
        Iterable of fresh integrator instances, or a mapping from display names
        to instances. By default Euler-Cromer, position-Verlet, Leapfrog and
        Velocity Verlet are compared.
    sample_every
        Interval, in steps, used to sample physical properties.
    save_trajectories
        If True, save a coordinate frame at every sampling point. This uses
        additional memory and is disabled by default.

    Returns
    -------
    IntegratorComparison
        Simulation results and a ``summary`` property with energy, temperature,
        momentum and runtime diagnostics.
    """
    if integrators is None:
        named_integrators = [
            ("EulerCromer", EulerCromer()),
            ("Verlet", Verlet()),
            ("Leapfrog", Leapfrog()),
            ("VelocityVerlet", VelocityVerlet()),
        ]
    elif isinstance(integrators, Mapping):
        named_integrators = list(integrators.items())
    else:
        named_integrators = [(type(item).__name__, item) for item in integrators]

    if not named_integrators:
        raise ValueError("At least one integrator must be provided")

    names = [name for name, _ in named_integrators]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Integrator labels must be non-empty strings")
    if len(names) != len(set(names)):
        raise ValueError("Integrator labels must be unique")
    if any(not isinstance(item, Integrator) for _, item in named_integrators):
        raise TypeError("All integrators must be instances of mdkit.integrators.Integrator")

    results: dict[str, SimulationResult] = {}
    runtimes: dict[str, float] = {}
    for name, integrator in named_integrators:
        # A separate system copy ensures every algorithm starts from exactly
        # the same positions, velocities, masses and periodic box.
        run_system = system.copy()
        start = perf_counter()
        engine = SimulationEngine(run_system, potential, integrator=integrator, dt=dt)
        results[name] = engine.run(
            steps,
            sample_every=sample_every,
            save_trajectory_every=sample_every if save_trajectories else None,
        )
        runtimes[name] = perf_counter() - start

    return IntegratorComparison(results=results, runtime_seconds=runtimes)
