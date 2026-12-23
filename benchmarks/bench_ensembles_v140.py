"""Small reproducible checks for pressure tensors and NPH timestep convergence."""

from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from mdkit import LennardJones, NPHIntegrator, ParticleSystem, SimulationEngine, pressure
from mdkit.properties import pressure_tensor


def timed_pressure_tensor(n_per_side: int, repeats: int = 3) -> dict:
    system = ParticleSystem.lattice(
        n_per_side, density=0.2, temperature=0.5, seed=101
    )
    potential = LennardJones(cutoff=min(2.5, 0.9 * system.minimum_image_radius))
    samples = []
    tensor = None
    for _ in range(repeats):
        start = time.perf_counter()
        tensor = pressure_tensor(system, potential)
        samples.append(time.perf_counter() - start)
    return {
        "n_particles": system.n_particles,
        "median_seconds": statistics.median(samples),
        "pressure_tensor": tensor.tolist(),
    }


def nph_timestep_case(dt: float, duration: float = 0.02) -> dict:
    steps = max(1, int(round(duration / dt)))
    system = ParticleSystem.lattice(3, density=0.2, temperature=0.5, seed=202)
    potential = LennardJones(cutoff=2.5)
    target_pressure = pressure(system, potential.compute(system).virial)
    integrator = NPHIntegrator(pressure=target_pressure, piston_mass=1000.0)
    start = time.perf_counter()
    result = SimulationEngine(system, potential, integrator, dt=dt).run(
        steps, sample_every=1
    )
    return {
        "dt": dt,
        "steps": steps,
        "physical_duration": steps * dt,
        "runtime_seconds": time.perf_counter() - start,
        "relative_extended_enthalpy_drift": result.energy_drift(),
        "initial_volume": float(result.volumes[0]),
        "final_volume": float(result.volumes[-1]),
    }


def main() -> None:
    payload = {
        "benchmark": "mdkit-v1.4.0-ensembles",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "pressure_tensor_configuration": {
            "n_per_side": [3, 4],
            "density": 0.2,
            "temperature": 0.5,
            "potential": "LennardJones(cutoff=2.5)",
            "repeats": 3,
        },
        "pressure_tensor": [timed_pressure_tensor(n) for n in (3, 4)],
        "nph_configuration": {
            "n_per_side": 3,
            "density": 0.2,
            "temperature": 0.5,
            "potential": "LennardJones(cutoff=2.5)",
            "piston_mass": 1000.0,
            "duration": 0.02,
            "target_pressure": "initial instantaneous pressure",
        },
        "nph_timestep_convergence": [
            nph_timestep_case(dt) for dt in (1e-3, 5e-4, 2.5e-4, 1.25e-4)
        ],
    }
    destination = Path(__file__).with_name("ensembles_v140.json")
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
