"""Time-step convergence benchmark for SHAKE/RATTLE constrained NVE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mdkit import ConstrainedVelocityVerlet, IdealGas, ParticleSystem, SimulationEngine, Topology


def run_case(dt: float, duration: float = 0.2) -> dict:
    topology = Topology()
    topology.add_constraint(0, 1, 1.0)
    system = ParticleSystem(
        positions=np.array([[4.0, 5.0], [5.08, 5.0]]),
        velocities=np.array([[0.0, 0.0], [0.0, 0.4]]),
        masses=np.array([1.0, 2.0]),
        box_size=10.0,
        topology=topology,
    )
    integrator = ConstrainedVelocityVerlet(tolerance=1e-12, max_iterations=200)
    steps = int(round(duration / dt))
    result = SimulationEngine(system, IdealGas(), integrator, dt=dt).run(
        steps=steps,
        sample_every=max(1, steps // 100),
    )
    dr = system.minimum_image(system.positions[0] - system.positions[1])
    dv = system.velocities[0] - system.velocities[1]
    return {
        "dt": dt,
        "duration": steps * dt,
        "steps": steps,
        "relative_energy_drift": result.energy_drift(),
        "final_distance_error": abs(float(np.linalg.norm(dr)) - 1.0),
        "final_radial_velocity_residual": abs(float(np.dot(dr, dv))),
    }


def main() -> None:
    results = [run_case(dt) for dt in (0.004, 0.002, 0.001, 0.0005)]
    report = {
        "benchmark": "mdkit-v1.5.0-shake-rattle-convergence",
        "system": "two-particle rigid rotor in 2D with unequal masses",
        "duration": 0.2,
        "results": results,
    }
    output = Path(__file__).with_name("constraints_v150.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
