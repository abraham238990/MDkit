"""Record PME/PPPM mesh and direct-Ewald parameter convergence.

Run from the repository root with:
    python benchmarks/bench_electrostatics_convergence.py

The output is a diagnostic JSON report, not a hardware-independent speed test.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from mdkit import Ewald, PME, PPPM, ParticleSystem, __version__


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmarks" / "electrostatics_convergence.json"


CHARGES = np.array([1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.7, -0.7])
FRACTIONAL = np.array(
    [
        [0.13, 0.16, 0.18],
        [0.31, 0.24, 0.37],
        [0.53, 0.67, 0.28],
        [0.76, 0.82, 0.71],
        [0.24, 0.78, 0.53],
        [0.84, 0.31, 0.43],
        [0.41, 0.43, 0.81],
        [0.65, 0.22, 0.57],
    ]
)

BOXES = {
    "orthorhombic": np.diag([12.0, 10.0, 11.0]),
    "triclinic": np.array(
        [
            [12.0, 0.0, 0.0],
            [1.7, 10.0, 0.0],
            [0.8, 1.1, 11.0],
        ]
    ),
}


def timed_compute(potential, system):
    start = time.perf_counter()
    result = potential.compute(system)
    elapsed = time.perf_counter() - start
    return result, elapsed


def run_case(name: str, box: np.ndarray) -> dict:
    positions = FRACTIONAL @ box.T
    system = ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(CHARGES.size),
        box_matrix=box,
        charges=CHARGES,
    )
    common = {"alpha": 0.35, "real_cutoff": 4.2, "exclude_bonded": False}
    reference_potential = Ewald(**common, kmax=10)
    reference, reference_seconds = timed_compute(reference_potential, system)

    mesh_results = []
    for method_class in (PME, PPPM):
        for mesh_size in (24, 32, 40, 48):
            method = method_class(**common, mesh=(mesh_size,) * 3)
            result, seconds = timed_compute(method, system)
            mesh_results.append(
                {
                    "method": method_class.__name__,
                    "mesh": [mesh_size] * 3,
                    "energy": result.energy,
                    "energy_abs_error": abs(result.energy - reference.energy),
                    "force_rms_error": float(
                        np.sqrt(np.mean((result.forces - reference.forces) ** 2))
                    ),
                    "virial_difference": result.virial - reference.virial,
                    "runtime_seconds": seconds,
                }
            )

    kmax_results = []
    for kmax in (2, 3, 4, 5, 7, 10):
        method = Ewald(**common, kmax=kmax)
        result, seconds = timed_compute(method, system)
        kmax_results.append(
            {
                "kmax": kmax,
                "energy": result.energy,
                "energy_abs_error": abs(result.energy - reference.energy),
                "force_rms_error": float(
                    np.sqrt(np.mean((result.forces - reference.forces) ** 2))
                ),
                "runtime_seconds": seconds,
            }
        )

    alpha_results = []
    for alpha in (0.25, 0.30, 0.35, 0.40, 0.45):
        method = Ewald(
            alpha=alpha,
            real_cutoff=common["real_cutoff"],
            kmax=common["kmax"] if "kmax" in common else 10,
            exclude_bonded=False,
        )
        result, seconds = timed_compute(method, system)
        alpha_results.append(
            {
                "alpha": alpha,
                "real_cutoff": common["real_cutoff"],
                "kmax": 10,
                "energy": result.energy,
                "energy_abs_error": abs(result.energy - reference.energy),
                "force_rms_error": float(
                    np.sqrt(np.mean((result.forces - reference.forces) ** 2))
                ),
                "runtime_seconds": seconds,
            }
        )

    real_cutoff_results = []
    for real_cutoff in (2.8, 3.5, 4.2, 4.7):
        method = Ewald(
            alpha=0.45,
            real_cutoff=real_cutoff,
            kmax=12,
            exclude_bonded=False,
        )
        result, seconds = timed_compute(method, system)
        real_cutoff_results.append(
            {
                "alpha": 0.45,
                "real_cutoff": real_cutoff,
                "kmax": 12,
                "energy": result.energy,
                "runtime_seconds": seconds,
            }
        )

    return {
        "geometry": name,
        "box_matrix": box.tolist(),
        "n_particles": system.n_particles,
        "total_charge": float(np.sum(CHARGES)),
        "minimum_image_radius": system.minimum_image_radius,
        "reference": {
            "method": "direct Ewald",
            "alpha": common["alpha"],
            "real_cutoff": common["real_cutoff"],
            "kmax": 10,
            "energy": reference.energy,
            "virial": reference.virial,
            "runtime_seconds": reference_seconds,
        },
        "mesh_sweep": mesh_results,
        "kmax_sweep": kmax_results,
        "alpha_sweep": alpha_results,
        "real_cutoff_sweep": real_cutoff_results,
    }


def main():
    report = {
        "mdkit_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "note": (
            "Timing values depend on the local CPU and FFT implementation. "
            "Convergence comparisons use direct Ewald as the reference."
        ),
        "cases": [run_case(name, box) for name, box in BOXES.items()],
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    for case in report["cases"]:
        print(f"\n{case['geometry']}: Ewald energy = {case['reference']['energy']:.10f}")
        for result in case["mesh_sweep"]:
            print(
                f"  {result['method']:28s} mesh={result['mesh'][0]:2d} "
                f"dE={result['energy_abs_error']:.3e} "
                f"force_RMS={result['force_rms_error']:.3e}"
            )


if __name__ == "__main__":
    main()
