#!/usr/bin/env python3
"""Reproducible microbenchmarks for MDkit 1.0.0.

Examples
--------
python benchmarks/run_benchmarks.py --mode pairs --sizes 3 4 5 --repeats 5
python benchmarks/run_benchmarks.py --mode pme --meshes 24 32 40 --repeats 3
python benchmarks/run_benchmarks.py --mode all --output benchmark-results.json

These are local measurements, not hardware-independent performance tests.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# Allow execution from a clean source checkout without an editable install.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_ROOT = _PROJECT_ROOT / "src"
if (_SOURCE_ROOT / "mdkit").is_dir():
    sys.path.insert(0, str(_SOURCE_ROOT))

from mdkit import LennardJones, ParticleMeshEwald, ParticleSystem, VerletNeighborList


def _measure(function, repeats: int, warmup: int = 1):
    """Measure repeated calls after optional warm-up and retain raw samples."""
    for _ in range(warmup):
        function()

    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)

    return {
        "seconds_median": statistics.median(samples),
        "seconds_min": min(samples),
        "seconds_samples": samples,
        "warmup_calls": warmup,
    }


def benchmark_pairs(sizes, repeats, warmup):
    records = []
    for side in sizes:
        system = ParticleSystem.lattice(
            side, density=0.35, temperature=0.0, seed=2026
        )
        direct = LennardJones(cutoff=1.8, exclude_bonded=False)
        neighbor = LennardJones(
            cutoff=1.8,
            neighbor_list=VerletNeighborList(cutoff=1.8, skin=0.25),
            exclude_bonded=False,
        )

        direct_result = direct.compute(system)
        neighbor_result = neighbor.compute(system)
        if not np.allclose(
            direct_result.energy, neighbor_result.energy, rtol=1e-11, atol=1e-11
        ):
            raise RuntimeError("direct and neighbor-list LJ energies disagree")
        if not np.allclose(
            direct_result.forces, neighbor_result.forces, rtol=1e-10, atol=1e-10
        ):
            raise RuntimeError("direct and neighbor-list LJ forces disagree")

        direct_timing = _measure(
            lambda: direct.compute(system), repeats=repeats, warmup=warmup
        )
        neighbor_timing = _measure(
            lambda: neighbor.compute(system), repeats=repeats, warmup=warmup
        )
        ratio = (
            direct_timing["seconds_median"] / neighbor_timing["seconds_median"]
            if neighbor_timing["seconds_median"] > 0
            else None
        )
        records.append(
            {
                "n_particles": system.n_particles,
                "box_size": system.box_size,
                "cutoff": 1.8,
                "direct_blocked": direct_timing,
                "verlet_neighbor_list": neighbor_timing,
                "direct_over_neighbor_speedup": ratio,
                "neighbor_pairs": neighbor.neighbor_list.n_pairs,
                "energy_absolute_difference": abs(
                    float(direct_result.energy - neighbor_result.energy)
                ),
                "force_max_absolute_difference": float(
                    np.max(np.abs(direct_result.forces - neighbor_result.forces))
                ),
            }
        )
    return records


def benchmark_pme(meshes, repeats, warmup):
    system = ParticleSystem.lattice(
        4,
        density=0.08,
        temperature=0.0,
        seed=2026,
        charges=np.tile([1.0, -1.0], 32),
    )
    records = []
    previous_energy = None
    for mesh in meshes:
        potential = ParticleMeshEwald(
            alpha=0.32,
            real_cutoff=4.0,
            mesh=mesh,
            neighbor_skin=0.25,
        )
        result = potential.compute(system)
        if not np.isfinite(result.energy) or not np.all(np.isfinite(result.forces)):
            raise RuntimeError(f"PME produced non-finite output for mesh {mesh}")
        timing = _measure(
            lambda: potential.compute(system), repeats=repeats, warmup=warmup
        )
        records.append(
            {
                "n_particles": system.n_particles,
                "mesh": mesh,
                "alpha": potential.alpha,
                "real_cutoff": potential.real_cutoff,
                "timing": timing,
                "energy": result.energy,
                "energy_change_from_previous_mesh": (
                    None if previous_energy is None else float(result.energy - previous_energy)
                ),
                "force_norm": float(np.linalg.norm(result.forces)),
            }
        )
        previous_energy = float(result.energy)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pairs", "pme", "all"), default="all")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--meshes", type=int, nargs="+", default=[24, 32, 40])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup must be non-negative")
    if args.mode in ("pairs", "all") and any(value < 3 for value in args.sizes):
        parser.error("lattice sides must be >= 3")
    if args.mode in ("pme", "all") and any(value < 8 for value in args.meshes):
        parser.error("PME mesh values must be >= 8")

    import mdkit

    report = {
        "mdkit_version": mdkit.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "repeats": args.repeats,
        "warmup_calls": args.warmup,
        "benchmarks": {},
    }
    if args.mode in ("pairs", "all"):
        report["benchmarks"]["pair_evaluation"] = benchmark_pairs(
            args.sizes, args.repeats, args.warmup
        )
    if args.mode in ("pme", "all"):
        report["benchmarks"]["pme"] = benchmark_pme(
            args.meshes, args.repeats, args.warmup
        )

    rendered = json.dumps(report, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Benchmark report written to {args.output}")


if __name__ == "__main__":
    main()
