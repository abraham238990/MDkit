#!/usr/bin/env python3
"""Measure Verlet Cell List construction across particle counts and densities.

Example
-------
python benchmarks/bench_neighbor_list_scaling.py \\
    --sizes 128 256 512 1024 --densities 0.25 0.6 0.9 --repeats 5 \\
    --output neighbor-scaling.json

The script records measurements; it does not impose hardware-independent
performance thresholds. For homogeneous systems, compare the build time and
candidate count as N grows at fixed density. Dense or phase-separated systems
can have a much larger number of actual neighbors.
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

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_ROOT = _PROJECT_ROOT / "src"
if (_SOURCE_ROOT / "mdkit").is_dir():
    sys.path.insert(0, str(_SOURCE_ROOT))

from mdkit import ParticleSystem, VerletNeighborList


def _timing(function, repeats: int) -> dict:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return {
        "seconds_median": statistics.median(samples),
        "seconds_min": min(samples),
        "seconds_samples": samples,
    }


def benchmark(sizes, densities, cutoff, skin, repeats, seed):
    records = []
    for density in densities:
        for n_particles in sizes:
            rng = np.random.default_rng(seed + n_particles + int(density * 1000))
            edge = (n_particles / density) ** (1.0 / 3.0)
            positions = rng.uniform(0.0, edge, size=(n_particles, 3))
            system = ParticleSystem(
                positions,
                np.zeros_like(positions),
                np.ones(n_particles),
                edge,
            )

            neighbors = None
            build_samples = []
            for _ in range(repeats):
                candidate_list = VerletNeighborList(
                    cutoff=cutoff,
                    skin=skin,
                    max_pairs_per_chunk=65536,
                )
                start = time.perf_counter()
                candidate_list.get_pairs(system)
                build_samples.append(time.perf_counter() - start)
                neighbors = candidate_list

            build = {
                "seconds_median": statistics.median(build_samples),
                "seconds_min": min(build_samples),
                "seconds_samples": build_samples,
            }
            reuse = _timing(lambda: neighbors.get_pairs(system), repeats=repeats)
            stats = neighbors.statistics()
            records.append(
                {
                    "n_particles": n_particles,
                    "density": density,
                    "box_edge": edge,
                    "cutoff": cutoff,
                    "skin": skin,
                    "build": build,
                    "reuse_check": reuse,
                    "candidate_pairs": stats["n_pairs"],
                    "candidate_pair_fraction": (
                        stats["n_pairs"] / (n_particles * (n_particles - 1) / 2)
                    ),
                    "all_possible_pairs": n_particles * (n_particles - 1) // 2,
                    "candidate_checks_during_build": stats["last_candidate_checks"],
                    "occupied_cells": stats["last_occupied_cells"],
                    "max_cell_occupancy": stats["last_max_cell_occupancy"],
                    "cell_counts": stats["last_cell_counts"],
                    "build_count": stats["n_rebuilds"],
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--densities", type=float, nargs="+", default=[0.25, 0.6, 0.9])
    parser.add_argument("--cutoff", type=float, default=2.0)
    parser.add_argument("--skin", type=float, default=0.3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if any(n < 2 for n in args.sizes):
        parser.error("all particle counts must be >= 2")
    if any(not np.isfinite(rho) or rho <= 0 for rho in args.densities):
        parser.error("densities must be finite and positive")
    if not np.isfinite(args.cutoff) or args.cutoff <= 0:
        parser.error("cutoff must be finite and positive")
    if not np.isfinite(args.skin) or args.skin <= 0:
        parser.error("skin must be finite and positive")
    if args.repeats < 1:
        parser.error("repeats must be positive")

    import mdkit

    report = {
        "mdkit_version": mdkit.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "repeats": args.repeats,
        "seed": args.seed,
        "measurements": benchmark(
            args.sizes,
            args.densities,
            args.cutoff,
            args.skin,
            args.repeats,
            args.seed,
        ),
    }
    rendered = json.dumps(report, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Benchmark report written to {args.output}")


if __name__ == "__main__":
    main()
