"""Save and load simulation results with reproducibility metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mdkit.simulation.engine import SimulationResult


def save_result(result: SimulationResult, path: str | Path, extra_metadata: dict | None = None):
    """Write a compressed .npz with all time series, trajectory and metadata (JSON)."""
    import mdkit

    meta = dict(result.metadata)
    meta["mdkit_version"] = mdkit.__version__
    meta.update(extra_metadata or {})

    arrays = {
        "time": result.time,
        "kinetic": result.kinetic,
        "potential": result.potential,
        "temperature": result.temperature,
        "pressure": result.pressure,
        "momentum": result.momentum,
        "metadata": np.array(json.dumps(meta)),
    }
    if result.volumes is not None:
        arrays["volumes"] = result.volumes
    if result.pressure_tensor is not None:
        arrays["pressure_tensor"] = result.pressure_tensor
    if result.extended_energy is not None:
        arrays["extended_energy"] = result.extended_energy
    if result.box_matrices is not None:
        arrays["box_matrices"] = result.box_matrices
    if result.trajectory is not None:
        arrays["trajectory"] = result.trajectory
    if result.velocities is not None:
        arrays["velocities"] = result.velocities
    if result.frame_times is not None:
        arrays["frame_times"] = result.frame_times
    if result.unwrapped_trajectory is not None:
        arrays["unwrapped_trajectory"] = result.unwrapped_trajectory
    np.savez_compressed(Path(path), **arrays)


def load_result(path: str | Path) -> SimulationResult:
    with np.load(Path(path), allow_pickle=False) as data:
        return SimulationResult(
            time=data["time"],
            kinetic=data["kinetic"],
            potential=data["potential"],
            temperature=data["temperature"],
            pressure=data["pressure"],
            momentum=data["momentum"],
            trajectory=data["trajectory"] if "trajectory" in data.files else None,
            metadata=json.loads(str(data["metadata"])),
            velocities=data["velocities"] if "velocities" in data.files else None,
            frame_times=data["frame_times"] if "frame_times" in data.files else None,
            unwrapped_trajectory=(
                data["unwrapped_trajectory"]
                if "unwrapped_trajectory" in data.files
                else None
            ),
            volumes=data["volumes"] if "volumes" in data.files else None,
            pressure_tensor=(data["pressure_tensor"] if "pressure_tensor" in data.files else None),
            extended_energy=(data["extended_energy"] if "extended_energy" in data.files else None),
            box_matrices=(data["box_matrices"] if "box_matrices" in data.files else None),
        )
