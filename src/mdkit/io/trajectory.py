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
    if result.trajectory is not None:
        arrays["trajectory"] = result.trajectory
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
        )
