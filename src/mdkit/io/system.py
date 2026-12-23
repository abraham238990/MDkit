"""Save and load a particle system, including charges and bond topology."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mdkit.system.particle_system import ParticleSystem
from mdkit.system.topology import Topology


def save_system(system: ParticleSystem, path: str | Path) -> None:
    """Write particle state, charges, box and bonds to a compressed ``.npz``."""
    import mdkit

    arrays = {
        "positions": system.positions,
        "velocities": system.velocities,
        "masses": system.masses,
        "charges": system.charges,
        "box_size": np.array(system.box_size),
        "box_matrix": system.box_matrix,
        "mdkit_version": np.array(mdkit.__version__),
    }
    if system.topology is not None:
        arrays.update(system.topology.to_dict())
    np.savez_compressed(Path(path), **arrays)


def load_system(path: str | Path) -> ParticleSystem:
    """Read a system written by :func:`save_system` (topology included, if present)."""
    with np.load(Path(path), allow_pickle=False) as data:
        topology = Topology.from_dict(data) if "bond_pairs" in data.files else None
        return ParticleSystem(
            data["positions"],
            data["velocities"],
            data["masses"],
            data["box_matrix"] if "box_matrix" in data.files else data["box_size"],
            topology=topology,
            charges=data["charges"] if "charges" in data.files else None,
        )
