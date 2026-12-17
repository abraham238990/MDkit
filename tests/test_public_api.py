"""Release-contract tests for MDkit's documented public API."""

import numpy as np
import pytest

import mdkit
from mdkit.integrators import NoseHoover, PositionVerlet
from mdkit.io import load_result, load_system, save_result, save_system
from mdkit.properties import kinetic_energy, pressure, temperature
from mdkit.simulation import SimulationEngine, SimulationResult
from mdkit.visualization import plot_energy, plot_msd


def test_release_version_and_public_exports_are_consistent():
    assert mdkit.__version__ == "1.0.0"
    assert len(mdkit.__all__) == len(set(mdkit.__all__))
    assert all(hasattr(mdkit, name) for name in mdkit.__all__)


def test_public_convenience_imports_are_available():
    assert PositionVerlet is mdkit.Verlet
    assert NoseHoover is mdkit.NoseHoover
    assert SimulationEngine is mdkit.SimulationEngine
    assert SimulationResult is mdkit.SimulationResult
    assert callable(save_result) and callable(load_result)
    assert callable(save_system) and callable(load_system)
    assert callable(kinetic_energy) and callable(temperature) and callable(pressure)
    assert callable(plot_energy) and callable(plot_msd)


def test_particle_system_rejects_incompatible_topology_object():
    system = mdkit.ParticleSystem(
        positions=np.zeros((2, 3)),
        velocities=np.zeros((2, 3)),
        masses=np.ones(2),
        box_size=10.0,
    )
    with pytest.raises(TypeError, match="Topology instance"):
        system.topology = object()


def test_atom_type_normalizes_numeric_fields():
    atom = mdkit.AtomType("A", mass="12", charge="-0.2", sigma="3.4", epsilon="0.1")
    assert atom.mass == 12.0
    assert atom.charge == -0.2
    assert atom.sigma == 3.4
    assert atom.epsilon == 0.1
    assert all(isinstance(value, float) for value in (atom.mass, atom.charge, atom.sigma, atom.epsilon))


def test_atom_type_allows_zero_lj_well_depth():
    atom = mdkit.AtomType("virtual", mass=1, charge=0, sigma=1, epsilon=0)
    assert atom.epsilon == 0.0
