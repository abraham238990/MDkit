import numpy as np
import pytest

from mdkit import (
    AnisotropicMonteCarloBarostat,
    IdealGas,
    Langevin,
    LennardJones,
    NPHIntegrator,
    ParticleSystem,
    SimulationEngine,
    pressure,
    pressure_tensor,
)
from mdkit.io.trajectory import load_result, save_result


def test_pressure_tensor_trace_matches_scalar_pressure_for_pair_potential():
    system = ParticleSystem(
        [[1.0, 1.0, 1.0], [2.2, 1.1, 1.0], [4.1, 3.8, 4.2]],
        [[0.2, 0.1, 0.3], [-0.1, 0.4, 0.2], [0.2, -0.2, 0.1]],
        np.ones(3), 10.0,
    )
    potential = LennardJones(cutoff=4.0)
    result = potential.compute(system)
    tensor = pressure_tensor(system, potential, step=1e-5)
    assert tensor.shape == (3, 3)
    assert np.allclose(tensor, tensor.T, atol=1e-12)
    assert np.trace(tensor) / 3 == pytest.approx(pressure(system, result.virial), abs=1e-8)


def test_engine_can_sample_pressure_tensor_and_save_it(tmp_path):
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    result = SimulationEngine(
        system, IdealGas(), Langevin(temperature=1.0, gamma=1.0, seed=3),
        dt=1e-4, sample_pressure_tensor=True,
    ).run(3, sample_every=1)
    assert result.pressure_tensor.shape == (4, 3, 3)
    assert result.box_matrices.shape == (4, 3, 3)
    path = tmp_path / "tensor_result.npz"
    save_result(result, path)
    restored = load_result(path)
    assert np.array_equal(restored.pressure_tensor, result.pressure_tensor)
    assert np.array_equal(restored.box_matrices, result.box_matrices)


def test_anisotropic_diagonal_barostat_changes_lengths_without_shear():
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    barostat = AnisotropicMonteCarloBarostat(
        np.diag([0.1, 0.2, 0.3]), temperature=1e6, interval=1,
        max_strain=0.02, mode="diagonal", seed=4,
    )
    engine = SimulationEngine(
        system, IdealGas(), Langevin(temperature=1e6, gamma=1.0, seed=3),
        dt=1e-4, barostat=barostat,
    )
    before = system.box_matrix.copy()
    result = engine.run(1, sample_every=1)
    assert result.metadata["ensemble"] == "NPT"
    assert barostat.accepted == 1
    assert not np.allclose(system.box_lengths, np.linalg.norm(before, axis=0))
    assert np.allclose(system.box_matrix, np.diag(np.diag(system.box_matrix)), atol=1e-12)


def test_flexible_cell_barostat_can_generate_shear():
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    barostat = AnisotropicMonteCarloBarostat(
        0.0, temperature=1e8, interval=1, max_strain=0.02,
        mode="flexible", seed=4,
    )
    engine = SimulationEngine(
        system, IdealGas(), Langevin(temperature=1e8, gamma=1.0, seed=3),
        dt=1e-5, barostat=barostat,
    )
    engine.run(1, sample_every=1)
    assert barostat.accepted == 1
    assert np.max(np.abs(system.box_matrix - np.diag(np.diag(system.box_matrix)))) > 0
    assert np.linalg.det(system.box_matrix) > 0


def test_diagonal_barostat_rejects_off_diagonal_target_stress():
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    barostat = AnisotropicMonteCarloBarostat(
        [[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
        temperature=1.0, mode="diagonal",
    )
    current = IdealGas().compute(system)
    with pytest.raises(ValueError, match="diagonal mode"):
        barostat.attempt(system, IdealGas(), current)


def test_nph_integrator_tracks_extended_enthalpy_and_volume():
    system = ParticleSystem.lattice(3, density=0.2, temperature=0.5, seed=1)
    potential = LennardJones(cutoff=2.5)
    target_pressure = pressure(system, potential.compute(system).virial)
    integrator = NPHIntegrator(pressure=target_pressure, piston_mass=1000.0)
    result = SimulationEngine(system, potential, integrator, dt=1e-4).run(
        80, sample_every=1,
    )
    assert result.metadata["ensemble"] == "NPH"
    assert result.extended_energy.shape == result.time.shape
    assert result.energy_drift() < 1e-7
    assert np.all(np.isfinite(result.volumes))
    assert np.all(np.isfinite(result.volumes))
    assert np.all(result.volumes > 0)
    assert result.box_matrices.shape == (81, 3, 3)


def test_nph_extended_energy_roundtrip(tmp_path):
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    result = SimulationEngine(
        system, IdealGas(), NPHIntegrator(pressure=0.0, piston_mass=1000.0),
        dt=1e-4,
    ).run(5, sample_every=1)
    path = tmp_path / "nph_result.npz"
    save_result(result, path)
    restored = load_result(path)
    assert np.array_equal(restored.extended_energy, result.extended_energy)
    assert restored.metadata["ensemble"] == "NPH"


def test_nph_unwrapped_trajectory_tracks_affine_box_motion():
    system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=2)
    result = SimulationEngine(
        system, IdealGas(), NPHIntegrator(pressure=0.0, piston_mass=10.0),
        dt=1e-3,
    ).run(
        10, sample_every=1, save_trajectory_every=1,
        save_unwrapped_trajectory=True,
    )
    assert result.unwrapped_trajectory.shape == (11, system.n_particles, system.dim)
    assert np.all(np.isfinite(result.unwrapped_trajectory))
    assert result.box_matrices.shape == (11, 3, 3)
    assert not np.array_equal(result.box_matrices[0], result.box_matrices[-1])
