import numpy as np
import pytest

from mdkit import (
    Ewald,
    IdealGas,
    LennardJones,
    PME,
    ParticleSystem,
    SimulationEngine,
    StreamingTrajectoryWriter,
    Topology,
    VelocityVerlet,
    thermal_conductivity_from_heat_flux,
    viscosity_from_stress,
)
from mdkit.io.streaming import open_streaming_trajectory


def neutral_test_system():
    positions = np.array(
        [[2.0, 2.0, 2.0], [5.0, 5.0, 5.0], [8.0, 7.0, 6.0], [3.0, 8.0, 9.0]]
    )
    charges = np.array([1.0, -1.0, 0.5, -0.5])
    return ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 12.0, charges=charges)


def test_pme_matches_direct_ewald_reference():
    system = neutral_test_system()
    pme = PME(alpha=0.32, real_cutoff=5.0, mesh=40)
    direct = Ewald(alpha=0.32, real_cutoff=5.0, kmax=10)
    pme_result = pme.compute(system)
    direct_result = direct.compute(system)
    assert pme_result.energy == pytest.approx(direct_result.energy, abs=2e-5)
    assert np.allclose(pme_result.forces, direct_result.forces, atol=1e-4)


def test_pme_neighbor_list_matches_direct_real_space_pairs():
    from mdkit import VerletNeighborList

    system = neutral_test_system()
    direct = PME(alpha=0.32, real_cutoff=5.0, mesh=24)
    listed = PME(
        alpha=0.32,
        real_cutoff=5.0,
        mesh=24,
        neighbor_list=VerletNeighborList(cutoff=5.0, skin=0.2),
    )
    direct_result = direct.compute(system)
    listed_result = listed.compute(system)
    assert listed_result.energy == pytest.approx(direct_result.energy, abs=1e-12)
    assert np.allclose(listed_result.forces, direct_result.forces, atol=1e-12)
    assert listed_result.virial == pytest.approx(direct_result.virial, abs=1e-12)


def test_pme_forces_are_gradient_of_mesh_energy():
    system = neutral_test_system()
    pme = PME(alpha=0.32, real_cutoff=5.0, mesh=24)
    force = pme.compute(system).forces[0, 0]
    h = 1e-5
    plus, minus = system.copy(), system.copy()
    plus.positions[0, 0] += h
    minus.positions[0, 0] -= h
    numerical = -(pme.energy(plus) - pme.energy(minus)) / (2 * h)
    assert force == pytest.approx(numerical, rel=2e-6, abs=1e-8)


def test_pme_virial_matches_uniform_scaling_derivative():
    system = neutral_test_system()
    pme = PME(alpha=0.32, real_cutoff=5.0, mesh=24)
    virial = pme.compute(system).virial
    h = 1e-5
    energies = []
    for scale in (1.0 + h, 1.0 - h):
        scaled = ParticleSystem(
            system.positions * scale,
            system.velocities,
            system.masses,
            system.box_size * scale,
            charges=system.charges,
        )
        energies.append(pme.energy(scaled))
    numerical = -(energies[0] - energies[1]) / (2 * h)
    assert virial == pytest.approx(numerical, rel=2e-5, abs=2e-7)


def test_topology_identifies_exact_one_four_pairs():
    topology = Topology.chain(4)
    assert np.array_equal(topology.one_four_pairs, np.array([[0, 3]]))
    assert np.array_equal(topology.pairs_at_bond_distance(2), np.array([[0, 2], [1, 3]]))


def test_lennard_jones_one_four_scaling_applies_and_excludes_12_13():
    positions = np.array([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0], [6.0, 2.0, 2.0], [8.0, 2.0, 2.0]])
    topology = Topology.chain(4)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 20.0, topology=topology)
    potential = LennardJones(cutoff=9.0, shift=False, one_four_scale=0.25, block_size=2)
    expected = 0.25 * 4.0 * ((1.0 / 6.0) ** 12 - (1.0 / 6.0) ** 6)
    assert potential.compute(system).energy == pytest.approx(expected, rel=1e-12)


def test_blocked_lennard_jones_matches_neighbor_list_path():
    rng = np.random.default_rng(7)
    positions = rng.uniform(0.0, 10.0, size=(40, 3))
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(40), 10.0)
    direct = LennardJones(cutoff=2.4, force_shift=True, block_size=7).compute(system)
    listed = LennardJones(cutoff=2.4, force_shift=True, neighbor_skin=0.3).compute(system)
    assert direct.energy == pytest.approx(listed.energy, abs=1e-10)
    assert direct.virial == pytest.approx(listed.virial, abs=1e-10)
    assert np.allclose(direct.forces, listed.forces, atol=1e-10)


def test_green_kubo_collective_transport_estimators_return_running_curves():
    rng = np.random.default_rng(10)
    stress = rng.normal(size=(256, 3, 3))
    stress = 0.5 * (stress + stress.transpose(0, 2, 1))
    heat_flux = rng.normal(size=(256, 3))
    time_eta, eta = viscosity_from_stress(
        stress, frame_interval=0.01, volume=100.0, temperature=1.2, max_lag=64
    )
    time_kappa, kappa = thermal_conductivity_from_heat_flux(
        heat_flux, frame_interval=0.01, volume=100.0, temperature=1.2, max_lag=64
    )
    assert time_eta.shape == eta.shape == (65,)
    assert time_kappa.shape == kappa.shape == (65,)
    assert np.all(np.isfinite(eta))
    assert np.all(np.isfinite(kappa))
    assert time_eta[-1] == pytest.approx(0.64)

    # For the documented extensive heat-current convention, kappa scales as 1/V.
    _, kappa_double_volume = thermal_conductivity_from_heat_flux(
        heat_flux, frame_interval=0.01, volume=200.0, temperature=1.2, max_lag=64
    )
    assert np.allclose(kappa_double_volume, 0.5 * kappa)

    # The Green-Kubo viscosity prefactor uses the intensive stress tensor and scales as V.
    _, eta_double_volume = viscosity_from_stress(
        stress, frame_interval=0.01, volume=200.0, temperature=1.2, max_lag=64
    )
    assert np.allclose(eta_double_volume, 2.0 * eta)


def test_streaming_trajectory_is_memory_mapped_and_reopenable(tmp_path):
    assert StreamingTrajectoryWriter.__name__ == "StreamingTrajectoryWriter"
    positions = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    system = ParticleSystem(positions, np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]), np.ones(2), 10.0)
    path = tmp_path / "run.npy"
    result = SimulationEngine(system, IdealGas(), VelocityVerlet(), dt=0.01).run(
        10,
        sample_every=5,
        save_trajectory_every=2,
        save_velocities=True,
        save_unwrapped_trajectory=True,
        stream_trajectory_path=str(path),
    )
    assert isinstance(result.trajectory, np.memmap)
    assert result.trajectory.shape == (6, 2, 3)
    saved = open_streaming_trajectory(path)
    assert saved["positions"].shape == (6, 2, 3)
    assert saved["velocities"].shape == (6, 2, 3)
    assert saved["unwrapped"].shape == (6, 2, 3)
    assert np.allclose(saved["frame_times"], np.arange(6) * 0.02)
    assert saved["metadata"]["n_frames"] == 6


def test_coulomb_supports_scaled_one_four_pairs():
    from mdkit import Coulomb

    positions = np.array([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0], [6.0, 2.0, 2.0], [8.0, 2.0, 2.0]])
    system = ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(4),
        20.0,
        topology=Topology.chain(4),
        charges=np.ones(4),
    )
    coulomb = Coulomb(cutoff=9.0, shift="none", one_four_scale=0.5)
    assert coulomb.compute(system).energy == pytest.approx(0.5 / 6.0)


def test_forcefield_can_build_lj_and_coulomb_with_14_scales():
    from mdkit import AtomType, ForceField

    system = ParticleSystem(
        np.array([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0], [6.0, 2.0, 2.0], [8.0, 2.0, 2.0]]),
        np.zeros((4, 3)),
        np.ones(4),
        20.0,
        topology=Topology.chain(4),
    )
    ff = ForceField([AtomType("X", 12.0, 0.25, 1.0, 0.2)])
    lj, coulomb = ff.assign_nonbonded(
        system,
        ["X"] * 4,
        lj_cutoff=9.0,
        coulomb_cutoff=9.0,
        coulomb_shift="none",
        lj_14_scale=0.5,
        coulomb_14_scale=0.833333333333,
    )
    assert system.masses.tolist() == [12.0] * 4
    assert system.charges.tolist() == [0.25] * 4
    assert lj.one_four_scale == 0.5
    assert coulomb.one_four_scale == pytest.approx(0.833333333333)
