import numpy as np
import pytest

from mdkit import (
    Coulomb,
    HarmonicBond,
    LennardJones,
    Morse,
    ParticleSystem,
    SimulationEngine,
    Topology,
    VerletNeighborList,
)
from mdkit.io.system import load_system, save_system


def two_charges(r=2.0, charges=(1.0, 1.0), box=12.0):
    positions = np.array([[2.0, 2.0, 2.0], [2.0 + r, 2.0, 2.0]])
    return ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(2),
        box,
        charges=np.asarray(charges, dtype=float),
    )


def test_coulomb_pair_energy_and_repulsive_force():
    system = two_charges(r=2.0, charges=(1.0, 1.0))
    result = Coulomb(cutoff=None).compute(system)
    assert result.energy == pytest.approx(0.5)
    assert result.forces[0, 0] == pytest.approx(-0.25)
    assert result.forces[1, 0] == pytest.approx(0.25)
    assert np.allclose(result.forces.sum(axis=0), 0.0)
    assert result.virial == pytest.approx(0.5)


def test_coulomb_opposite_charges_are_attractive():
    result = Coulomb(cutoff=None).compute(two_charges(charges=(1.0, -1.0)))
    assert result.energy == pytest.approx(-0.5)
    assert result.forces[0, 0] > 0.0
    assert result.forces[1, 0] < 0.0


def test_coulomb_force_matches_energy_derivative():
    system = two_charges(r=1.7, charges=(1.0, -0.7))
    potential = Coulomb(coulomb_constant=1.3, cutoff=3.0, shift="force")
    force = potential.compute(system).forces[1, 0]
    h = 1e-6
    plus, minus = system.copy(), system.copy()
    plus.positions[1, 0] += h
    minus.positions[1, 0] -= h
    numerical = -(potential.energy(plus) - potential.energy(minus)) / (2 * h)
    assert force == pytest.approx(numerical, rel=1e-6, abs=1e-8)


def test_force_shifted_coulomb_energy_and_force_vanish_at_cutoff():
    potential = Coulomb(cutoff=3.0, shift="force")
    assert potential.pair_energy(3.0, 1.0, -1.0) == pytest.approx(0.0, abs=1e-14)
    assert potential.pair_force(3.0, 1.0, -1.0) == pytest.approx(0.0, abs=1e-14)


def test_energy_shifted_coulomb_keeps_force_unshifted():
    potential = Coulomb(cutoff=3.0, shift="energy")
    assert potential.pair_energy(3.0, 1.0, 1.0) == pytest.approx(0.0)
    assert potential.pair_force(3.0, 1.0, 1.0) == pytest.approx(1.0 / 9.0)


def test_coulomb_minimum_image_and_cutoff():
    positions = np.array([[0.2, 4.0, 4.0], [9.8, 4.0, 4.0]])
    system = ParticleSystem(
        positions, np.zeros_like(positions), np.ones(2), 10.0, charges=[1.0, 1.0]
    )
    result = Coulomb(cutoff=1.0).compute(system)
    assert result.energy == pytest.approx(2.5 - 1.0 + (0.4 - 1.0))
    assert np.linalg.norm(result.forces[0]) > 0.0
    assert Coulomb(cutoff=0.3).compute(system).energy == 0.0



def test_coulomb_rejects_cutoff_larger_than_half_the_box():
    system = two_charges(r=1.0, box=4.0)
    with pytest.raises(ValueError, match="box_size/2"):
        Coulomb(cutoff=2.1).compute(system)


def test_coulomb_works_in_two_dimensions():
    positions = np.array([[1.0, 1.0], [3.0, 1.0]])
    system = ParticleSystem(
        positions, np.zeros_like(positions), np.ones(2), 10.0, charges=[1.0, -1.0]
    )
    result = Coulomb(cutoff=None).compute(system)
    assert result.energy == pytest.approx(-0.5)
    assert np.allclose(result.forces.sum(axis=0), 0.0)

def test_coulomb_excludes_bonded_pairs_by_default():
    topology = Topology()
    topology.add_bond(0, 1)
    system = two_charges(r=1.5)
    system.topology = topology
    assert Coulomb(cutoff=None).compute(system).energy == 0.0
    assert Coulomb(cutoff=None, exclude_bonded=False).compute(system).energy == pytest.approx(
        1.0 / 1.5
    )


def test_coulomb_uses_own_verlet_list():
    system = two_charges(r=1.5, charges=(1.0, -1.0), box=12.0)
    full = Coulomb(cutoff=3.0).compute(system)
    potential = Coulomb(cutoff=3.0, neighbor_skin=0.4)
    listed = potential.compute(system)
    assert listed.energy == pytest.approx(full.energy)
    assert listed.virial == pytest.approx(full.virial)
    assert np.allclose(listed.forces, full.forces)
    assert potential.neighbor_list.n_rebuilds == 1


def test_lennard_jones_and_coulomb_share_one_neighbor_list():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [5.0, 5.0, 5.0],
            [8.0, 5.0, 5.0],
        ]
    )
    system = ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(4),
        10.0,
        charges=[1.0, -1.0, 1.0, -1.0],
    )
    full = LennardJones(cutoff=2.5) + Coulomb(cutoff=3.0)
    expected = full.compute(system)

    shared = VerletNeighborList(cutoff=3.0, skin=0.3)
    listed = LennardJones(cutoff=2.5, neighbor_list=shared) + Coulomb(
        cutoff=3.0, neighbor_list=shared
    )
    result = listed.compute(system)
    assert shared.n_rebuilds == 1
    assert result.energy == pytest.approx(expected.energy, rel=1e-12)
    assert result.virial == pytest.approx(expected.virial, rel=1e-12)
    assert np.allclose(result.forces, expected.forces, atol=1e-12)


def test_shared_list_rejects_potential_cutoff_that_is_too_large():
    shared = VerletNeighborList(cutoff=2.5, skin=0.3)
    with pytest.raises(ValueError, match="exceed"):
        Coulomb(cutoff=3.0, neighbor_list=shared)


def test_morse_minimum_and_force_derivative():
    potential = Morse(depth=2.0, alpha=1.7, r_e=1.4, cutoff=None)
    assert potential.pair_energy(1.4) == pytest.approx(-2.0)
    assert potential.pair_force(1.4) == pytest.approx(0.0, abs=1e-14)

    system = two_charges(r=1.8)
    force = potential.compute(system).forces[1, 0]
    h = 1e-6
    plus, minus = system.copy(), system.copy()
    plus.positions[1, 0] += h
    minus.positions[1, 0] -= h
    numerical = -(potential.energy(plus) - potential.energy(minus)) / (2 * h)
    assert force == pytest.approx(numerical, rel=1e-6, abs=1e-8)



@pytest.mark.parametrize(
    "potential, charges",
    [
        (Coulomb(cutoff=4.0, shift="force"), [1.0, -0.7]),
        (Morse(depth=1.2, alpha=1.3, r_e=1.1, cutoff=4.0, shift=True), [0.0, 0.0]),
    ],
)
def test_pair_potential_virial_matches_uniform_scaling(potential, charges):
    system = two_charges(r=1.8, charges=charges)
    virial = potential.compute(system).virial
    h = 1e-6
    energies = []
    for scale in (1.0 + h, 1.0 - h):
        scaled = ParticleSystem(
            system.positions * scale,
            system.velocities,
            system.masses,
            system.box_size * scale,
            charges=system.charges,
        )
        energies.append(potential.energy(scaled))
    numerical = -(energies[0] - energies[1]) / (2.0 * h)
    assert virial == pytest.approx(numerical, rel=1e-6, abs=1e-8)

def test_morse_neighbor_list_matches_full_evaluation():
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [4.0, 4.0, 4.0], [5.0, 4.0, 4.0]]
    )
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 12.0)
    full = Morse(cutoff=3.0).compute(system)
    listed = Morse(cutoff=3.0, neighbor_skin=0.4).compute(system)
    assert listed.energy == pytest.approx(full.energy)
    assert listed.virial == pytest.approx(full.virial)
    assert np.allclose(listed.forces, full.forces, atol=1e-12)


def test_charges_are_validated_and_preserved_by_copy():
    system = two_charges(charges=(1.0, -2.0))
    copied = system.copy()
    assert np.array_equal(copied.charges, system.charges)
    copied.charges[0] = 0.0
    assert system.charges[0] == 1.0

    with pytest.raises(ValueError, match="charges"):
        ParticleSystem(
            np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), 10.0, charges=[1.0]
        )
    with pytest.raises(ValueError, match="finite"):
        ParticleSystem(
            np.zeros((2, 3)),
            np.zeros((2, 3)),
            np.ones(2),
            10.0,
            charges=[1.0, np.nan],
        )


def test_system_io_roundtrip_preserves_charges_and_topology(tmp_path):
    topology = Topology()
    topology.add_bond(0, 1, k=20.0, r0=1.2)
    system = two_charges(r=1.2, charges=(0.5, -0.5))
    system.topology = topology
    path = tmp_path / "charged_system.npz"
    save_system(system, path)
    loaded = load_system(path)
    assert np.array_equal(loaded.charges, system.charges)
    assert loaded.topology.n_bonds == 1
    assert np.array_equal(loaded.topology.pairs, system.topology.pairs)


def test_old_system_files_without_charges_remain_readable(tmp_path):
    system = two_charges()
    path = tmp_path / "legacy_system.npz"
    np.savez_compressed(
        path,
        positions=system.positions,
        velocities=system.velocities,
        masses=system.masses,
        box_size=np.array(system.box_size),
    )
    loaded = load_system(path)
    assert np.array_equal(loaded.charges, np.zeros(2))


def test_electrostatic_and_morse_potentials_work_with_simulation_engine():
    system = two_charges(r=2.0, charges=(1.0, -1.0))
    potential = Coulomb(cutoff=4.0) + Morse(depth=0.2, alpha=1.0, r_e=2.0)
    result = SimulationEngine(system, potential, dt=0.001).run(steps=10, sample_every=1)
    assert np.all(np.isfinite(result.total))
    assert result.metadata["n_charged_particles"] == 2
    assert result.metadata["total_charge"] == pytest.approx(0.0)


def test_harmonic_bond_and_coulomb_can_be_combined():
    topology = Topology()
    topology.add_bond(0, 1, k=10.0, r0=1.5)
    system = two_charges(r=1.7, charges=(1.0, -1.0))
    system.topology = topology
    result = (HarmonicBond() + Coulomb(cutoff=None)).compute(system)
    assert np.isfinite(result.energy)
    assert np.all(np.isfinite(result.forces))
