"""Regression tests for orthorhombic and triclinic periodic cells (v1.1.0)."""

from itertools import product

import numpy as np
import pytest

from mdkit import Ewald, LennardJones, ParticleMeshEwald, ParticleSystem, VerletNeighborList
from mdkit.analysis.rdf import radial_distribution
from mdkit.io.system import load_system, save_system
from mdkit.system.boundary import minimum_image


def _triclinic_box():
    # Lattice vectors are the columns. The non-right angles make fractional
    # component rounding differ from the true nearest-image solution.
    return np.array(
        [
            [12.0, 2.8, 1.2],
            [0.0, 11.0, 1.6],
            [0.0, 0.0, 10.0],
        ]
    )


def _random_system(box, n=100, seed=41):
    rng = np.random.default_rng(seed)
    fractional = rng.random((n, 3))
    positions = fractional @ np.asarray(box).T
    velocities = np.zeros_like(positions)
    return ParticleSystem(positions, velocities, np.ones(n), box=box)


def test_orthorhombic_box_wrap_volume_and_minimum_image():
    box = np.array([10.0, 8.0, 6.0])
    positions = np.array([[10.5, -0.5, 13.0], [1.0, 2.0, 3.0]])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(2), box_size=box)

    assert np.allclose(system.box_matrix, np.diag(box))
    assert system.volume == pytest.approx(480.0)
    assert system.minimum_image_radius == pytest.approx(3.0)
    assert np.all(system.fractional_positions() >= 0.0)
    assert np.all(system.fractional_positions() < 1.0)
    assert np.allclose(system.positions[0], [0.5, 7.5, 1.0])
    assert np.allclose(system.minimum_image([5.2, -4.2, 3.2]), [-4.8, 3.8, -2.8])


def test_triclinic_minimum_image_finds_nearest_lattice_vector():
    box = np.array([[10.0, 9.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 10.0]])
    fractional = np.array([[0.49, 0.49, 0.0]])
    displacement = fractional @ box.T
    actual = minimum_image(displacement, box)[0]

    # Component-wise rounding would leave the long [9.31, 1.96, 0] vector.
    assert np.linalg.norm(actual) < np.linalg.norm(displacement[0])
    assert np.allclose(actual, [0.31, -2.04, 0.0])

    translations = np.array(list(product(range(-2, 3), repeat=3)), dtype=float)
    images = displacement[0] - translations @ box.T
    reference = images[np.argmin(np.linalg.norm(images, axis=1))]
    assert np.allclose(actual, reference)


def test_triclinic_minimum_image_is_invariant_to_lattice_translations():
    box = _triclinic_box()
    rng = np.random.default_rng(3)
    displacements = rng.normal(size=(40, 3)) * 15.0
    shifts = rng.integers(-3, 4, size=(40, 3))
    translated = displacements + shifts @ box.T
    assert np.allclose(minimum_image(displacements, box), minimum_image(translated, box))


@pytest.mark.parametrize("box", [np.diag([12.0, 10.0, 9.0]), _triclinic_box()])
def test_neighbor_list_matches_brute_force_for_general_cells(box):
    system = _random_system(box, n=140)
    cutoff = 1.45
    skin = 0.25
    neighbor_list = VerletNeighborList(cutoff, skin)
    i, j = neighbor_list.get_pairs(system)

    displacement = minimum_image(
        system.positions[:, None, :] - system.positions[None, :, :], box
    )
    distance2 = np.einsum("ijk,ijk->ij", displacement, displacement)
    rows, cols = np.triu_indices(system.n_particles, k=1)
    expected = set(zip(rows[distance2[rows, cols] < (cutoff + skin) ** 2],
                        cols[distance2[rows, cols] < (cutoff + skin) ** 2]))
    assert set(zip(i.tolist(), j.tolist())) == expected


def test_lennard_jones_direct_and_neighbor_list_agree_in_triclinic_cell():
    box = _triclinic_box()
    system = _random_system(box, n=75, seed=8)
    direct = LennardJones(cutoff=2.2, exclude_bonded=False).compute(system)
    listed = LennardJones(
        cutoff=2.2, neighbor_skin=0.3, exclude_bonded=False
    ).compute(system)
    assert listed.energy == pytest.approx(direct.energy, abs=1e-11)
    assert listed.virial == pytest.approx(direct.virial, abs=1e-10)
    assert np.allclose(listed.forces, direct.forces, atol=1e-10)


def test_triclinic_system_roundtrip_and_copy(tmp_path):
    system = _random_system(_triclinic_box(), n=12)
    copied = system.copy()
    assert np.allclose(copied.box_matrix, system.box_matrix)
    assert np.allclose(copied.positions, system.positions)

    path = tmp_path / "triclinic_system.npz"
    save_system(system, path)
    restored = load_system(path)
    assert np.allclose(restored.box_matrix, system.box_matrix)
    assert np.allclose(restored.positions, system.positions)
    assert restored.volume == pytest.approx(system.volume)


def test_rdf_uses_cell_volume_and_unique_image_radius():
    system = _random_system(np.diag([12.0, 10.0, 8.0]), n=50)
    trajectory = np.stack([system.positions, system.positions])
    r, g = radial_distribution(trajectory, system.box_matrix, n_bins=20)
    assert r.shape == g.shape == (20,)
    with pytest.raises(ValueError, match="unique-image radius"):
        radial_distribution(trajectory, system.box_matrix, n_bins=20, r_max=4.1)


def test_ewald_supports_triclinic_reciprocal_lattice():
    box = _triclinic_box()
    positions = np.array([[2.1, 3.2, 4.1], [6.4, 5.2, 4.4], [8.2, 8.1, 7.3]])
    charges = np.array([1.0, -0.4, -0.6])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3),
                            box=box, charges=charges)
    potential = Ewald(alpha=0.35, real_cutoff=4.0, kmax=6, exclude_bonded=False)
    result = potential.compute(system)
    assert np.isfinite(result.energy)
    assert np.all(np.isfinite(result.forces))


def test_pme_triclinic_force_is_energy_gradient():
    box = _triclinic_box()
    positions = np.array([[2.1, 3.2, 4.1], [6.4, 5.2, 4.4], [8.2, 8.1, 7.3]])
    charges = np.array([1.0, -0.4, -0.6])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3),
                            box=box, charges=charges)
    potential = ParticleMeshEwald(
        alpha=0.35, real_cutoff=4.0, mesh=16, exclude_bonded=False
    )
    result = potential.compute(system)

    step = 1e-5
    particle, axis = 0, 1
    original = system.positions[particle, axis]
    system.positions[particle, axis] = original + step
    e_plus = potential.compute(system).energy
    system.positions[particle, axis] = original - step
    e_minus = potential.compute(system).energy
    system.positions[particle, axis] = original
    numerical_force = -(e_plus - e_minus) / (2.0 * step)
    assert result.forces[particle, axis] == pytest.approx(numerical_force, abs=2e-7)


def test_bonded_analysis_uses_triclinic_minimum_image():
    from mdkit.analysis.bonded import bond_lengths, unwrap_molecules
    from mdkit import Topology

    box = np.array([[10.0, 8.8, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 10.0]])
    topology = Topology.chain(2, n_chains=1, k=1.0, r0=1.0)
    fractional = np.array([[0.02, 0.48, 0.2], [0.98, 0.52, 0.2]])
    positions = fractional @ box.T

    lengths = bond_lengths(positions, topology, box)
    whole = unwrap_molecules(positions, topology, box)
    assert lengths[0] == pytest.approx(np.linalg.norm(whole[1] - whole[0]))
    assert lengths[0] < 1.0


def test_isotropic_barostat_preserves_triclinic_cell_shape():
    from mdkit import IdealGas, MonteCarloBarostat

    class FixedProposalRNG:
        def uniform(self, low, high):
            return 0.015

        def random(self):
            return 1e-300

    box = _triclinic_box()
    system = _random_system(box, n=8)
    potential = IdealGas()
    current = potential.compute(system)
    barostat = MonteCarloBarostat(
        pressure=0.0, temperature=1.0, max_log_volume_change=0.02, seed=2
    )
    barostat._rng = FixedProposalRNG()
    barostat.attempt(system, potential, current)

    scale = np.linalg.norm(system.box_matrix[:, 0]) / np.linalg.norm(box[:, 0])
    assert scale != pytest.approx(1.0)
    assert np.allclose(system.box_matrix, box * scale)



def test_simulation_result_metadata_keeps_triclinic_box():
    from mdkit import IdealGas, SimulationEngine, VelocityVerlet

    box = _triclinic_box()
    system = _random_system(box, n=5, seed=19)
    result = SimulationEngine(
        system, IdealGas(), VelocityVerlet(), dt=0.01
    ).run(steps=4, sample_every=1, save_trajectory_every=1)

    assert np.allclose(result.metadata["box_matrix"], box)
    assert np.allclose(result.metadata["box_size"], box)


def test_neighbor_list_rebuilds_when_cell_matrix_changes():
    system = _random_system(np.diag([12.0, 10.0, 9.0]), n=60)
    neighbor_list = VerletNeighborList(cutoff=1.4, skin=0.25)
    neighbor_list.get_pairs(system)
    rebuilds = neighbor_list.n_rebuilds

    system.set_box(np.diag([13.0, 10.5, 9.5]))
    neighbor_list.get_pairs(system)
    assert neighbor_list.n_rebuilds == rebuilds + 1


def test_triclinic_ewald_and_pme_agree():
    box = _triclinic_box()
    positions = np.array([[2.1, 3.2, 4.1], [6.4, 5.2, 4.4], [8.2, 8.1, 7.3]])
    charges = np.array([1.0, -0.4, -0.6])
    system = ParticleSystem(
        positions, np.zeros_like(positions), np.ones(3), box=box, charges=charges
    )
    ewald = Ewald(
        alpha=0.35, real_cutoff=4.0, kmax=8, exclude_bonded=False
    ).compute(system)
    pme = ParticleMeshEwald(
        alpha=0.35, real_cutoff=4.0, mesh=32, exclude_bonded=False
    ).compute(system)

    assert pme.energy == pytest.approx(ewald.energy, abs=2e-5)
    assert np.allclose(pme.forces, ewald.forces, atol=2e-4)
    assert pme.virial == pytest.approx(ewald.virial, abs=2e-4)


def test_legacy_npz_with_scalar_box_size_still_loads(tmp_path):
    path = tmp_path / "legacy_scalar_system.npz"
    positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    velocities = np.zeros_like(positions)
    np.savez_compressed(
        path,
        positions=positions,
        velocities=velocities,
        masses=np.ones(2),
        box_size=np.array(10.0),
    )

    restored = load_system(path)
    assert restored.box_size == pytest.approx(10.0)
    assert np.array_equal(restored.positions, positions)
