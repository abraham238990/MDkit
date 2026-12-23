"""Regression tests for neighbor-list optimizations introduced in MDkit 1.2.0."""

import numpy as np
import pytest

from mdkit import (
    Coulomb,
    LennardJones,
    NeighborListManager,
    ParticleSystem,
    VerletNeighborList,
)


def _brute_force_pairs(system, radius):
    displacement = system.minimum_image(
        system.positions[:, None, :] - system.positions[None, :, :]
    )
    distance2 = np.einsum("ijk,ijk->ij", displacement, displacement)
    return set(zip(*np.where(np.triu(distance2 < radius**2, k=1))))


def test_chunked_cell_list_matches_brute_force_without_duplicate_pairs():
    rng = np.random.default_rng(20261220)
    box = np.array([[12.0, 1.2, 0.4], [0.0, 11.0, 0.8], [0.0, 0.0, 10.0]])
    fractional = rng.random((240, 3))
    positions = fractional @ box.T
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(240), box)

    neighbor_list = VerletNeighborList(
        cutoff=1.7, skin=0.25, max_pairs_per_chunk=11
    )
    i, j = neighbor_list.get_pairs(system)

    assert np.all(i < j)
    assert len(set(zip(i.tolist(), j.tolist()))) == i.size
    assert set(zip(i.tolist(), j.tolist())) == _brute_force_pairs(system, 1.95)
    assert neighbor_list.last_candidate_checks >= neighbor_list.n_pairs


def test_dense_cell_pair_generation_respects_chunk_limit(monkeypatch):
    rng = np.random.default_rng(71)
    positions = 5.0 + rng.uniform(-0.1, 0.1, size=(70, 3))
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(70), 12.0)
    chunk_limit = 17
    original = system.minimum_image
    block_sizes = []

    def tracked_minimum_image(displacement):
        block_sizes.append(displacement.shape[0])
        assert displacement.shape[0] <= chunk_limit
        return original(displacement)

    monkeypatch.setattr(system, "minimum_image", tracked_minimum_image)
    neighbor_list = VerletNeighborList(
        cutoff=2.0, skin=0.3, max_pairs_per_chunk=chunk_limit
    )
    i, j = neighbor_list.get_pairs(system)

    assert i.size == 70 * 69 // 2
    assert neighbor_list.last_candidate_checks == 70 * 69 // 2
    assert block_sizes and max(block_sizes) <= chunk_limit


def test_adaptive_rebuild_uses_two_largest_displacements():
    rng = np.random.default_rng(9)
    positions = rng.uniform(0.0, 10.0, size=(80, 3))
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(80), 10.0)
    adaptive = VerletNeighborList(cutoff=1.5, skin=0.4, adaptive=True)
    conservative = VerletNeighborList(cutoff=1.5, skin=0.4, adaptive=False)

    adaptive.get_pairs(system)
    conservative.get_pairs(system)
    system.positions[0, 0] += 0.21
    adaptive.get_pairs(system)
    conservative.get_pairs(system)

    assert adaptive.n_rebuilds == 1
    assert conservative.n_rebuilds == 2
    assert adaptive.last_max_displacement == pytest.approx(0.21)
    assert adaptive.last_displacement_sum == pytest.approx(0.21)

    system.positions[1, 1] += 0.23
    adaptive.get_pairs(system)
    assert adaptive.n_rebuilds == 2
    assert adaptive.last_displacement_sum > adaptive.skin


def test_neighbor_list_rebuilds_when_box_changes():
    system = ParticleSystem.lattice(4, density=0.5, temperature=0.0, seed=17)
    neighbor_list = VerletNeighborList(cutoff=1.5, skin=0.2)
    neighbor_list.get_pairs(system)
    system.set_box(system.box_matrix * 1.02)
    neighbor_list.get_pairs(system)
    assert neighbor_list.n_rebuilds == 2


def test_manager_keeps_separate_lists_for_interaction_classes_and_cutoffs():
    manager = NeighborListManager(skin=0.25, max_pairs_per_chunk=128)
    lj = manager.for_interaction("Lennard-Jones", cutoff=2.5)
    lj_again = manager.for_interaction("lennard-jones", cutoff=2.5)
    coulomb = manager.for_interaction("coulomb", cutoff=3.0)
    morse = manager.for_interaction("morse", cutoff=2.5)

    assert lj is lj_again
    assert len(manager) == 3
    assert len({id(lj), id(coulomb), id(morse)}) == 3
    assert lj.cutoff == morse.cutoff == 2.5
    assert coulomb.cutoff == 3.0
    assert manager.statistics()


def test_neighbor_list_statistics_are_available_after_build():
    system = ParticleSystem.lattice(4, density=0.5, temperature=0.0, seed=23)
    neighbor_list = VerletNeighborList(cutoff=1.5, skin=0.2)
    neighbor_list.get_pairs(system)
    stats = neighbor_list.statistics()

    assert stats["n_rebuilds"] == 1
    assert stats["n_checks"] == 1
    assert stats["n_pairs"] == neighbor_list.n_pairs
    assert stats["last_occupied_cells"] > 0
    assert stats["last_max_cell_occupancy"] > 0
    assert stats["last_candidate_checks"] >= stats["n_pairs"]


def test_manager_lists_work_with_separate_pair_potentials():
    system = ParticleSystem.lattice(4, density=0.3, temperature=0.5, seed=31)
    system.charges = (-1.0) ** np.arange(system.n_particles)
    manager = NeighborListManager(skin=0.2, max_pairs_per_chunk=23)
    lj_list = manager.for_interaction("lj", cutoff=1.5)
    coulomb_list = manager.for_interaction("coulomb", cutoff=2.0)

    listed = LennardJones(cutoff=1.5, neighbor_list=lj_list) + Coulomb(
        cutoff=2.0, neighbor_list=coulomb_list
    )
    direct = LennardJones(cutoff=1.5) + Coulomb(cutoff=2.0)
    listed_result = listed.compute(system)
    direct_result = direct.compute(system)

    assert listed_result.energy == pytest.approx(direct_result.energy, rel=1e-12)
    assert np.allclose(listed_result.forces, direct_result.forces, rtol=1e-11, atol=1e-11)
    assert manager.statistics()["lj (cutoff=1.5, skin=0.2)"]["n_rebuilds"] == 1
    assert manager.statistics()["coulomb (cutoff=2, skin=0.2)"]["n_rebuilds"] == 1
