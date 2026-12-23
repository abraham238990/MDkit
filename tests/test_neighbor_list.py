import numpy as np
import pytest

from mdkit import LennardJones, ParticleSystem, SimulationEngine, VelocityVerlet, VerletNeighborList


def dense_system(seed=3):
    s = ParticleSystem.lattice(6, density=0.8, temperature=1.2, seed=seed)
    s.positions += np.random.default_rng(seed).normal(0, 0.06, s.positions.shape)
    s.wrap()
    return s


def test_neighbor_list_matches_full_evaluation():
    s = dense_system()
    full = LennardJones(cutoff=2.5).compute(s)
    fast = LennardJones(cutoff=2.5, neighbor_skin=0.3).compute(s)
    assert fast.energy == pytest.approx(full.energy, rel=1e-12)
    assert fast.virial == pytest.approx(full.virial, rel=1e-10)
    assert np.allclose(fast.forces, full.forces, atol=1e-10)


def test_neighbor_list_trajectory_matches_full_trajectory():
    def run(potential):
        s = ParticleSystem.lattice(6, density=0.8, temperature=1.2, seed=9)
        eng = SimulationEngine(s, potential, VelocityVerlet(), dt=0.004)
        return s, eng.run(600, sample_every=100)

    s_full, r_full = run(LennardJones(cutoff=2.5))
    pot = LennardJones(cutoff=2.5, neighbor_skin=0.3)
    s_fast, r_fast = run(pot)
    assert np.allclose(r_full.total, r_fast.total, rtol=1e-9)
    assert np.max(np.abs(s_full.minimum_image(s_full.positions - s_fast.positions))) < 1e-6
    assert 1 < pot.n_rebuilds < 200  # the list is rebuilt, but not every step


def test_list_rebuilds_after_large_displacement():
    s = dense_system()
    pot = LennardJones(cutoff=2.5, neighbor_skin=0.3)
    pot.compute(s)
    pot.compute(s)
    assert pot.n_rebuilds == 1  # unchanged positions reuse the list
    s.positions[0] += 0.4
    s.wrap()
    moved = pot.compute(s)
    assert pot.n_rebuilds == 2
    assert moved.energy == pytest.approx(LennardJones(cutoff=2.5).compute(s).energy, rel=1e-12)


def test_neighbor_list_parameter_validation():
    with pytest.raises(ValueError, match="finite cutoff"):
        LennardJones(cutoff=None, neighbor_skin=0.3)
    with pytest.raises(ValueError, match="positive"):
        LennardJones(neighbor_skin=-0.1)
    small = ParticleSystem.lattice(4, density=0.8, temperature=1.0, seed=1)  # L ~ 4.3
    with pytest.raises(ValueError, match="neighbor_skin"):
        LennardJones(cutoff=2.0, neighbor_skin=0.5).compute(small)


def test_cell_list_matches_brute_force_candidates_in_2d_and_3d():
    for dim in (2, 3):
        rng = np.random.default_rng(120 + dim)
        box = 12.0
        positions = rng.uniform(0.0, box, size=(180, dim))
        # Explicitly include a close pair across the periodic boundary.
        positions[0] = 0.05
        positions[1] = box - 0.05
        system = ParticleSystem(positions, np.zeros_like(positions), np.ones(180), box)
        neighbor_list = VerletNeighborList(cutoff=2.0, skin=0.4)
        i, j = neighbor_list.get_pairs(system)

        assert np.all(i < j)
        assert len(set(zip(i.tolist(), j.tolist()))) == i.size

        displacement = system.minimum_image(positions[:, None, :] - positions[None, :, :])
        distance2 = np.einsum("ijk,ijk->ij", displacement, displacement)
        expected_i, expected_j = np.where(np.triu(distance2 < 2.4**2, k=1))
        assert set(zip(i.tolist(), j.tolist())) == set(
            zip(expected_i.tolist(), expected_j.tolist())
        )


def test_cell_list_does_not_build_full_distance_matrix(monkeypatch):
    system = ParticleSystem.lattice(8, density=0.6, temperature=1.0, seed=13)
    original = system.minimum_image
    seen_shapes = []

    def tracked_minimum_image(displacement):
        seen_shapes.append(displacement.shape)
        assert displacement.ndim == 2
        return original(displacement)

    monkeypatch.setattr(system, "minimum_image", tracked_minimum_image)
    VerletNeighborList(cutoff=2.0, skin=0.3).get_pairs(system)
    assert seen_shapes
    assert all(len(shape) == 2 for shape in seen_shapes)
