import numpy as np
import pytest

from mdkit import LennardJones, ParticleSystem


def two_particles(r, box=10.0):
    pos = np.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]])
    return ParticleSystem(pos, np.zeros((2, 3)), np.ones(2), box)


def test_minimum_at_two_to_one_sixth():
    lj = LennardJones(cutoff=None)
    r_min = 2 ** (1 / 6)
    assert lj.pair_energy(r_min) == pytest.approx(-1.0)
    assert lj.pair_force(r_min) == pytest.approx(0.0, abs=1e-12)


def test_zero_crossing_at_sigma():
    assert LennardJones(cutoff=None).pair_energy(1.0) == pytest.approx(0.0, abs=1e-12)


def test_two_particle_energy_matches_analytic():
    lj = LennardJones(cutoff=None)
    r = 1.3
    res = lj.compute(two_particles(r))
    assert res.energy == pytest.approx(float(lj.pair_energy(r)))
    # Newton's third law and sign (repulsive at r < r_min)
    assert np.allclose(res.forces[0], -res.forces[1])
    res_close = lj.compute(two_particles(1.0))
    assert res_close.forces[1, 0] > 0  # pushed away along +x


def test_shifted_energy_is_zero_at_cutoff():
    lj = LennardJones(cutoff=2.5, shift=True)
    res = lj.compute(two_particles(2.4999999))
    assert res.energy == pytest.approx(0.0, abs=1e-6)
    assert lj.compute(two_particles(2.6)).energy == 0.0


def test_forces_match_numerical_derivative():
    """F = -dU/dx by central finite differences on a random configuration."""
    rng = np.random.default_rng(0)
    s = ParticleSystem.lattice(6, density=0.7, temperature=1.0, seed=0)
    s.positions += rng.normal(0, 0.05, s.positions.shape)
    s.wrap()
    lj = LennardJones()
    f = lj.forces(s)

    h = 1e-6
    for i, d in [(0, 0), (5, 1), (113, 2), (200, 0)]:
        sp, sm = s.copy(), s.copy()
        sp.positions[i, d] += h
        sm.positions[i, d] -= h
        f_num = -(lj.energy(sp) - lj.energy(sm)) / (2 * h)
        assert f[i, d] == pytest.approx(f_num, rel=1e-5, abs=1e-6)


def test_net_force_is_zero():
    s = ParticleSystem.lattice(6, 0.8, 1.0, seed=2)
    s.positions += np.random.default_rng(1).normal(0, 0.05, s.positions.shape)
    assert np.allclose(LennardJones().forces(s).sum(axis=0), 0.0, atol=1e-10)


def test_interaction_through_periodic_boundary():
    pos = np.array([[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]])  # image distance 0.4
    s = ParticleSystem(pos, np.zeros((2, 3)), np.ones(2), 10.0)
    lj = LennardJones(cutoff=2.5)
    assert lj.compute(s).energy > 0  # strongly repulsive


def test_cutoff_larger_than_half_box_raises():
    s = two_particles(1.0, box=4.0)
    with pytest.raises(ValueError):
        LennardJones(cutoff=2.5).compute(s)


def test_virial_matches_volume_derivative():
    """Virial theorem: sum r.F = -d U / d ln(lambda) under uniform scaling."""
    s = ParticleSystem.lattice(6, density=0.8, temperature=1.0, seed=4)
    s.positions += np.random.default_rng(2).normal(0, 0.08, s.positions.shape)
    s.wrap()
    lj = LennardJones(cutoff=2.5, shift=True)
    virial = lj.compute(s).virial

    def u_scaled(lam):
        t = ParticleSystem(s.positions * lam, s.velocities, s.masses, s.box_size * lam)
        return lj.energy(t)

    h = 1e-5
    dU_dlnlam = (u_scaled(1 + h) - u_scaled(1 - h)) / (2 * h)
    assert virial == pytest.approx(-dU_dlnlam, rel=1e-4)


def test_force_shifted_lennard_jones_energy_and_force_are_continuous_at_cutoff():
    cutoff = 2.5
    lj = LennardJones(cutoff=cutoff, force_shift=True)

    just_inside = lj.compute(two_particles(cutoff - 1e-7))
    at_cutoff = lj.compute(two_particles(cutoff))
    assert just_inside.energy == pytest.approx(0.0, abs=1e-8)
    assert just_inside.forces[1, 0] == pytest.approx(0.0, abs=2e-7)
    assert at_cutoff.energy == pytest.approx(0.0, abs=1e-14)
    assert np.allclose(at_cutoff.forces, 0.0)


def test_force_shifted_lennard_jones_force_matches_energy_derivative():
    lj = LennardJones(cutoff=2.5, force_shift=True)
    r, h = 1.7, 1e-6
    numerical = -(lj.energy(two_particles(r + h)) - lj.energy(two_particles(r - h))) / (2 * h)
    analytical = lj.compute(two_particles(r)).forces[1, 0]
    assert analytical == pytest.approx(numerical, rel=1e-6)


def test_force_shifted_lennard_jones_with_neighbor_list_matches_full():
    system = ParticleSystem.lattice(5, density=0.55, temperature=1.0, seed=24)
    system.positions += np.random.default_rng(4).normal(0.0, 0.04, system.positions.shape)
    system.wrap()
    full = LennardJones(cutoff=2.5, force_shift=True).compute(system)
    listed = LennardJones(cutoff=2.5, force_shift=True, neighbor_skin=0.3).compute(system)
    assert listed.energy == pytest.approx(full.energy, rel=1e-11, abs=1e-11)
    assert listed.virial == pytest.approx(full.virial, rel=1e-10, abs=1e-10)
    assert np.allclose(listed.forces, full.forces, rtol=1e-10, atol=1e-10)


def test_force_shift_requires_finite_cutoff():
    with pytest.raises(ValueError, match="finite cutoff"):
        LennardJones(cutoff=None, force_shift=True)


def test_force_shift_tail_corrections_are_rejected():
    lj = LennardJones(cutoff=2.5, force_shift=True)
    with pytest.raises(ValueError, match="force-shifted"):
        lj.tail_energy_per_particle(0.8)
    with pytest.raises(ValueError, match="force-shifted"):
        lj.tail_pressure(0.8)


def test_force_shifted_lennard_jones_virial_matches_volume_derivative():
    system = ParticleSystem.lattice(5, density=0.5, temperature=1.0, seed=18)
    system.positions += np.random.default_rng(8).normal(0.0, 0.035, system.positions.shape)
    system.wrap()
    potential = LennardJones(cutoff=2.5, force_shift=True)
    virial = potential.compute(system).virial

    def scaled_energy(scale):
        scaled = ParticleSystem(
            system.positions * scale,
            system.velocities,
            system.masses,
            system.box_size * scale,
        )
        return potential.energy(scaled)

    h = 1e-5
    derivative = (scaled_energy(1.0 + h) - scaled_energy(1.0 - h)) / (2.0 * h)
    assert virial == pytest.approx(-derivative, rel=2e-4, abs=2e-5)
