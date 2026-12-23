import warnings

import numpy as np
import pytest

from mdkit import (
    EulerCromer,
    HarmonicBond,
    IdealGas,
    LangevinBAOAB,
    Leapfrog,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    Topology,
    VelocityVerlet,
    Verlet,
    bond_lengths,
)


def dimer(r=1.2, k=10.0, r0=1.0, masses=(1.0, 1.0), box=20.0, velocities=None):
    pos = np.array([[10.0, 10.0, 10.0], [10.0 + r, 10.0, 10.0]])
    vel = np.zeros((2, 3)) if velocities is None else velocities
    topo = Topology()
    topo.add_bond(0, 1, k=k, r0=r0)
    return ParticleSystem(pos, vel, np.array(masses), box, topology=topo)


def random_chain_system(seed=0, k=40.0):
    s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=k, r0=1.0, seed=seed)
    s.positions += np.random.default_rng(seed).normal(0, 0.05, s.positions.shape)
    s.wrap()
    return s


# ------------------------------------------------------------------ energy / force


def test_pair_functions_and_minimum():
    assert HarmonicBond.pair_energy(1.0, 5.0, 1.0) == 0.0
    assert HarmonicBond.pair_energy(1.5, 4.0, 1.0) == pytest.approx(0.5)
    assert HarmonicBond.pair_force(1.5, 4.0, 1.0) == pytest.approx(-2.0)  # attractive
    assert HarmonicBond.pair_force(0.5, 4.0, 1.0) == pytest.approx(2.0)  # repulsive


def test_two_particle_energy_forces_and_newton():
    res = HarmonicBond().compute(dimer(r=1.3, k=7.0, r0=1.0))
    assert res.energy == pytest.approx(0.5 * 7.0 * 0.3**2)
    assert np.allclose(res.forces[0], -res.forces[1])
    assert res.forces[0, 0] == pytest.approx(7.0 * 0.3)  # pulled towards particle 1 (+x)
    assert res.virial == pytest.approx(-7.0 * 0.3 * 1.3)


def test_forces_match_numerical_derivative_across_periodic_boundary():
    s = random_chain_system(seed=3)
    # force a bond to straddle the boundary
    s.positions[0] = [0.1, 1.0, 1.0]
    s.positions[1] = [s.box_size - 0.8, 1.0, 1.0]
    pot = HarmonicBond()
    f = pot.forces(s)
    h = 1e-6
    for idx, d in [(0, 0), (1, 0), (5, 1), (13, 2), (31, 0)]:
        sp, sm = s.copy(), s.copy()
        sp.positions[idx, d] += h
        sm.positions[idx, d] -= h
        assert f[idx, d] == pytest.approx(-(pot.energy(sp) - pot.energy(sm)) / (2 * h), abs=1e-5)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-10)


def test_virial_matches_volume_derivative():
    s = random_chain_system(seed=4)
    pot = HarmonicBond()
    virial = pot.compute(s).virial

    def u_scaled(lam):
        t = ParticleSystem(
            s.positions * lam, s.velocities, s.masses, s.box_size * lam, topology=s.topology
        )
        return pot.energy(t)

    h = 1e-6
    assert virial == pytest.approx(-(u_scaled(1 + h) - u_scaled(1 - h)) / (2 * h), rel=1e-5)


def test_per_bond_parameters_override_defaults():
    s = dimer(k=7.0, r0=1.0)
    s.topology = Topology()
    s.topology.add_bond(0, 1)  # nothing set on the bond
    assert HarmonicBond(k=3.0, r0=1.0).energy(s) == pytest.approx(0.5 * 3.0 * 0.2**2)
    t = Topology()
    t.add_bond(0, 1, k=9.0)  # r0 from the default
    s.topology = t
    assert HarmonicBond(k=3.0, r0=1.1).energy(s) == pytest.approx(0.5 * 9.0 * 0.1**2)


def test_missing_parameters_topology_and_limits():
    s = dimer()
    s.topology = Topology()
    s.topology.add_bond(0, 1)
    with pytest.raises(ValueError, match="no k or r0"):
        HarmonicBond().compute(s)
    with pytest.raises(ValueError, match="Topology"):
        HarmonicBond().compute(ParticleSystem.lattice(3, 0.5, 1.0, seed=1))
    s.topology = Topology()  # zero bonds is fine
    res = HarmonicBond().compute(s)
    assert res.energy == 0.0 and not res.forces.any()
    with pytest.raises(ValueError):
        HarmonicBond(k=-1.0)
    big = dimer(r=9.0, r0=11.0, box=20.0)
    with pytest.raises(ValueError, match="rest length"):
        HarmonicBond().compute(big)


# ------------------------------------------------------------- dynamics / physics


@pytest.mark.parametrize("masses", [(1.0, 1.0), (1.0, 3.0)])
def test_dimer_oscillation_period(masses):
    """A bonded pair vibrates with omega = sqrt(k/mu), mu = m1 m2 / (m1 + m2)."""
    k = 10.0
    mu = masses[0] * masses[1] / sum(masses)
    s = dimer(r=1.2, k=k, r0=1.0, masses=masses)
    res = SimulationEngine(s, HarmonicBond(), VelocityVerlet(), dt=0.002).run(
        4000, sample_every=100, save_trajectory_every=1
    )
    r = bond_lengths(res.trajectory, s.topology, s.box_size)[:, 0] - 1.0
    t = res.frame_times
    up = np.flatnonzero((r[:-1] < 0) & (r[1:] >= 0))
    cross = t[up] - r[up] * (t[up + 1] - t[up]) / (r[up + 1] - r[up])
    period = np.mean(np.diff(cross))
    assert len(up) >= 4
    assert period == pytest.approx(2 * np.pi / np.sqrt(k / mu), rel=1e-3)
    assert res.energy_drift() < 1e-4


def test_nve_energy_and_momentum_conservation_with_lj_and_bonds():
    s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=100.0, r0=1.0, seed=5)
    pot = LennardJones(cutoff=1.9, neighbor_skin=0.2) + HarmonicBond()
    res = SimulationEngine(s, pot, VelocityVerlet(), dt=0.002).run(3000, sample_every=50)
    assert res.energy_drift() < 2e-3
    assert np.allclose(res.momentum, 0.0, atol=1e-9)
    assert res.metadata["n_bonds"] == s.topology.n_bonds == 56


@pytest.mark.parametrize("integrator", [EulerCromer, Verlet, Leapfrog, VelocityVerlet])
def test_bonded_system_runs_with_every_deterministic_integrator(integrator):
    s = ParticleSystem.chains(4, 8, 0.8, 0.8, k=50.0, r0=1.0, seed=6)
    pot = LennardJones(cutoff=1.9) + HarmonicBond()
    res = SimulationEngine(s, pot, integrator(), dt=0.002).run(300, sample_every=30)
    assert np.all(np.isfinite(res.total))
    assert res.energy_drift() < 0.1  # Euler-Cromer is first order, hence the loose bound


def test_second_order_integrators_agree_on_bonded_system():
    def run(integrator):
        s = ParticleSystem.chains(4, 8, 0.8, 1.0, k=50.0, r0=1.0, seed=7)
        pot = LennardJones(cutoff=1.9) + HarmonicBond()
        SimulationEngine(s, pot, integrator, dt=0.002).run(200, sample_every=50)
        return s.positions

    ref = run(VelocityVerlet())
    for other in (Verlet(), Leapfrog()):
        assert np.max(np.abs(run(other) - ref)) < 1e-8


def test_langevin_nvt_on_bonded_system_reaches_target_temperature():
    s = ParticleSystem.chains(4, 8, 0.8, 2.0, k=50.0, r0=1.0, seed=8)
    pot = LennardJones(cutoff=1.9, neighbor_skin=0.2) + HarmonicBond()
    eng = SimulationEngine(s, pot, LangevinBAOAB(1.0, gamma=2.0, seed=3), dt=0.003)
    eng.run(3000, sample_every=100)
    res = eng.run(10000, sample_every=20)
    assert res.temperature.mean() == pytest.approx(1.0, abs=0.04)
    assert res.metadata["ensemble"] == "NVT"


def _boltzmann_stats(k, r0, temperature):
    integ = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x / 2.x
    width = 12 * np.sqrt(temperature / k)
    r = np.linspace(max(r0 - width, 1e-6), r0 + width, 20001)
    w = r**2 * np.exp(-k * (r - r0) ** 2 / (2 * temperature))
    w /= integ(w, r)
    return integ(w * r, r), integ(w * (r - r0) ** 2, r)


def test_bond_length_statistics_match_boltzmann_distribution():
    """Ideal bead-spring chains: bonds are independent with P(r) ~ r^2 exp(-k (r-r0)^2 / 2T)."""
    k, r0, temp = 50.0, 1.0, 1.0
    s = ParticleSystem.chains(4, 8, 0.8, temp, k=k, r0=r0, seed=9)
    eng = SimulationEngine(s, HarmonicBond(), LangevinBAOAB(temp, gamma=2.0, seed=4), dt=0.004)
    eng.run(3000, sample_every=500)
    res = eng.run(40000, sample_every=500, save_trajectory_every=20)
    lengths = bond_lengths(res.trajectory, s.topology, s.box_size)
    mean_r, var_r = _boltzmann_stats(k, r0, temp)
    assert lengths.mean() == pytest.approx(mean_r, abs=0.003)
    assert np.mean((lengths - r0) ** 2) == pytest.approx(var_r, rel=0.04)


# ----------------------------------------------------------------- time-step hint


def test_max_frequency_bound():
    equal = dimer(k=10.0, masses=(2.0, 2.0))
    assert HarmonicBond().max_frequency(equal) == pytest.approx(np.sqrt(2 * 10.0 / 2.0))
    unequal = dimer(k=10.0, masses=(1.0, 3.0))
    exact = np.sqrt(10.0 * (1 / 1.0 + 1 / 3.0))
    bound = HarmonicBond().max_frequency(unequal)
    assert exact <= bound <= 1.15 * exact  # conservative, but not wildly
    s = ParticleSystem.chains(6, 36, 0.5, 1.0, k=25.0, r0=1.0, seed=1)  # one long chain
    assert HarmonicBond().max_frequency(s) == pytest.approx(np.sqrt(4 * 25.0))
    assert HarmonicBond().max_frequency(ParticleSystem.lattice(3, 0.5, 1.0, seed=1)) is None
    assert LennardJones().max_frequency(s) is None


def test_engine_warns_when_dt_cannot_resolve_the_bond():
    s = dimer(k=400.0)
    with pytest.warns(UserWarning, match="omega_max"):
        SimulationEngine(s, HarmonicBond(), dt=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SimulationEngine(s, HarmonicBond(), dt=0.002)
        SimulationEngine(ParticleSystem.lattice(3, 0.5, 1.0, seed=1), IdealGas(), dt=0.05)
