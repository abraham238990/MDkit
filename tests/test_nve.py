import numpy as np

from mdkit import LennardJones, ParticleSystem, SimulationEngine, VelocityVerlet


def run(dt, steps, seed=7, n_side=6, density=0.8, T=1.0):
    s = ParticleSystem.lattice(n_side, density, T, seed=seed)
    eng = SimulationEngine(s, LennardJones(), VelocityVerlet(), dt=dt)
    return eng.run(steps, sample_every=10, save_trajectory_every=10)


def test_energy_conservation():
    res = run(dt=0.002, steps=2000)
    assert res.energy_drift() < 1e-3


def test_momentum_conserved():
    res = run(dt=0.002, steps=1000)
    assert np.allclose(res.momentum, 0.0, atol=1e-10)


def test_smaller_timestep_improves_conservation():
    """Energy fluctuations of velocity Verlet scale ~ dt^2."""
    t_total = 2.0
    fluct = {}
    for dt in (0.008, 0.004, 0.002):
        res = run(dt=dt, steps=int(round(t_total / dt)))
        fluct[dt] = np.std(res.total)
    assert fluct[0.004] < fluct[0.008]
    assert fluct[0.002] < fluct[0.004]
    ratio = fluct[0.008] / fluct[0.004]
    assert 2.5 < ratio < 6.0  # ~4 for a second-order method


def test_time_reversibility():
    s = ParticleSystem.lattice(6, 0.7, 1.0, seed=5)
    x0 = s.positions.copy()
    eng = SimulationEngine(s, LennardJones(), dt=0.002)
    eng.run(200)
    s.velocities *= -1
    eng = SimulationEngine(s, LennardJones(), dt=0.002)
    eng.run(200)
    dx = s.minimum_image(s.positions - x0)
    assert np.max(np.abs(dx)) < 1e-6


def test_same_seed_same_trajectory():
    a = run(0.004, 200, seed=11)
    b = run(0.004, 200, seed=11)
    assert np.array_equal(a.trajectory, b.trajectory)


def test_2d_nve_runs():
    s = ParticleSystem.lattice(6, density=0.7, temperature=0.8, dim=2, seed=1)
    res = SimulationEngine(s, LennardJones(), dt=0.003).run(500, sample_every=25)
    assert res.energy_drift() < 5e-3
