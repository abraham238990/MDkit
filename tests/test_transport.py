import warnings

import numpy as np
import pytest

from mdkit import (
    IdealGas,
    LangevinBAOAB,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    diffusion_coefficient,
    diffusion_from_msd,
    diffusion_from_vacf,
    green_kubo_running_integral,
    mean_squared_displacement,
    unwrap_trajectory,
    velocity_autocorrelation,
)
from mdkit.io.trajectory import load_result, save_result

# ------------------------------------------------------------------ unwrapping


def test_unwrap_recovers_straight_line_across_boundaries():
    box = 5.0
    t = np.arange(40)[:, None, None]
    true = 0.7 * t * np.array([[[1.0, -0.6, 0.3]]]) + 1.0  # (40, 1, 3)
    wrapped = true - box * np.floor(true / box)
    assert np.allclose(unwrap_trajectory(wrapped, box), true)


def test_unwrap_warns_when_frames_are_too_sparse():
    wrapped = np.array([[[0.5, 0.5]], [[0.5 + 3.0, 0.5]], [[0.5 + 6.0, 0.5]]]) % 10.0
    with pytest.warns(UserWarning, match="box_size/4"):
        unwrap_trajectory(wrapped, 10.0)


# --------------------------------------------------------------------- MSD / VACF


def test_msd_fft_matches_direct_method():
    rng = np.random.default_rng(0)
    r = np.cumsum(rng.normal(size=(250, 7, 3)), axis=0)
    kw = dict(box_size=1e9, frame_interval=0.5, unwrap=False)
    t_f, m_f = mean_squared_displacement(r, method="fft", **kw)
    t_d, m_d = mean_squared_displacement(r, method="direct", **kw)
    assert np.allclose(t_f, t_d)
    assert np.allclose(m_f, m_d, rtol=1e-9, atol=1e-9)
    assert m_f[0] == pytest.approx(0.0, abs=1e-9)


def test_msd_of_random_walk_grows_linearly():
    rng = np.random.default_rng(1)
    r = np.cumsum(rng.normal(size=(2000, 50, 3)), axis=0)  # variance 1 per component and step
    t, msd = mean_squared_displacement(
        r, box_size=1e9, frame_interval=1.0, unwrap=False, remove_com=False, max_lag=100
    )
    assert msd[50] == pytest.approx(3.0 * 50, rel=0.05)


def free_flight(n_side=4, steps=400, every=4, seed=3, dim=3):
    system = ParticleSystem.lattice(n_side, density=0.3, temperature=1.5, dim=dim, seed=seed)
    v2 = float(np.mean(np.sum(system.velocities**2, axis=1)))
    box = system.box_size
    engine = SimulationEngine(system, IdealGas(), VelocityVerlet(), dt=0.01)
    res = engine.run(steps, sample_every=every, save_trajectory_every=every, save_velocities=True)
    return res, v2, box


def test_ballistic_msd_is_exact_for_free_particles():
    """MSD(t) = <v^2> t^2 exactly, also after many wraps through the periodic box."""
    res, v2, box = free_flight(steps=1200, every=3)
    t, msd = mean_squared_displacement(res)
    assert t[1] == pytest.approx(3 * 0.01)
    assert res.trajectory.shape[0] == len(res.frame_times)
    assert np.allclose(msd, v2 * t**2, rtol=1e-8, atol=1e-10)
    # the particles really did cross the boundary
    assert np.sqrt(msd[-1]) > box


def test_vacf_is_constant_for_free_particles():
    res, v2, _ = free_flight()
    t, c = velocity_autocorrelation(res)
    assert np.allclose(c, v2, rtol=1e-9)
    _, cn = velocity_autocorrelation(res, normalize=True)
    assert np.allclose(cn, 1.0)


def test_vacf_fft_normalization_and_lag_zero():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(500, 20, 3))
    t, c = velocity_autocorrelation(v, frame_interval=0.1, remove_com=False)
    assert c[0] == pytest.approx(np.mean(np.sum(v**2, axis=2)), rel=1e-10)
    assert np.all(np.abs(c[1:]) < 0.15 * c[0])  # uncorrelated noise


def test_per_particle_shapes():
    res, _, _ = free_flight()
    t, msd, per = mean_squared_displacement(res, per_particle=True)
    assert per.shape == (len(t), res.trajectory.shape[1])
    assert np.allclose(per.mean(axis=1), msd)
    t, c, perc = velocity_autocorrelation(res, per_particle=True)
    assert np.allclose(perc.mean(axis=1), c)


def test_input_validation():
    res, _, _ = free_flight()
    with pytest.raises(ValueError, match="max_lag"):
        mean_squared_displacement(res, max_lag=10_000)
    with pytest.raises(ValueError, match="frame_interval"):
        velocity_autocorrelation(res.velocities)
    with pytest.raises(ValueError, match="box_size"):
        mean_squared_displacement(res.trajectory, frame_interval=0.1)
    with pytest.raises(ValueError, match="at least 2 particles"):
        mean_squared_displacement(
            res.trajectory[:, :1], box_size=res.metadata["box_size"], frame_interval=0.1
        )
    plain = SimulationEngine(ParticleSystem.lattice(3, 0.3, 1.0, seed=1), IdealGas(), dt=0.01).run(
        20, save_trajectory_every=2
    )
    with pytest.raises(ValueError, match="save_velocities"):
        velocity_autocorrelation(plain)
    with pytest.raises(ValueError, match="save_trajectory_every"):
        SimulationEngine(ParticleSystem.lattice(3, 0.3, 1.0, seed=1), IdealGas()).run(
            10, save_velocities=True
        )


# ------------------------------------------------- estimators on synthetic data


def test_diffusion_from_msd_recovers_known_slope():
    d_true = 0.37
    t = np.linspace(0, 10, 101)
    msd = 6.0 * d_true * t + 0.2  # 3D, with an offset
    est = diffusion_from_msd(t, msd, dim=3, window=(2, 8))
    assert est.value == pytest.approx(d_true, rel=1e-10)
    assert est.details["intercept"] == pytest.approx(0.2)
    assert est.details["slope_ratio"] == pytest.approx(1.0)


def test_diffusion_from_vacf_recovers_exponential_decay():
    gamma, temp, dim = 2.0, 1.5, 3
    t = np.linspace(0, 8, 801)
    c = dim * temp * np.exp(-gamma * t)
    est = diffusion_from_vacf(t, c, dim, window=(3, 7))
    assert est.value == pytest.approx(temp / gamma, rel=1e-3)
    assert green_kubo_running_integral(t, c, dim)[-1] == pytest.approx(temp / gamma, rel=1e-3)


def test_window_validation_and_linearity_warning():
    t = np.linspace(0, 10, 101)
    with pytest.raises(ValueError, match="t_min < t_max"):
        diffusion_from_msd(t, t, 3, window=(5, 2))
    with pytest.raises(ValueError, match="fewer than 3 points"):
        diffusion_from_msd(t, t, 3, window=(1.00, 1.05))
    with pytest.warns(UserWarning, match="not linear"):
        diffusion_from_msd(t, t**2, 3, window=(2, 8))  # ballistic, not diffusive


# ------------------------------------- analytical validation: free Brownian motion


@pytest.fixture(scope="module")
def free_brownian():
    """Non-interacting Langevin particles: D = T/(m*gamma), VACF = dim*T*exp(-gamma t)."""
    temp, gamma, dt = 1.0, 1.0, 0.01
    system = ParticleSystem.lattice(6, density=0.05, temperature=temp, seed=11)
    engine = SimulationEngine(
        system, IdealGas(), LangevinBAOAB(temperature=temp, gamma=gamma, seed=7), dt=dt
    )
    engine.run(500, sample_every=100)
    res = engine.run(8000, sample_every=100, save_trajectory_every=2, save_velocities=True)
    return res, temp, gamma


def test_free_brownian_einstein_and_green_kubo(free_brownian):
    res, temp, gamma = free_brownian
    d_exact = temp / gamma
    kw = dict(remove_com=False, warn_thermostat=False, window=(3.0, 6.0), max_lag=400)
    est_msd = diffusion_coefficient(res, "msd", **kw)
    est_gk = diffusion_coefficient(res, "green-kubo", **kw)
    assert est_msd.value == pytest.approx(d_exact, rel=0.06)
    assert est_gk.value == pytest.approx(d_exact, rel=0.06)
    assert est_msd.error is not None and est_msd.error < 0.1 * d_exact


def test_free_brownian_msd_and_vacf_match_closed_forms(free_brownian):
    res, temp, gamma = free_brownian
    t, msd = mean_squared_displacement(res, remove_com=False, max_lag=400)
    exact_msd = 3 * 2 * (temp / gamma) * (t - (1 - np.exp(-gamma * t)) / gamma)
    sel = (t > 0.5) & (t < 7)
    assert np.allclose(msd[sel], exact_msd[sel], rtol=0.08)

    t, c = velocity_autocorrelation(res, remove_com=False, normalize=True, max_lag=400)
    sel = t <= 3
    assert np.allclose(c[sel], np.exp(-gamma * t[sel]), atol=0.05)


def test_remove_com_changes_langevin_msd_by_one_over_n(free_brownian):
    res, *_ = free_brownian
    n = res.trajectory.shape[1]
    _, with_com = mean_squared_displacement(res, remove_com=False, max_lag=200)
    _, without = mean_squared_displacement(res, remove_com=True, max_lag=200)
    ratio = without[100:200].mean() / with_com[100:200].mean()
    assert ratio == pytest.approx(1 - 1 / n, abs=0.02)


def test_thermostat_warning(free_brownian):
    res, *_ = free_brownian
    with pytest.warns(UserWarning, match="NVT"):
        diffusion_coefficient(res, "msd", remove_com=False, window=(3, 6), max_lag=400)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diffusion_coefficient(
            res, "msd", remove_com=False, window=(3, 6), max_lag=400, warn_thermostat=False
        )


def test_both_returns_dict(free_brownian):
    res, *_ = free_brownian
    out = diffusion_coefficient(
        res, "both", remove_com=False, window=(3, 6), max_lag=400, warn_thermostat=False
    )
    assert set(out) == {"msd", "green_kubo"}
    assert "einstein" in out["msd"].method and out["green_kubo"].method == "green-kubo"
    assert "D*" in str(out["msd"])
    with pytest.raises(ValueError, match="method"):
        diffusion_coefficient(res, "nope")


# ----------------------------------------------------------------- Lennard-Jones


@pytest.fixture(scope="module")
def lj_liquid_nve():
    system = ParticleSystem.lattice(4, density=0.8, temperature=1.2, seed=21)
    potential = LennardJones(cutoff=1.9, neighbor_skin=0.2)
    nvt = SimulationEngine(system, potential, LangevinBAOAB(1.0, gamma=2.0, seed=5), dt=0.004)
    nvt.run(4000, sample_every=500)  # melt and equilibrate with a thermostat
    nve = SimulationEngine(system, potential, VelocityVerlet(), dt=0.004)
    nve.run(2000, sample_every=500)
    return nve.run(24000, sample_every=100, save_trajectory_every=10, save_velocities=True)


def test_lj_einstein_and_green_kubo_agree(lj_liquid_nve):
    res = lj_liquid_nve
    est = diffusion_coefficient(res, "both", window=(2.0, 6.0), max_lag=300)
    d_msd, d_gk = est["msd"].value, est["green_kubo"].value
    assert 0.02 < d_msd < 0.2  # plausible for a dense LJ liquid
    assert d_gk == pytest.approx(d_msd, rel=0.35)  # small N, finite run: loose agreement


def test_lj_vacf_shows_cage_effect(lj_liquid_nve):
    t, c = velocity_autocorrelation(lj_liquid_nve, normalize=True, max_lag=100)
    assert c[0] == pytest.approx(1.0)
    assert c.min() < -0.05  # negative lobe: backscattering from the neighbour cage


# ---------------------------------------------------------------------- engine/io


def test_engine_saves_velocities_and_frame_times():
    system = ParticleSystem.lattice(3, density=0.3, temperature=1.0, seed=2)
    res = SimulationEngine(system, IdealGas(), dt=0.02).run(
        30, sample_every=5, save_trajectory_every=5, save_velocities=True
    )
    assert res.trajectory.shape == res.velocities.shape == (7, 27, 3)
    assert np.allclose(res.frame_times, np.arange(7) * 0.1)
    assert res.metadata["trajectory_interval"] == pytest.approx(0.1)


def test_io_roundtrip_keeps_velocities_and_frame_times(tmp_path):
    res, *_ = free_flight(steps=40, every=4)
    path = tmp_path / "run.npz"
    save_result(res, path)
    back = load_result(path)
    assert np.array_equal(back.velocities, res.velocities)
    assert np.array_equal(back.frame_times, res.frame_times)
    t1, m1 = mean_squared_displacement(res)
    t2, m2 = mean_squared_displacement(back)
    assert np.allclose(m1, m2)


def test_old_style_result_without_velocities_still_loads(tmp_path):
    system = ParticleSystem.lattice(3, density=0.3, temperature=1.0, seed=2)
    res = SimulationEngine(system, IdealGas(), dt=0.02).run(10, save_trajectory_every=5)
    path = tmp_path / "old.npz"
    save_result(res, path)
    back = load_result(path)
    assert back.velocities is None and back.trajectory is not None
