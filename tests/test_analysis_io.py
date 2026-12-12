import numpy as np
import pytest

from mdkit import (
    LangevinBAOAB,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    radial_distribution,
)
from mdkit.io.trajectory import load_result, save_result


def test_rdf_ideal_gas_is_flat():
    rng = np.random.default_rng(0)
    box, n = 10.0, 200
    frames = rng.uniform(0, box, size=(60, n, 3))
    r, g = radial_distribution(frames, box, n_bins=25)
    mid = slice(5, None)  # skip the noisy first bins
    assert np.mean(g[mid]) == pytest.approx(1.0, abs=0.03)


def test_rdf_ideal_gas_2d():
    rng = np.random.default_rng(1)
    box, n = 12.0, 150
    frames = rng.uniform(0, box, size=(80, n, 2))
    r, g = radial_distribution(frames, box, n_bins=20)
    assert np.mean(g[4:]) == pytest.approx(1.0, abs=0.03)


def test_rdf_lj_liquid_structure():
    s = ParticleSystem.lattice(5, density=0.8, temperature=1.2, seed=3)
    eng = SimulationEngine(s, LennardJones(), dt=0.004)
    eng.run(1000)  # equilibrate (melts the lattice)
    res = eng.run(1500, sample_every=50, save_trajectory_every=30)
    r, g = radial_distribution(res.trajectory, s.box_size, n_bins=60)
    assert g[r < 0.8].max() < 0.05  # hard-core exclusion
    peak = r[np.argmax(g)]
    assert 1.0 < peak < 1.25  # first neighbour shell near ~1.1 sigma
    assert g.max() > 1.5


def test_rdf_rmax_validation():
    with pytest.raises(ValueError):
        radial_distribution(np.zeros((1, 5, 3)), 10.0, r_max=6.0)


def test_io_roundtrip(tmp_path):
    s = ParticleSystem.lattice(6, 0.7, 1.0, seed=9)
    res = SimulationEngine(s, LennardJones(), dt=0.004).run(
        50, sample_every=5, save_trajectory_every=10
    )
    path = tmp_path / "run.npz"
    save_result(res, path, extra_metadata={"seed": 9})
    back = load_result(path)
    assert np.array_equal(back.total, res.total)
    assert np.array_equal(back.trajectory, res.trajectory)
    assert back.metadata["seed"] == 9
    assert back.metadata["mdkit_version"] == "0.3.0"


def test_nvt_io_roundtrip_preserves_thermostat_metadata(tmp_path):
    system = ParticleSystem.lattice(4, density=0.6, temperature=1.2, seed=11)
    result = SimulationEngine(
        system,
        LennardJones(cutoff=2.0),
        integrator=LangevinBAOAB(temperature=0.9, gamma=1.3, seed=77),
        dt=0.002,
    ).run(steps=20, sample_every=5)
    path = tmp_path / "nvt_run.npz"
    save_result(result, path)
    loaded = load_result(path)

    assert loaded.metadata["ensemble"] == "NVT"
    assert loaded.metadata["thermostat"] == "Langevin"
    assert loaded.metadata["splitting"] == "BAOAB"
    assert loaded.metadata["target_temperature"] == 0.9
    assert loaded.metadata["friction_coefficient"] == 1.3
    assert loaded.metadata["random_seed"] == 77
