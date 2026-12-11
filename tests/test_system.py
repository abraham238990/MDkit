import numpy as np
import pytest

from mdkit import ParticleSystem
from mdkit.properties.energy import temperature, total_momentum
from mdkit.system.boundary import minimum_image, wrap_positions


def test_lattice_counts_and_density():
    s = ParticleSystem.lattice(4, density=0.8, temperature=1.0, dim=3, seed=1)
    assert s.n_particles == 64
    assert s.density == pytest.approx(0.8)


def test_lattice_2d():
    s = ParticleSystem.lattice(5, density=0.7, temperature=1.0, dim=2, seed=1)
    assert s.n_particles == 25 and s.dim == 2


def test_initial_temperature_and_momentum():
    s = ParticleSystem.lattice(5, density=0.8, temperature=1.5, seed=3)
    assert temperature(s) == pytest.approx(1.5)
    assert np.allclose(total_momentum(s), 0.0, atol=1e-12)


def test_seed_reproducibility():
    a = ParticleSystem.lattice(4, 0.8, 1.0, seed=42)
    b = ParticleSystem.lattice(4, 0.8, 1.0, seed=42)
    c = ParticleSystem.lattice(4, 0.8, 1.0, seed=43)
    assert np.array_equal(a.velocities, b.velocities)
    assert not np.array_equal(a.velocities, c.velocities)


def test_wrap_positions():
    x = np.array([[-0.5, 10.5, 3.0]])
    assert np.allclose(wrap_positions(x, 10.0), [[9.5, 0.5, 3.0]])


def test_minimum_image():
    dr = np.array([[9.0, -9.0, 4.0]])
    assert np.allclose(minimum_image(dr, 10.0), [[-1.0, 1.0, 4.0]])


def test_invalid_shapes():
    with pytest.raises(ValueError):
        ParticleSystem(np.zeros((3, 3)), np.zeros((2, 3)), np.ones(3), 5.0)
