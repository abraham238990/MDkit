import numpy as np
import pytest

from mdkit import Langevin, LangevinBAOAB, ParticleSystem, SimulationEngine
from mdkit.analysis import (
    maxwell_boltzmann_speed_pdf,
    maxwell_boltzmann_velocity_pdf,
)
from mdkit.potentials.base import PotentialResult


class ZeroPotential:
    """Free particles, useful for isolating the thermostat update."""

    def compute(self, system):
        return PotentialResult(0.0, np.zeros_like(system.positions), 0.0)


def free_system(n=2500, dim=3, mass=1.0):
    positions = np.zeros((n, dim))
    velocities = np.zeros_like(positions)
    masses = np.full(n, mass, dtype=float)
    return ParticleSystem(positions, velocities, masses, box_size=100.0)


def test_langevin_is_public_alias_and_declares_nvt():
    assert Langevin is LangevinBAOAB
    integrator = LangevinBAOAB(temperature=1.0, gamma=1.0, seed=4)
    assert integrator.ensemble == "NVT"


def test_langevin_thermalizes_velocity_components_to_maxwell_distribution():
    system = free_system(n=2500, dim=3)
    integrator = LangevinBAOAB(temperature=1.0, gamma=1.0, seed=1234)
    result = SimulationEngine(system, ZeroPotential(), integrator, dt=0.01).run(
        steps=400, sample_every=10
    )

    component = system.velocities[:, 0]
    assert abs(float(np.mean(component))) < 0.05
    assert float(np.var(component)) == pytest.approx(1.0, abs=0.06)
    assert float(np.mean(component**4) / np.var(component) ** 2) == pytest.approx(
        3.0, abs=0.12
    )
    assert float(np.mean(result.temperature[-10:])) == pytest.approx(1.0, abs=0.04)


def test_nvt_temperature_uses_all_unconstrained_degrees_of_freedom():
    system = free_system(n=20, dim=3)
    system.velocities[:] = 1.0
    engine = SimulationEngine(
        system, ZeroPotential(), LangevinBAOAB(temperature=1.0, seed=3), dt=0.001
    )
    result = engine.run(steps=0)

    assert engine.ensemble == "NVT"
    assert result.metadata["ensemble"] == "NVT"
    assert result.metadata["degrees_of_freedom"] == 60
    assert result.metadata["thermostat"] == "Langevin"
    assert result.metadata["splitting"] == "BAOAB"
    assert result.metadata["target_temperature"] == 1.0


def test_langevin_is_reproducible_with_same_seed():
    systems = [free_system(n=100, dim=2), free_system(n=100, dim=2)]
    outputs = []
    for system in systems:
        result = SimulationEngine(
            system,
            ZeroPotential(),
            LangevinBAOAB(temperature=0.8, gamma=0.7, seed=91),
            dt=0.02,
        ).run(steps=50, sample_every=5, save_trajectory_every=5)
        outputs.append((system.velocities.copy(), result.trajectory))

    assert np.array_equal(outputs[0][0], outputs[1][0])
    assert np.array_equal(outputs[0][1], outputs[1][1])


def test_reset_restarts_langevin_random_stream():
    system_a = free_system(n=100, dim=2)
    system_b = free_system(n=100, dim=2)
    integrator = LangevinBAOAB(temperature=1.2, gamma=1.0, seed=12)
    engine_a = SimulationEngine(system_a, ZeroPotential(), integrator, dt=0.01)
    engine_a.run(steps=20)
    integrator.reset()
    engine_b = SimulationEngine(system_b, ZeroPotential(), integrator, dt=0.01)
    engine_b.run(steps=20)
    assert np.array_equal(system_a.velocities, system_b.velocities)


@pytest.mark.parametrize(
    "temperature, gamma",
    [(-1.0, 1.0), (np.nan, 1.0), (1.0, -0.1), (1.0, 0.0), (1.0, np.inf)],
)
def test_langevin_rejects_invalid_thermostat_parameters(temperature, gamma):
    with pytest.raises(ValueError):
        LangevinBAOAB(temperature=temperature, gamma=gamma)


def test_maxwell_boltzmann_probability_densities_are_normalized():
    velocity = np.linspace(-10.0, 10.0, 20001)
    component_pdf = maxwell_boltzmann_velocity_pdf(velocity, temperature=1.0)
    component_integral = np.sum(
        0.5 * (component_pdf[1:] + component_pdf[:-1]) * np.diff(velocity)
    )
    assert component_integral == pytest.approx(1.0, abs=1e-5)

    speed = np.linspace(0.0, 10.0, 20001)
    for dim in (2, 3):
        pdf = maxwell_boltzmann_speed_pdf(speed, temperature=1.0, dim=dim)
        integral = np.sum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(speed))
        assert integral == pytest.approx(1.0, abs=1e-5)


def test_maxwell_boltzmann_functions_validate_inputs():
    with pytest.raises(ValueError, match="temperature"):
        maxwell_boltzmann_velocity_pdf([0.0], temperature=0.0)
    with pytest.raises(ValueError, match="dim"):
        maxwell_boltzmann_speed_pdf([0.0], temperature=1.0, dim=1)
    with pytest.raises(ValueError, match="non-negative"):
        maxwell_boltzmann_speed_pdf([-1.0], temperature=1.0)


def test_nve_integrator_keeps_nve_metadata_and_legacy_degrees_of_freedom():
    system = free_system(n=20, dim=3)
    result = SimulationEngine(system, ZeroPotential(), dt=0.01).run(steps=0)
    assert result.metadata["ensemble"] == "NVE"
    assert result.metadata["degrees_of_freedom"] == system.degrees_of_freedom == 57


def test_langevin_thermostat_controls_temperature_with_lennard_jones_forces():
    from mdkit import LennardJones

    system = ParticleSystem.lattice(4, density=0.65, temperature=1.8, seed=17)
    engine = SimulationEngine(
        system,
        LennardJones(cutoff=2.0),
        LangevinBAOAB(temperature=1.0, gamma=1.0, seed=22),
        dt=0.002,
    )
    result = engine.run(steps=8000, sample_every=20)

    assert engine.ensemble == "NVT"
    assert np.all(np.isfinite(result.total))
    assert float(np.mean(result.temperature[-100:])) == pytest.approx(1.0, abs=0.15)
