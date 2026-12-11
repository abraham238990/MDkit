import numpy as np
import pytest

from mdkit import (
    EulerCromer,
    Leapfrog,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    Verlet,
)


def make_system(seed=17):
    return ParticleSystem.lattice(
        n_per_side=4,
        density=0.5,
        temperature=0.8,
        seed=seed,
    )


@pytest.mark.parametrize(
    "integrator", [EulerCromer, Verlet, Leapfrog, VelocityVerlet]
)
def test_integrators_advance_system(integrator):
    system = make_system()
    initial_positions = system.positions.copy()
    result = SimulationEngine(
        system, LennardJones(), integrator=integrator(), dt=0.002
    ).run(100, sample_every=10)

    assert result.time[-1] == pytest.approx(0.2)
    assert result.kinetic.shape == (11,)
    assert np.all(np.isfinite(system.positions))
    assert np.all(np.isfinite(system.velocities))
    assert not np.array_equal(system.positions, initial_positions)


def test_position_verlet_energy_drift_is_bounded():
    system = make_system()
    result = SimulationEngine(
        system, LennardJones(), integrator=Verlet(), dt=0.002
    ).run(1200, sample_every=10)
    assert result.energy_drift() < 2e-3


def test_leapfrog_energy_drift_is_bounded():
    system = make_system()
    result = SimulationEngine(
        system, LennardJones(), integrator=Leapfrog(), dt=0.002
    ).run(1200, sample_every=10)
    assert result.energy_drift() < 2e-3


def test_euler_cromer_runs_and_preserves_total_momentum():
    system = make_system()
    result = SimulationEngine(
        system, LennardJones(), integrator=EulerCromer(), dt=0.001
    ).run(300, sample_every=10)
    assert np.allclose(result.momentum, result.momentum[0], atol=1e-10)


def test_stateful_integrators_reinitialize_for_a_new_system():
    for integrator in (Verlet(), Leapfrog()):
        first = make_system(seed=1)
        second = make_system(seed=2)
        engine_a = SimulationEngine(first, LennardJones(), integrator, dt=0.002)
        engine_a.run(10)
        engine_b = SimulationEngine(second, LennardJones(), integrator, dt=0.002)
        result = engine_b.run(10)
        assert result.time[-1] == pytest.approx(0.02)
        assert np.all(np.isfinite(second.positions))


def test_reset_clears_stateful_integrator_history():
    for integrator in (Verlet(), Leapfrog()):
        system = make_system()
        engine = SimulationEngine(system, LennardJones(), integrator, dt=0.002)
        engine.run(10)
        integrator.reset()
        assert integrator._system is None


class HarmonicPotential:
    """Independent harmonic oscillators used to test integration order."""

    def compute(self, system):
        from mdkit.potentials.base import PotentialResult

        forces = -system.positions
        energy = 0.5 * float(np.sum(system.positions**2))
        virial = float(np.sum(system.positions * forces))
        return PotentialResult(energy, forces, virial)


def harmonic_position_error(integrator, dt):
    positions = np.array([[1.0, 0.0], [2.0, 0.0]])
    velocities = np.zeros_like(positions)
    system = ParticleSystem(positions, velocities, np.ones(2), box_size=20.0)
    SimulationEngine(system, HarmonicPotential(), integrator=integrator(), dt=dt).run(
        round(1.0 / dt), sample_every=round(1.0 / dt)
    )
    return abs(system.positions[0, 0] - np.cos(1.0))


@pytest.mark.parametrize("integrator", [Verlet, Leapfrog, VelocityVerlet])
def test_second_order_integrators_show_quadratic_convergence(integrator):
    coarse_error = harmonic_position_error(integrator, dt=0.1)
    fine_error = harmonic_position_error(integrator, dt=0.05)
    assert 3.2 < coarse_error / fine_error < 4.8


def test_euler_cromer_has_first_order_convergence():
    coarse_error = harmonic_position_error(EulerCromer, dt=0.1)
    fine_error = harmonic_position_error(EulerCromer, dt=0.05)
    assert 1.6 < coarse_error / fine_error < 2.5


class ZeroPotential:
    def compute(self, system):
        from mdkit.potentials.base import PotentialResult

        return PotentialResult(0.0, np.zeros_like(system.positions), 0.0)


@pytest.mark.parametrize("integrator", [Verlet, Leapfrog, VelocityVerlet])
def test_integrators_handle_periodic_boundary_crossings(integrator):
    positions = np.array([[9.9, 2.0], [1.0, 5.0]])
    velocities = np.array([[1.0, 0.0], [-0.5, 0.0]])
    system = ParticleSystem(positions, velocities, np.ones(2), box_size=10.0)

    SimulationEngine(system, ZeroPotential(), integrator=integrator(), dt=0.1).run(3)

    assert system.positions[0, 0] == pytest.approx(0.2)
    assert system.velocities[0, 0] == pytest.approx(1.0)
    assert np.all((system.positions >= 0.0) & (system.positions < 10.0))


def test_engine_rejects_invalid_timestep_and_sampling_intervals():
    system = make_system()
    with pytest.raises(ValueError, match="dt"):
        SimulationEngine(system, LennardJones(), dt=0.0)

    engine = SimulationEngine(system, LennardJones(), dt=0.002)
    with pytest.raises(ValueError, match="sample_every"):
        engine.run(10, sample_every=0)
    with pytest.raises(ValueError, match="save_trajectory_every"):
        engine.run(10, save_trajectory_every=0)
