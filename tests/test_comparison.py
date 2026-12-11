import numpy as np
import pytest

from mdkit import (
    EulerCromer,
    Leapfrog,
    LennardJones,
    ParticleSystem,
    VelocityVerlet,
    Verlet,
    compare_integrators,
)


def make_system():
    return ParticleSystem.lattice(
        n_per_side=4, density=0.5, temperature=0.9, seed=123
    )


def test_comparison_runs_all_methods_from_same_initial_state():
    system = make_system()
    initial_positions = system.positions.copy()
    initial_velocities = system.velocities.copy()

    comparison = compare_integrators(
        system,
        LennardJones(),
        dt=0.002,
        steps=100,
        sample_every=10,
    )

    assert list(comparison.results) == [
        "EulerCromer", "Verlet", "Leapfrog", "VelocityVerlet"
    ]
    assert len(comparison.summary) == 4
    for result in comparison.results.values():
        assert result.time[-1] == pytest.approx(0.2)
        assert result.kinetic.shape == (11,)
        assert result.trajectory is None
    assert np.array_equal(system.positions, initial_positions)
    assert np.array_equal(system.velocities, initial_velocities)


def test_comparison_accepts_named_integrators_and_trajectories():
    comparison = compare_integrators(
        make_system(),
        LennardJones(),
        dt=0.002,
        steps=20,
        integrators={"VV": VelocityVerlet(), "LF": Leapfrog()},
        sample_every=5,
        save_trajectories=True,
    )
    assert set(comparison.results) == {"VV", "LF"}
    assert comparison.by_name("VV").trajectory.shape == (5, 64, 3)
    assert comparison.summary[0]["runtime_seconds"] >= 0.0


def test_comparison_rejects_empty_or_duplicate_integrators():
    with pytest.raises(ValueError, match="At least one"):
        compare_integrators(make_system(), LennardJones(), 0.002, 10, integrators=[])
    with pytest.raises(ValueError, match="unique"):
        compare_integrators(
            make_system(),
            LennardJones(),
            0.002,
            10,
            integrators=[VelocityVerlet(), VelocityVerlet()],
        )


def test_comparison_accepts_all_integrator_classes():
    comparison = compare_integrators(
        make_system(),
        LennardJones(),
        dt=0.001,
        steps=5,
        integrators=[EulerCromer(), Verlet(), Leapfrog(), VelocityVerlet()],
    )
    assert len(comparison.results) == 4
