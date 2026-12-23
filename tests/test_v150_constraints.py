import numpy as np
import pytest

from mdkit import (
    ConstrainedVelocityVerlet,
    HarmonicAngle,
    IdealGas,
    ParticleSystem,
    RyckaertBellemans,
    SHAKE,
    RATTLE,
    SimulationEngine,
    Topology,
    UreyBradley,
)
from mdkit.io.system import load_system, save_system


def finite_difference_forces(potential, system, epsilon=1e-6):
    numerical = np.zeros_like(system.positions)
    original = system.positions.copy()
    for i in range(system.n_particles):
        for d in range(system.dim):
            plus, minus = original.copy(), original.copy()
            plus[i, d] += epsilon
            minus[i, d] -= epsilon
            system.positions = plus
            e_plus = potential.energy(system)
            system.positions = minus
            e_minus = potential.energy(system)
            numerical[i, d] = -(e_plus - e_minus) / (2 * epsilon)
    system.positions = original
    return numerical


def test_urey_bradley_force_matches_finite_difference():
    positions = np.array([[4.0, 5.0, 5.0], [5.0, 5.0, 5.0], [5.8, 5.6, 5.0]])
    topology = Topology()
    topology.add_angle(0, 1, 2, ub_force_constant=3.0, ub_distance=1.4)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3), 12.0, topology=topology)
    potential = UreyBradley()
    result = potential.compute(system)
    assert result.energy > 0
    assert np.allclose(result.forces, finite_difference_forces(potential, system), atol=2e-7)
    assert np.allclose(result.forces.sum(axis=0), 0.0, atol=1e-12)


def test_urey_bradley_can_use_potential_defaults():
    positions = np.array([[4.0, 5.0, 5.0], [5.0, 5.0, 5.0], [5.8, 5.6, 5.0]])
    topology = Topology()
    topology.add_angle(0, 1, 2)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3), 12.0, topology=topology)
    assert UreyBradley(k=2.0, r0=1.5).energy(system) > 0
    with pytest.raises(ValueError, match="no Urey-Bradley"):
        UreyBradley().compute(system)


def test_ryckaert_bellemans_force_matches_finite_difference():
    positions = np.array([
        [4.0, 5.0, 5.0], [5.0, 5.0, 5.0],
        [5.0, 6.0, 5.0], [5.5, 6.5, 5.5],
    ])
    topology = Topology()
    topology.add_rb_dihedral(0, 1, 2, 3, [1.0, 0.2, 0.3, 0.1, 0.05, 0.01])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 12.0, topology=topology)
    potential = RyckaertBellemans()
    result = potential.compute(system)
    assert np.allclose(result.forces, finite_difference_forces(potential, system), atol=3e-6)
    assert np.allclose(result.forces.sum(axis=0), 0.0, atol=1e-11)


def test_shake_and_rattle_project_coordinates_and_velocities():
    topology = Topology()
    topology.add_constraint(0, 1, 1.0)
    system = ParticleSystem(
        [[4.0, 5.0], [5.12, 5.0]],
        [[0.0, 0.0], [0.5, 0.2]],
        [1.0, 2.0], 10.0, topology=topology,
    )
    SHAKE(tolerance=1e-12, max_iterations=200).apply(system)
    distance = np.linalg.norm(system.minimum_image(system.positions[0] - system.positions[1]))
    assert distance == pytest.approx(1.0, abs=1e-12)
    RATTLE(tolerance=1e-12, max_iterations=200).apply(system)
    direction = system.minimum_image(system.positions[0] - system.positions[1])
    radial_velocity = np.dot(direction, system.velocities[0] - system.velocities[1])
    assert radial_velocity == pytest.approx(0.0, abs=1e-12)


def test_constrained_velocity_verlet_preserves_distance_and_energy():
    topology = Topology()
    topology.add_constraint(0, 1, 1.0)
    system = ParticleSystem(
        [[4.0, 5.0], [5.1, 5.0]],
        [[0.0, 0.0], [0.0, 0.4]],
        [1.0, 2.0], 10.0, topology=topology,
    )
    integrator = ConstrainedVelocityVerlet(tolerance=1e-12, max_iterations=200)
    result = SimulationEngine(system, IdealGas(), integrator, dt=0.001).run(500, sample_every=10)
    dr = system.minimum_image(system.positions[0] - system.positions[1])
    distance = np.linalg.norm(dr)
    radial_velocity = np.dot(dr, system.velocities[0] - system.velocities[1])
    assert distance == pytest.approx(1.0, abs=2e-10)
    assert radial_velocity == pytest.approx(0.0, abs=2e-10)
    assert result.energy_drift() < 2e-4
    assert integrator.temperature_degrees_of_freedom(system) == 1
    assert result.metadata["n_constraints"] == 1


def test_rigid_molecule_creates_independent_constraints_and_roundtrips(tmp_path):
    positions = np.array([
        [4.0, 4.0, 4.0], [5.0, 4.0, 4.0],
        [4.0, 5.0, 4.0], [4.0, 4.0, 5.0],
    ])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 10.0)
    topology = Topology()
    created = topology.add_rigid_molecule([0, 1, 2, 3], system)
    assert len(created) == 6  # 3N - 6 for a nonlinear rigid body in 3D.
    system.topology = topology
    path = tmp_path / "rigid.npz"
    save_system(system, path)
    restored = load_system(path)
    assert restored.topology.n_constraints == 6
    assert np.allclose(restored.topology.constraint_lengths, topology.constraint_lengths)


def test_topology_copy_preserves_urey_rb_and_constraints():
    topology = Topology()
    topology.add_angle(0, 1, 2, force_constant=4.0, theta0=1.8,
                       ub_force_constant=2.0, ub_distance=1.4)
    topology.add_rb_dihedral(0, 1, 2, 3, [1, 2, 3, 4, 5, 6])
    topology.add_constraint(0, 1, 1.0)
    duplicate = topology.copy()
    assert duplicate.n_constraints == 1
    assert duplicate.n_rb_dihedrals == 1
    assert np.array_equal(duplicate.rb_coefficients, topology.rb_coefficients)
    assert np.array_equal(duplicate.angle_ub_k, topology.angle_ub_k)
    assert np.array_equal(duplicate.angle_ub_r0, topology.angle_ub_r0)


def test_rigid_molecule_requires_noncollinear_anchor_particles():
    positions = np.array([[4.0, 4.0, 4.0], [5.0, 4.0, 4.0], [6.0, 4.0, 4.0]])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3), 10.0)
    with pytest.raises(ValueError, match="non-collinear"):
        Topology().add_rigid_molecule([0, 1, 2], system)


def test_rigid_molecule_2d_uses_independent_distance_count():
    positions = np.array([[4.0, 4.0], [5.0, 4.0], [4.2, 5.0], [5.2, 5.0]])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 10.0)
    topology = Topology()
    topology.add_rigid_molecule([0, 1, 2, 3], system)
    assert topology.n_constraints == 5  # 2N - 3 in two dimensions.


def test_engine_clock_advances_without_a_barostat():
    system = ParticleSystem(
        [[2.0, 2.0], [3.0, 2.0]],
        [[0.1, 0.0], [0.0, 0.1]],
        [1.0, 1.0], 10.0,
    )
    result = SimulationEngine(system, IdealGas(), dt=0.01).run(10, sample_every=2)
    assert result.time[-1] == pytest.approx(0.1)
