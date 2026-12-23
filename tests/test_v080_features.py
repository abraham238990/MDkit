import numpy as np
import pytest

from mdkit import (
    AtomType,
    Ewald,
    ForceField,
    HarmonicAngle,
    HarmonicImproper,
    IdealGas,
    Langevin,
    LennardJones,
    MonteCarloBarostat,
    MorseBond,
    NoseHoover,
    ParticleSystem,
    PeriodicTorsion,
    SimulationEngine,
    Topology,
    UnitSystem,
    VelocityVerlet,
)
from mdkit.io.trajectory import load_result, save_result


def _max_force_error(system, potential, h=1e-6):
    result = potential.compute(system)
    maximum = 0.0
    for i in range(system.n_particles):
        for axis in range(system.dim):
            plus, minus = system.copy(), system.copy()
            plus.positions[i, axis] += h
            minus.positions[i, axis] -= h
            numeric = -(potential.energy(plus) - potential.energy(minus)) / (2 * h)
            maximum = max(maximum, abs(numeric - result.forces[i, axis]))
    return maximum


def test_harmonic_angle_force_matches_finite_difference():
    positions = np.array([[5.0, 5.0, 5.0], [6.0, 5.2, 5.0], [6.7, 6.0, 5.3]])
    topology = Topology()
    topology.add_angle(0, 1, 2, force_constant=4.0, theta0=1.5)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3), 20.0,
                            topology=topology)
    potential = HarmonicAngle()
    assert _max_force_error(system, potential) < 2e-7
    assert np.linalg.norm(potential.compute(system).forces.sum(axis=0)) < 1e-12


def test_periodic_torsion_force_matches_finite_difference():
    positions = np.array([[5.0, 5.0, 5.0], [6.0, 5.1, 5.0],
                          [6.8, 6.0, 5.2], [7.1, 6.4, 6.0]])
    topology = Topology()
    topology.add_dihedral(0, 1, 2, 3, force_constant=2.0, multiplicity=3, phase=0.4)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 20.0,
                            topology=topology)
    potential = PeriodicTorsion()
    assert _max_force_error(system, potential) < 3e-7


def test_harmonic_improper_force_matches_finite_difference():
    positions = np.array([[5.0, 5.0, 5.0], [6.0, 5.1, 5.0],
                          [6.8, 6.0, 5.2], [7.1, 6.4, 6.0]])
    topology = Topology()
    topology.add_improper(0, 1, 2, 3, force_constant=2.0, phi0=0.2)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 20.0,
                            topology=topology)
    assert _max_force_error(system, HarmonicImproper()) < 3e-7


def test_morse_bond_force_matches_finite_difference_and_has_minimum_zero():
    positions = np.array([[4.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
    topology = Topology()
    topology.add_bond(0, 1, r0=1.0, morse_depth=3.0, morse_alpha=1.7)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(2), 12.0,
                            topology=topology)
    potential = MorseBond()
    assert potential.energy(system) == pytest.approx(0.0, abs=1e-14)
    system.positions[1, 0] += 0.15
    assert _max_force_error(system, potential) < 2e-7


def test_ewald_force_and_virial_match_finite_differences():
    positions = np.array([[2.0, 3.0, 4.0], [5.0, 3.4, 4.0], [8.0, 8.0, 8.0]])
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(3), 12.0,
                            charges=[1.0, -1.0, 0.0])
    potential = Ewald(alpha=0.32, real_cutoff=5.5, kmax=7)
    result = potential.compute(system)
    h = 1e-5
    plus, minus = system.copy(), system.copy()
    plus.positions[1, 0] += h
    minus.positions[1, 0] -= h
    numerical_force = -(potential.energy(plus) - potential.energy(minus)) / (2 * h)
    assert result.forces[1, 0] == pytest.approx(numerical_force, rel=2e-7, abs=1e-9)
    assert np.linalg.norm(result.forces.sum(axis=0)) < 1e-12

    # W = -dU/dln(lambda), with V scaled by lambda**3.
    plus, minus = system.copy(), system.copy()
    plus.box_size *= np.exp(h / 3)
    minus.box_size *= np.exp(-h / 3)
    plus.positions *= np.exp(h / 3)
    minus.positions *= np.exp(-h / 3)
    plus.wrap()
    minus.wrap()
    numerical_virial = -3.0 * (potential.energy(plus) - potential.energy(minus)) / (2 * h)
    assert result.virial == pytest.approx(numerical_virial, rel=2e-6, abs=2e-8)


def test_ewald_rejects_net_charge_and_non_3d_systems():
    charged = ParticleSystem([[1, 1, 1], [2, 2, 2]], np.zeros((2, 3)), [1, 1], 10,
                             charges=[1, 0])
    with pytest.raises(ValueError, match="neutral"):
        Ewald().compute(charged)
    planar = ParticleSystem([[1, 1], [2, 2]], np.zeros((2, 2)), [1, 1], 10,
                            charges=[1, -1])
    with pytest.raises(ValueError, match="3D"):
        Ewald().compute(planar)


def test_npt_monte_carlo_barostat_records_volume_and_is_reproducible(tmp_path):
    def run():
        system = ParticleSystem.lattice(2, density=0.2, temperature=1.0, seed=7)
        thermostat = Langevin(temperature=1.0, gamma=1.0, seed=11)
        barostat = MonteCarloBarostat(pressure=0.5, temperature=1.0, interval=1,
                                      max_log_volume_change=0.04, seed=13)
        result = SimulationEngine(system, IdealGas(), thermostat, dt=0.002,
                                  barostat=barostat).run(20, sample_every=1)
        return system, result

    system_a, result_a = run()
    system_b, result_b = run()
    assert result_a.metadata["ensemble"] == "NPT"
    assert result_a.volumes.shape == result_a.time.shape
    assert np.array_equal(result_a.volumes, result_b.volumes)
    assert system_a.box_size == pytest.approx(system_b.box_size)
    path = tmp_path / "npt.npz"
    save_result(result_a, path)
    restored = load_result(path)
    assert np.array_equal(restored.volumes, result_a.volumes)


def test_barostat_requires_a_canonical_integrator():
    system = ParticleSystem.lattice(2, 0.2, 1.0, seed=3)
    barostat = MonteCarloBarostat(pressure=1.0, temperature=1.0)
    with pytest.raises(ValueError, match="NVT"):
        SimulationEngine(system, IdealGas(), VelocityVerlet(), barostat=barostat)


def test_nose_hoover_runs_as_nvt_and_has_reproducible_metadata():
    system = ParticleSystem.lattice(3, density=0.2, temperature=1.0, seed=5)
    result = SimulationEngine(system, LennardJones(cutoff=2.4, exclude_bonded=False),
                              NoseHoover(temperature=1.0, tau=1.0), dt=0.001).run(
                                  100, sample_every=10)
    assert result.metadata["ensemble"] == "NVT"
    assert result.metadata["thermostat"] == "Nose-Hoover"
    assert np.all(np.isfinite(result.temperature))


def test_forcefield_assigns_particle_data_and_mixed_lj_parameters():
    system = ParticleSystem([[2, 2, 2], [3.2, 2, 2], [5, 2, 2]], np.zeros((3, 3)),
                             [1, 1, 1], 12)
    field = ForceField([
        AtomType("A", mass=1.0, charge=0.2, sigma=1.0, epsilon=1.0),
        AtomType("B", mass=16.0, charge=-0.2, sigma=1.4, epsilon=0.5),
    ])
    potential = field.assign(system, ["A", "B", "A"], cutoff=3.5, exclude_bonded=False)
    assert np.array_equal(system.masses, [1.0, 16.0, 1.0])
    assert np.allclose(system.charges, [0.2, -0.2, 0.2])
    assert _max_force_error(system, potential) < 2e-6
    listed = field.assign(system, ["A", "B", "A"], cutoff=3.5, neighbor_skin=0.2,
                          exclude_bonded=False)
    assert listed.energy(system) == pytest.approx(potential.energy(system), rel=1e-12)


def test_unit_system_lj_roundtrip_and_derived_time_scale():
    units = UnitSystem.lennard_jones(epsilon_j=1.0e-21, sigma_m=3.4e-10, mass_kg=6.6e-26)
    assert units.time_s > 0
    value = np.array([0.5, 1.0, 2.0])
    assert np.allclose(units.from_si(units.to_si(value, "length"), "length"), value)
    assert UnitSystem.atomic_units().temperature_k > 0


def test_topology_terms_survive_system_file_roundtrip(tmp_path):
    from mdkit.io.system import load_system, save_system

    positions = np.array([[4.0, 5.0, 5.0], [5.0, 5.0, 5.0],
                          [5.8, 5.8, 5.0], [6.4, 6.1, 5.8]])
    topology = Topology()
    topology.add_bond(0, 1, r0=1.0, morse_depth=2.5, morse_alpha=1.4)
    topology.add_angle(0, 1, 2, force_constant=15.0, theta0=1.8)
    topology.add_dihedral(0, 1, 2, 3, force_constant=2.0, multiplicity=3, phase=0.2)
    topology.add_improper(0, 1, 2, 3, force_constant=4.0, phi0=-0.1)
    system = ParticleSystem(positions, np.zeros_like(positions), np.ones(4), 15.0,
                            topology=topology, charges=[0.2, -0.2, 0.1, -0.1])

    path = tmp_path / "topology_v080.npz"
    save_system(system, path)
    restored = load_system(path)

    assert np.array_equal(restored.topology.pairs, topology.pairs)
    assert np.array_equal(restored.topology.angles, topology.angles)
    assert np.array_equal(restored.topology.dihedrals, topology.dihedrals)
    assert np.array_equal(restored.topology.impropers, topology.impropers)
    assert np.allclose(restored.topology.morse_depth, topology.morse_depth)
    assert np.allclose(restored.topology.morse_alpha, topology.morse_alpha)
    assert np.array_equal(restored.charges, system.charges)


def test_force_shift_is_continuous_for_heterogeneous_lennard_jones():
    cutoff = 2.5
    potential = LennardJones(
        cutoff=cutoff,
        force_shift=True,
        particle_epsilon=[0.8, 1.3],
        particle_sigma=[0.9, 1.1],
    )
    for separation in (cutoff - 1e-6, cutoff):
        system = ParticleSystem(
            [[1.0, 1.0, 1.0], [1.0 + separation, 1.0, 1.0]],
            np.zeros((2, 3)), [1.0, 1.0], 10.0,
        )
        result = potential.compute(system)
        assert abs(result.energy) < 2e-8
        assert np.linalg.norm(result.forces) < 2e-6


def test_npt_volume_moves_rescale_unwrapped_coordinates_affinely():
    class FixedProposalRNG:
        def uniform(self, low, high):
            return 0.02

        def random(self):
            return 1e-300

    system = ParticleSystem(
        [[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]],
        np.zeros((2, 3)), [1.0, 1.0], 20.0,
    )
    barostat = MonteCarloBarostat(
        pressure=-1.0e6, temperature=1.0, interval=1,
        max_log_volume_change=0.02, seed=1,
    )
    barostat._rng = FixedProposalRNG()
    result = SimulationEngine(
        system, IdealGas(), Langevin(temperature=1.0, gamma=1.0, seed=2),
        dt=1e-12, barostat=barostat,
    ).run(steps=1, sample_every=1, save_trajectory_every=1,
          save_unwrapped_trajectory=True)

    assert barostat.accepted == 1
    # No boundary was crossed: after the accepted box scaling, the continuous
    # and wrapped coordinates must still represent the same positions.
    assert np.allclose(result.unwrapped_trajectory[-1], result.trajectory[-1])


def test_ewald_rejects_overlapping_charged_particles():
    system = ParticleSystem(
        [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [5.0, 5.0, 5.0]],
        np.zeros((3, 3)), [1.0, 1.0, 1.0], 12.0, charges=[1.0, -1.0, 0.0],
    )
    with pytest.raises(ValueError, match="overlapping charged"):
        Ewald(alpha=0.3, real_cutoff=5.5, kmax=4).compute(system)


def test_barostat_rejects_nonfinite_trial_and_restores_system():
    from mdkit.potentials.base import PotentialResult

    class NonfiniteOnRescale:
        def __init__(self, original_box):
            self.original_box = original_box

        def compute(self, system):
            energy = 0.0 if system.box_size == self.original_box else float("nan")
            return PotentialResult(energy, np.zeros_like(system.positions), 0.0)

    class FixedProposalRNG:
        def uniform(self, low, high):
            return 0.02

        def random(self):
            return 0.5

    system = ParticleSystem([[2.0, 2.0], [5.0, 5.0]], np.zeros((2, 2)),
                            [1.0, 1.0], 12.0)
    original_positions = system.positions.copy()
    original_box = system.box_size
    potential = NonfiniteOnRescale(original_box)
    current = potential.compute(system)
    barostat = MonteCarloBarostat(pressure=0.0, temperature=1.0, seed=1)
    barostat._rng = FixedProposalRNG()

    returned = barostat.attempt(system, potential, current)
    assert returned is current
    assert system.box_size == original_box
    assert np.array_equal(system.positions, original_positions)
    assert barostat.accepted == 0
