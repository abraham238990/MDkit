import json

import numpy as np
import pytest

from mdkit import (
    Ewald,
    IdealGas,
    LennardJones,
    MonteCarloBarostat,
    ParticleMeshEwald,
    ParticleSystem,
    SimulationEngine,
    StreamingTrajectoryWriter,
    Topology,
    UnitSystem,
    VelocityVerlet,
    mean_squared_displacement,
    open_streaming_trajectory,
    velocity_autocorrelation,
)
from mdkit.potentials.base import PotentialResult


def _topological_system():
    positions = np.array(
        [[2.0, 2.0, 2.0], [3.1, 2.2, 2.0], [4.1, 3.0, 2.2], [5.0, 3.4, 3.0]],
        dtype=float,
    )
    topology = Topology.chain(4)
    system = ParticleSystem(
        positions,
        np.zeros_like(positions),
        np.ones(4),
        16.0,
        topology=topology,
        charges=[1.0, -1.0, 1.0, -1.0],
    )
    return system


def _manual_topology_delta(system, one_four_scale, coulomb_constant=1.0):
    topology = system.topology
    delta = 0.0
    for i, j in topology.excluded_pairs(2):
        r = np.linalg.norm(system.minimum_image(system.positions[i] - system.positions[j]))
        delta += -coulomb_constant * system.charges[i] * system.charges[j] / r
    for i, j in topology.one_four_pairs:
        r = np.linalg.norm(system.minimum_image(system.positions[i] - system.positions[j]))
        delta += (
            (one_four_scale - 1.0)
            * coulomb_constant
            * system.charges[i]
            * system.charges[j]
            / r
        )
    return delta


@pytest.mark.parametrize(
    "potential_type,options",
    [
        (Ewald, {"kmax": 6}),
        (ParticleMeshEwald, {"mesh": 24}),
    ],
    ids=["ewald", "pme"],
)
def test_long_range_electrostatics_apply_topological_12_13_and_14_exceptions(
    potential_type, options
):
    system = _topological_system()
    common = {"alpha": 0.32, "real_cutoff": 7.0, **options}
    full = potential_type(**common, exclude_bonded=False)
    corrected = potential_type(**common, one_four_scale=0.5)

    reference = full.compute(system)
    result = corrected.compute(system)
    expected = _manual_topology_delta(system, 0.5)
    assert result.energy - reference.energy == pytest.approx(expected, rel=2e-7, abs=2e-8)

    # The exception force is an analytic derivative of its correction energy.
    h = 1e-5
    plus, minus = system.copy(), system.copy()
    plus.positions[3, 0] += h
    minus.positions[3, 0] -= h
    numerical = -(corrected.energy(plus) - corrected.energy(minus)) / (2 * h)
    assert result.forces[3, 0] == pytest.approx(numerical, rel=2e-5, abs=2e-7)


def test_ewald_topology_correction_virial_matches_uniform_scaling():
    system = _topological_system()
    potential = Ewald(alpha=0.32, real_cutoff=7.0, kmax=6, one_four_scale=0.5)
    result = potential.compute(system)
    h = 2e-5
    plus, minus = system.copy(), system.copy()
    plus.box_size *= np.exp(h / 3.0)
    minus.box_size *= np.exp(-h / 3.0)
    plus.positions *= np.exp(h / 3.0)
    minus.positions *= np.exp(-h / 3.0)
    plus.wrap()
    minus.wrap()
    numerical = -3.0 * (potential.energy(plus) - potential.energy(minus)) / (2.0 * h)
    assert result.virial == pytest.approx(numerical, rel=3e-6, abs=3e-7)


def test_stream_writer_validates_before_advancing_index(tmp_path):
    writer = StreamingTrajectoryWriter(tmp_path / "trajectory.npy", 2, 3, 3, save_velocities=True)
    positions = np.zeros((3, 3))
    with pytest.raises(ValueError, match="velocities"):
        writer.append(positions, 0.0)
    assert writer.index == 0
    writer.append(positions, 0.0, velocities=positions)
    with pytest.raises(ValueError, match="strictly increasing"):
        writer.append(positions, 0.0, velocities=positions)
    assert writer.index == 1
    writer.append(positions + 1.0, 1.0, velocities=positions + 2.0)
    writer.close(metadata={"box_size": 10.0, "trajectory_interval": 1.0})
    opened = open_streaming_trajectory(tmp_path / "trajectory.npy")
    assert opened["positions"].shape == (2, 3, 3)
    assert np.array_equal(opened["velocities"][1], positions + 2.0)


def test_streamed_trajectory_can_be_analyzed_without_loading_to_memory(tmp_path):
    system = ParticleSystem.lattice(3, density=0.15, temperature=1.0, seed=4)
    path = tmp_path / "run.npy"
    result = SimulationEngine(system, IdealGas(), VelocityVerlet(), dt=0.01).run(
        100,
        sample_every=10,
        save_trajectory_every=2,
        save_velocities=True,
        save_unwrapped_trajectory=True,
        stream_trajectory_path=str(path),
    )
    streamed = open_streaming_trajectory(path)
    assert isinstance(streamed["positions"], np.memmap)
    assert streamed["metadata"]["mdkit_version"] == "1.0.0"
    assert streamed["metadata"]["trajectory_interval"] == pytest.approx(0.02)

    t_result, msd_result = mean_squared_displacement(result, remove_com=False)
    t_stream, msd_stream = mean_squared_displacement(streamed, remove_com=False)
    assert np.array_equal(t_result, t_stream)
    assert np.allclose(msd_result, msd_stream, rtol=1e-12, atol=1e-12)

    t_vacf, vacf = velocity_autocorrelation(streamed, remove_com=False)
    assert t_vacf.shape == vacf.shape
    assert np.isfinite(vacf).all()


def test_incomplete_stream_is_not_opened_as_completed(tmp_path):
    path = tmp_path / "partial.npy"
    writer = StreamingTrajectoryWriter(path, 3, 2, 3)
    writer.append(np.zeros((2, 3)), 0.0)
    writer.abort(reason="test interruption")
    with pytest.raises(ValueError, match="incomplete"):
        open_streaming_trajectory(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["complete"] is False
    assert meta["frames_written"] == 1


def test_stream_sidecar_cannot_escape_trajectory_directory(tmp_path):
    path = tmp_path / "safe.npy"
    writer = StreamingTrajectoryWriter(path, 1, 2, 3)
    writer.append(np.zeros((2, 3)), 0.0)
    writer.close()
    sidecar = path.with_suffix(".json")
    info = json.loads(sidecar.read_text())
    info["frame_times"] = "../outside.npy"
    sidecar.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="simple file names"):
        open_streaming_trajectory(path)


def test_topology_correction_cache_clears_when_topology_is_removed():
    system = _topological_system()
    potential = Ewald(alpha=0.32, real_cutoff=7.0, kmax=6)
    with_topology = potential.compute(system).energy
    system.topology = None
    without_topology = potential.compute(system).energy
    reference = Ewald(
        alpha=0.32, real_cutoff=7.0, kmax=6, exclude_bonded=False
    ).compute(system).energy
    assert without_topology == pytest.approx(reference, rel=1e-12, abs=1e-12)
    assert not np.isclose(with_topology, without_topology)


def test_unit_system_normalizes_numeric_input_to_floats():
    units = UnitSystem(length_m="2.0", energy_j=3, mass_kg=4, charge_c=5, temperature_k=6)
    assert units.length_m == 2.0
    assert isinstance(units.length_m, float)
    with pytest.raises(ValueError, match="finite positive"):
        UnitSystem(length_m="not-a-number")


def test_particle_system_factory_rejects_invalid_thermodynamic_inputs():
    with pytest.raises(ValueError, match="n_per_side"):
        ParticleSystem.lattice(2.5, density=0.2, temperature=1.0)
    with pytest.raises(ValueError, match="density"):
        ParticleSystem.lattice(2, density=0.0, temperature=1.0)
    with pytest.raises(ValueError, match="temperature"):
        ParticleSystem.lattice(2, density=0.2, temperature=-1.0)


def test_barostat_restores_state_before_reraising_unexpected_exception():
    class BrokenPotential:
        def compute(self, system):
            raise RuntimeError("intentional test failure")

    system = ParticleSystem([[2.0, 2.0], [5.0, 5.0]], np.zeros((2, 2)), [1.0, 1.0], 12.0)
    original_positions = system.positions.copy()
    original_box = system.box_size
    barostat = MonteCarloBarostat(pressure=0.0, temperature=1.0, seed=3)
    current = PotentialResult(0.0, np.zeros_like(system.positions), 0.0)
    with pytest.raises(RuntimeError, match="intentional test failure"):
        barostat.attempt(system, BrokenPotential(), current)
    assert system.box_size == original_box
    assert np.array_equal(system.positions, original_positions)


def test_simulation_failure_marks_streamed_trajectory_incomplete(tmp_path):
    class BrokenIntegrator(VelocityVerlet):
        def step(self, system, potential, dt, current):
            raise RuntimeError("intentional integration failure")

    system = ParticleSystem.lattice(2, density=0.1, temperature=0.0, seed=5)
    path = tmp_path / "failed_run.npy"
    engine = SimulationEngine(system, IdealGas(), BrokenIntegrator(), dt=0.01)

    with pytest.raises(RuntimeError, match="intentional integration failure"):
        engine.run(
            2,
            save_trajectory_every=1,
            stream_trajectory_path=str(path),
        )

    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["complete"] is False
    assert metadata["frames_written"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        open_streaming_trajectory(path)


def test_stream_writer_marks_new_file_incomplete_until_close(tmp_path):
    path = tmp_path / "early_exit.npy"
    writer = StreamingTrajectoryWriter(path, 2, 2, 3)
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["complete"] is False
    assert metadata["frames_written"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        open_streaming_trajectory(path)
    writer.abort(reason="simulated interruption")


def test_stream_metadata_cannot_override_integrity_fields(tmp_path):
    path = tmp_path / "reserved_metadata.npy"
    writer = StreamingTrajectoryWriter(path, 1, 2, 3)
    writer.append(np.zeros((2, 3)), 0.0)
    with pytest.raises(ValueError, match="reserved fields"):
        writer.close(metadata={"complete": False, "frames_written": 0})
    writer.abort(reason="metadata validation test")
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["complete"] is False
    assert metadata["frames_written"] == 1


def test_engine_marks_stream_incomplete_if_initial_frame_validation_fails(tmp_path):
    system = ParticleSystem.lattice(2, density=0.2, temperature=0.0, seed=3)
    engine = SimulationEngine(system, LennardJones(cutoff=1.5), dt=0.001)
    system.positions[0, 0] = np.nan
    path = tmp_path / "invalid_initial_frame.npy"
    with pytest.raises(ValueError, match="finite"):
        engine.run(steps=4, save_trajectory_every=1, stream_trajectory_path=str(path))
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["complete"] is False
    assert metadata["frames_written"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        open_streaming_trajectory(path)
