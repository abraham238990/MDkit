"""Example 18: stream a trajectory to disk without accumulating frames in RAM."""

from pathlib import Path

from mdkit import LennardJones, ParticleSystem, SimulationEngine, VelocityVerlet, VerletNeighborList
from mdkit.io import open_streaming_trajectory

system = ParticleSystem.lattice(
    n_per_side=6,
    density=0.30,
    temperature=1.0,
    seed=18,
)
neighbor_list = VerletNeighborList(cutoff=2.5, skin=0.3)
potential = LennardJones(cutoff=2.5, neighbor_list=neighbor_list)
engine = SimulationEngine(system, potential, VelocityVerlet(), dt=0.002)

output = Path("results/production.npy")
result = engine.run(
    5_000,
    sample_every=20,
    save_trajectory_every=10,
    save_velocities=True,
    save_unwrapped_trajectory=True,
    stream_trajectory_path=str(output),
)

print("Trajectory storage:", result.metadata["trajectory_storage"])
print("Memory-mapped result:", type(result.trajectory).__name__, result.trajectory.shape)
files = open_streaming_trajectory(output)
print("Reopened positions:", files["positions"].shape)
print("Reopened velocities:", files["velocities"].shape)
print("Companion files:", sorted(output.parent.glob("production*")))
