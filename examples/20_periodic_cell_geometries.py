"""Run a short LJ simulation in a triclinic periodic cell."""

import numpy as np

from mdkit import LennardJones, ParticleSystem, SimulationEngine, VelocityVerlet

rng = np.random.default_rng(24)
box = np.array(
    [
        [12.0, 2.8, 1.2],
        [0.0, 11.0, 1.6],
        [0.0, 0.0, 10.0],
    ]
)

n_per_axis = 4
fractional_grid = np.stack(
    np.meshgrid(*[(np.arange(n_per_axis) + 0.5) / n_per_axis] * 3, indexing="ij"),
    axis=-1,
).reshape(-1, 3)
fractional_positions = fractional_grid + rng.uniform(
    -0.004, 0.004, size=fractional_grid.shape
)
n_particles = fractional_positions.shape[0]
positions = fractional_positions @ box.T
velocities = rng.normal(0.0, 0.5, size=(n_particles, 3))
masses = np.ones(n_particles)

system = ParticleSystem(
    positions,
    velocities,
    masses,
    box=box,
)
system.remove_com_velocity()

potential = LennardJones(
    cutoff=2.5,
    neighbor_skin=0.3,
    force_shift=True,
)
engine = SimulationEngine(
    system,
    potential,
    integrator=VelocityVerlet(),
    dt=0.002,
)

result = engine.run(steps=500, sample_every=10)

print(f"Particles: {system.n_particles}")
print(f"Cell volume: {system.volume:.3f}")
print(f"Lattice-vector lengths: {system.box_lengths}")
print(f"Cell heights: {system.cell_heights}")
print(f"Unique-image radius: {system.minimum_image_radius:.3f}")
print(f"Final potential energy: {result.potential[-1]:.6f}")
