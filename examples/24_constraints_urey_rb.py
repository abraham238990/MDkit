"""Distance constraints, a rigid group, Urey--Bradley and RB torsions."""

import numpy as np

from mdkit import (
    ConstrainedVelocityVerlet,
    HarmonicAngle,
    IdealGas,
    ParticleSystem,
    RyckaertBellemans,
    SimulationEngine,
    Topology,
    UreyBradley,
)

# A non-collinear four-site reference geometry.
positions = np.array([
    [4.0, 4.0, 4.0],
    [5.0, 4.0, 4.0],
    [4.2, 5.0, 4.0],
    [4.2, 4.3, 5.0],
])
velocities = np.array([
    [0.00, 0.03, 0.00],
    [0.00, 0.00, 0.02],
    [0.01, 0.00, 0.00],
    [-0.01, -0.02, -0.02],
])

system = ParticleSystem(positions, velocities, np.ones(4), box_size=12.0)
topology = Topology()
# Store the independent fixed distances for one rigid, nonlinear molecule.
topology.add_rigid_molecule([0, 1, 2, 3], system)
topology.add_angle(
    0, 1, 2,
    force_constant=8.0,
    theta0=1.2,
    ub_force_constant=3.0,
    ub_distance=1.4,
)
topology.add_rb_dihedral(0, 1, 2, 3, [0.8, 0.2, 0.1, 0.04, 0.02, 0.01])
system.topology = topology

potential = HarmonicAngle() + UreyBradley() + RyckaertBellemans()
integrator = ConstrainedVelocityVerlet(tolerance=1e-11, max_iterations=200)
result = SimulationEngine(system, potential, integrator, dt=0.001).run(
    steps=1000,
    sample_every=20,
)

print(f"constraints: {system.topology.n_constraints}")
print(f"rigid-group energy drift: {result.energy_drift():.3e}")
print(f"final potential energy: {result.potential[-1]:.8f}")
