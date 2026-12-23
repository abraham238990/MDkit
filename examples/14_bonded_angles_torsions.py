"""Combine harmonic bonds/angles with proper and improper torsions."""

import numpy as np

from mdkit import (
    HarmonicAngle,
    HarmonicBond,
    HarmonicImproper,
    ParticleSystem,
    PeriodicTorsion,
    SimulationEngine,
    Topology,
    VelocityVerlet,
)


positions = np.array([
    [5.0, 5.0, 5.0],
    [6.0, 5.1, 5.0],
    [6.8, 6.0, 5.2],
    [7.1, 6.4, 6.0],
])
velocities = np.zeros_like(positions)
masses = np.ones(4)

topology = Topology()
topology.add_bond(0, 1, k=300.0, r0=1.0)
topology.add_bond(1, 2, k=300.0, r0=1.2)
topology.add_bond(2, 3, k=300.0, r0=1.0)
topology.add_angle(0, 1, 2, force_constant=25.0, theta0=2.0)
topology.add_angle(1, 2, 3, force_constant=25.0, theta0=2.1)
topology.add_dihedral(0, 1, 2, 3, force_constant=2.0, multiplicity=3, phase=0.0)
# Improper terms use the ordered i-j-k-l torsion convention, in radians.
topology.add_improper(0, 1, 2, 3, force_constant=4.0, phi0=0.2)

system = ParticleSystem(positions, velocities, masses, box_size=20.0, topology=topology)
potential = HarmonicBond() + HarmonicAngle() + PeriodicTorsion() + HarmonicImproper()

result = SimulationEngine(system, potential, VelocityVerlet(), dt=0.0005).run(
    steps=2000,
    sample_every=20,
)
print("Final bonded potential energy:", result.potential[-1])
print("Topology:", topology)
