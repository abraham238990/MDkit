"""Example 16: Particle-Mesh Ewald and comparison with direct Ewald."""

import numpy as np

from mdkit import Ewald, PME, ParticleSystem

positions = np.array(
    [
        [2.0, 2.0, 2.0],
        [5.0, 5.0, 5.0],
        [8.0, 7.0, 6.0],
        [3.0, 8.0, 9.0],
    ]
)
charges = np.array([1.0, -1.0, 0.5, -0.5])
system = ParticleSystem(
    positions,
    np.zeros_like(positions),
    np.ones(4),
    box_size=12.0,
    charges=charges,
)

pme = PME(alpha=0.32, real_cutoff=5.0, mesh=40)
reference = Ewald(alpha=0.32, real_cutoff=5.0, kmax=10)

pme_result = pme.compute(system)
ewald_result = reference.compute(system)

print(f"PME energy:          {pme_result.energy:.10f}")
print(f"Direct Ewald energy: {ewald_result.energy:.10f}")
print(f"Energy difference:   {pme_result.energy - ewald_result.energy:.3e}")
print(f"Force RMS difference: {np.sqrt(np.mean((pme_result.forces - ewald_result.forces)**2)):.3e}")
print("Increase the mesh and converge alpha/real_cutoff together for production use.")
