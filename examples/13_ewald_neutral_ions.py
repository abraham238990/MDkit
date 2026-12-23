"""Neutral ionic fluid with direct Ewald summation (small/medium systems)."""

import numpy as np

from mdkit import (
    Ewald,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    VerletNeighborList,
)


system = ParticleSystem.lattice(
    n_per_side=4,
    density=0.4,
    temperature=0.8,
    seed=18,
    charges=np.tile([1.0, -1.0], 32),
)

neighbors = VerletNeighborList(cutoff=2.6, skin=0.1)
potential = LennardJones(
    cutoff=2.5, exclude_bonded=False, neighbor_list=neighbors
) + Ewald(
    alpha=0.35,
    real_cutoff=2.6,
    kmax=4,
    neighbor_list=neighbors,
)

result = SimulationEngine(system, potential, VelocityVerlet(), dt=0.001).run(
    steps=500,
    sample_every=10,
    save_trajectory_every=50,
)

print(f"Ensemble: {result.metadata['ensemble']}")
print(f"Final potential energy: {result.potential[-1]:.6f}")
print(f"Total charge: {result.metadata['total_charge']:.3g}")
print("Ewald metadata:", result.metadata["potential_parameters"]["components"][1])
