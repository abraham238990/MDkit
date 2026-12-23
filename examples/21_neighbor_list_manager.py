"""Use independent Verlet lists for interactions with different cutoffs."""

import numpy as np

from mdkit import (
    Coulomb,
    LennardJones,
    NeighborListManager,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
)


system = ParticleSystem.lattice(
    n_per_side=6,
    density=0.5,
    temperature=0.8,
    seed=21,
)
system.charges = (-1.0) ** np.arange(system.n_particles)

manager = NeighborListManager(skin=0.3, max_pairs_per_chunk=4096)
lj_pairs = manager.for_interaction("lennard-jones", cutoff=2.5)
coulomb_pairs = manager.for_interaction("coulomb", cutoff=3.0)

potential = LennardJones(cutoff=2.5, neighbor_list=lj_pairs) + Coulomb(
    cutoff=3.0,
    neighbor_list=coulomb_pairs,
)
engine = SimulationEngine(system, potential, VelocityVerlet(), dt=0.002)
result = engine.run(steps=20, sample_every=5)

print(f"Final total energy: {result.total[-1]:.6f}")
for interaction, stats in manager.statistics().items():
    print(interaction, stats)
