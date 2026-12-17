"""Example 19: assign atom types and scale 1-4 LJ/Coulomb interactions."""

import numpy as np

from mdkit import AtomType, ForceField, ParticleSystem, Topology

positions = np.array(
    [[2.0, 2.0, 2.0], [5.4, 2.0, 2.0], [8.8, 2.0, 2.0], [12.2, 2.0, 2.0]]
)
system = ParticleSystem(
    positions,
    np.zeros_like(positions),
    np.ones(4),
    box_size=40.0,
    topology=Topology.chain(4),
)
force_field = ForceField(
    [AtomType("C", mass=12.011, charge=-0.1, sigma=3.4, epsilon=0.36)]
)
lj, coulomb = force_field.assign_nonbonded(
    system,
    ["C"] * system.n_particles,
    lj_cutoff=12.0,
    coulomb_cutoff=12.0,
    lj_14_scale=0.5,
    coulomb_14_scale=0.8333333333,
)

print("1-4 pairs:", system.topology.one_four_pairs.tolist())
print("Masses:", system.masses)
print("Charges:", system.charges)
print("LJ 1-4 scale:", lj.one_four_scale)
print("Coulomb 1-4 scale:", coulomb.one_four_scale)
print("Nonbonded potential energy:", (lj + coulomb).energy(system))
print("Note: these are user-supplied illustrative scales, not universal force-field defaults.")
