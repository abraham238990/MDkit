"""Lennard-Jones + Coulomb interactions sharing one Verlet neighbor list.

Run from the project root with:
    python examples/10_lj_coulomb_shared_neighbors.py
"""

import numpy as np

from mdkit import Coulomb, LennardJones, ParticleSystem, SimulationEngine, VerletNeighborList


def main():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [5.0, 5.0, 5.0],
            [8.0, 5.0, 5.0],
        ]
    )
    system = ParticleSystem(
        positions,
        velocities=np.zeros_like(positions),
        masses=np.ones(4),
        box_size=10.0,
        charges=[1.0, -1.0, 1.0, -1.0],
    )

    # The list cutoff must cover the largest physical cutoff in the composite.
    shared = VerletNeighborList(cutoff=3.0, skin=0.3)
    potential = LennardJones(cutoff=2.5, neighbor_list=shared) + Coulomb(
        coulomb_constant=1.0,
        cutoff=3.0,
        shift="force",
        neighbor_list=shared,
    )

    initial = potential.compute(system)
    print(f"Initial potential energy: {initial.energy:.6f}")
    print(f"Initial virial: {initial.virial:.6f}")

    engine = SimulationEngine(system, potential, dt=0.001)
    result = engine.run(steps=1000, sample_every=20)
    print(f"Final total energy: {result.total[-1]:.6f}")
    print(f"Neighbor-list builds: {shared.n_rebuilds}")
    print(f"Candidate pairs in list: {shared.n_pairs}")


if __name__ == "__main__":
    main()
