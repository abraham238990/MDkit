"""Cell-list neighbors, force-shifted Lennard-Jones and unwrapped trajectories."""

from mdkit import (
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VerletNeighborList,
    mean_squared_displacement,
)


def main():
    system = ParticleSystem.lattice(6, density=0.6, temperature=1.0, seed=17)

    # The shared list is constructed with periodic cells and can be reused by
    # any finite-range pair potentials added to this composite later.
    neighbors = VerletNeighborList(cutoff=2.5, skin=0.3)
    potential = LennardJones(
        cutoff=2.5,
        force_shift=True,
        neighbor_list=neighbors,
    )

    engine = SimulationEngine(system, potential, dt=0.002)
    result = engine.run(
        steps=2_000,
        sample_every=100,
        save_trajectory_every=10,
        save_unwrapped_trajectory=True,
    )

    time, msd = mean_squared_displacement(result, max_lag=100)
    print(f"Neighbor-list rebuilds: {neighbors.n_rebuilds}")
    print(f"Saved frames: {result.trajectory.shape[0]}")
    print(f"Final MSD: {msd[-1]:.6g} at t={time[-1]:.4g}")


if __name__ == "__main__":
    main()
