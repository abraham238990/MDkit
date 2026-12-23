"""Bead-spring polymer melt: harmonic bonds + Lennard-Jones between non-bonded beads.

18 chains of 12 beads. The chains start as rigid serpentine rods on a lattice and
relax under Langevin (NVT) dynamics. We follow the radius of gyration and
compare bond-length and end-to-end distributions.

Run with:
    python examples/09_bead_spring_polymer.py
"""

import matplotlib.pyplot as plt

from mdkit import (
    HarmonicBond,
    LangevinBAOAB,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    bond_lengths,
    end_to_end_distance,
    radius_of_gyration,
)

TEMPERATURE, K, R0, DT = 1.0, 100.0, 1.0, 0.003
SEED = 7


def main():
    system = ParticleSystem.chains(
        n_per_side=6,
        chain_length=12,
        density=0.6,
        temperature=TEMPERATURE,
        k=K,
        r0=R0,
        seed=SEED,
    )
    # LennardJones leaves bonded pairs out by default; HarmonicBond acts on them instead.
    potential = LennardJones(cutoff=2.5, neighbor_skin=0.3) + HarmonicBond()
    thermostat = LangevinBAOAB(temperature=TEMPERATURE, gamma=1.0, seed=SEED)
    engine = SimulationEngine(system, potential, thermostat, dt=DT)

    result = engine.run(40_000, sample_every=200, save_trajectory_every=200)
    traj, box, topo = result.trajectory, system.box_size, system.topology
    rg = radius_of_gyration(traj, topo, box)  # (frames, chains)
    ree = end_to_end_distance(traj, topo, box)
    bonds = bond_lengths(traj, topo, box)

    half = len(result.frame_times) // 2  # discard the relaxation
    print(f"chains: {rg.shape[1]}   beads: {system.n_particles}   bonds: {topo.n_bonds}")
    print(f"<T*> (second half)  = {result.temperature[len(result.time) // 2 :].mean():.3f}")
    print(f"<Rg> initial -> final = {rg[0].mean():.3f} -> {rg[half:].mean():.3f}")
    print(f"<Ree> final           = {ree[half:].mean():.3f}")
    print(f"<bond length> final   = {bonds[half:].mean():.3f}  (r0 = {R0})")
    print(f"<Ree^2>/<Rg^2> final  = {(ree[half:] ** 2).mean() / (rg[half:] ** 2).mean():.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(result.frame_times, rg.mean(axis=1))
    axes[0].set(xlabel="t*", ylabel="<Rg> (σ)", title="Chain relaxation")
    axes[1].hist(bonds[half:].ravel(), bins=50, density=True)
    axes[1].axvline(R0, color="k", ls="--", label="r0")
    axes[1].set(xlabel="bond length (σ)", ylabel="density", title="Bond lengths")
    axes[1].legend()
    axes[2].hist(ree[half:].ravel(), bins=40, density=True)
    axes[2].set(xlabel="end-to-end distance (σ)", ylabel="density", title="End-to-end distance")
    fig.tight_layout()
    fig.savefig("bead_spring_polymer.png", dpi=150)
    print("saved bead_spring_polymer.png")


if __name__ == "__main__":
    main()
