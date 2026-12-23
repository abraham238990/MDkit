"""A bonded pair (diatomic molecule): vibration frequency and energy conservation.

For two particles joined by a harmonic bond, the bond length oscillates as

    r(t) = r0 + A cos(omega t),   omega = sqrt(k / mu),   mu = m1 m2 / (m1 + m2)

Run with:
    python examples/08_harmonic_dimer.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mdkit import (
    HarmonicBond,
    ParticleSystem,
    SimulationEngine,
    Topology,
    VelocityVerlet,
    bond_lengths,
)

K, R0, MASSES = 10.0, 1.0, (1.0, 3.0)


def main():
    topology = Topology()
    topology.add_bond(0, 1, k=K, r0=R0)
    positions = np.array([[10.0, 10.0, 10.0], [11.2, 10.0, 10.0]])  # stretched by 0.2
    system = ParticleSystem(positions, np.zeros((2, 3)), np.array(MASSES), 20.0, topology=topology)

    engine = SimulationEngine(system, HarmonicBond(), VelocityVerlet(), dt=0.002)
    result = engine.run(4000, sample_every=40, save_trajectory_every=10)

    t = result.frame_times
    r = bond_lengths(result.trajectory, topology, system.box_size)[:, 0]
    mu = MASSES[0] * MASSES[1] / sum(MASSES)
    omega = np.sqrt(K / mu)
    exact = R0 + 0.2 * np.cos(omega * t)

    print(f"omega (theory)   = {omega:.4f}   period = {2 * np.pi / omega:.4f}")
    print(f"max |r - exact|  = {np.max(np.abs(r - exact)):.2e}")
    print(f"relative energy drift = {result.energy_drift():.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t, r, label="MDkit")
    axes[0].plot(t, exact, "k--", label=r"$r_0 + A\cos(\omega t)$")
    axes[0].set(xlabel="t*", ylabel="bond length (σ)", title="Dimer vibration")
    axes[0].legend()
    axes[1].plot(result.time, result.kinetic, label="K")
    axes[1].plot(result.time, result.potential, label="U (bond)")
    axes[1].plot(result.time, result.total, label="K + U")
    axes[1].set(xlabel="t*", ylabel="energy (ε)", title="Energy exchange, total conserved")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("harmonic_dimer.png", dpi=150)
    print("saved harmonic_dimer.png")


if __name__ == "__main__":
    main()
