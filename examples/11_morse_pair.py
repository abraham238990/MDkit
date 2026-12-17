"""A simple two-particle Morse interaction.

Run from the project root with:
    python examples/11_morse_pair.py
"""

import numpy as np

from mdkit import Morse, ParticleSystem, SimulationEngine


def main():
    positions = np.array([[4.0, 5.0, 5.0], [5.8, 5.0, 5.0]])
    system = ParticleSystem(
        positions,
        velocities=np.zeros_like(positions),
        masses=np.ones(2),
        box_size=12.0,
    )
    potential = Morse(
        depth=1.0,
        alpha=2.0,
        r_e=1.0,
        cutoff=4.0,
        shift=True,
        neighbor_skin=0.3,
    )

    initial = potential.compute(system)
    print(f"Initial separation: {np.linalg.norm(system.positions[1] - system.positions[0]):.4f}")
    print(f"Initial Morse energy: {initial.energy:.6f}")

    result = SimulationEngine(system, potential, dt=0.001).run(
        steps=2000,
        sample_every=20,
        save_trajectory_every=20,
    )
    final_distance = np.linalg.norm(system.minimum_image(system.positions[1] - system.positions[0]))
    print(f"Final separation: {final_distance:.4f}")
    print(f"Relative energy drift: {result.energy_drift():.3e}")


if __name__ == "__main__":
    main()
