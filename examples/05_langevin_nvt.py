"""Langevin dynamics in the canonical (NVT) ensemble.

Run with:
    python examples/05_langevin_nvt.py
"""

import matplotlib.pyplot as plt

from mdkit import LangevinBAOAB, LennardJones, ParticleSystem, SimulationEngine
from mdkit.visualization.plots import (
    plot_temperature,
    plot_velocity_component_distribution,
)


def main():
    target_temperature = 1.0
    system = ParticleSystem.lattice(
        n_per_side=5,
        density=0.7,
        temperature=1.5,
        seed=17,
    )

    thermostat = LangevinBAOAB(
        temperature=target_temperature,
        gamma=1.0,
        seed=2026,
    )
    engine = SimulationEngine(
        system,
        LennardJones(cutoff=2.5),
        integrator=thermostat,
        dt=0.002,
    )

    # The first part allows the system to relax towards the target temperature.
    engine.run(steps=5000, sample_every=20)

    # Production run: retain time series and a sparse coordinate trajectory.
    result = engine.run(
        steps=15000,
        sample_every=20,
        save_trajectory_every=100,
    )
    print(f"Ensemble: {result.metadata['ensemble']}")
    print(f"Mean temperature: {result.temperature.mean():.3f}")
    print(f"Target temperature: {result.metadata['target_temperature']:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_temperature(result, ax=axes[0])
    axes[0].axhline(target_temperature, color="black", linestyle="--", label="Target")
    axes[0].legend()
    plot_velocity_component_distribution(
        system,
        temperature=target_temperature,
        component=0,
        bins=35,
        ax=axes[1],
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
