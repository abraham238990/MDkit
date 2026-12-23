"""Validate MSD, VACF and D against the exact solution for free Brownian particles.

Non-interacting particles with Langevin friction gamma at temperature T (m = 1):

    D = T / gamma
    C(t)/C(0) = exp(-gamma t)
    MSD(t) = 2 * dim * D * [t - (1 - exp(-gamma t)) / gamma]

Run with:
    python examples/07_free_brownian_validation.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mdkit import (
    IdealGas,
    LangevinBAOAB,
    ParticleSystem,
    SimulationEngine,
    diffusion_coefficient,
    mean_squared_displacement,
    velocity_autocorrelation,
)

TEMPERATURE, GAMMA, DT = 1.0, 1.0, 0.01


def main():
    system = ParticleSystem.lattice(6, density=0.05, temperature=TEMPERATURE, seed=11)
    thermostat = LangevinBAOAB(temperature=TEMPERATURE, gamma=GAMMA, seed=7)
    engine = SimulationEngine(system, IdealGas(), thermostat, dt=DT)
    engine.run(500, sample_every=100)
    result = engine.run(8000, sample_every=100, save_trajectory_every=2, save_velocities=True)

    # remove_com=False: with independent noise the free-particle reference has no COM constraint
    kw = dict(remove_com=False, warn_thermostat=False, window=(3.0, 6.0), max_lag=400)
    est = diffusion_coefficient(result, "both", **kw)
    exact = TEMPERATURE / GAMMA
    print(f"exact D* = {exact:.4f}")
    print("Einstein  :", est["msd"])
    print("Green-Kubo:", est["green_kubo"])

    t, msd = mean_squared_displacement(result, remove_com=False, max_lag=400)
    tv, c = velocity_autocorrelation(result, remove_com=False, normalize=True, max_lag=400)
    exact_msd = 6 * exact * (t - (1 - np.exp(-GAMMA * t)) / GAMMA)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t, msd, label="MDkit")
    axes[0].plot(t, exact_msd, "k--", label="exact")
    axes[0].set(xlabel="t*", ylabel="MSD (σ²)", title="Mean squared displacement")
    axes[0].legend()
    axes[1].plot(tv, c, label="MDkit")
    axes[1].plot(tv, np.exp(-GAMMA * tv), "k--", label="exp(-γt)")
    axes[1].set(xlabel="t*", ylabel="C(t)/C(0)", title="Velocity autocorrelation", xlim=(0, 5))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("free_brownian_validation.png", dpi=150)
    print("saved free_brownian_validation.png")


if __name__ == "__main__":
    main()
