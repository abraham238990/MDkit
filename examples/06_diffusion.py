"""Self-diffusion of a Lennard-Jones liquid: MSD (Einstein) and VACF (Green-Kubo).

Protocol:
  1. equilibrate with Langevin dynamics (NVT) at the target temperature;
  2. switch to NVE (Velocity Verlet) for production, so the dynamics are Newtonian;
  3. save positions and velocities, then analyse.

Run with:
    python examples/06_diffusion.py
"""

import matplotlib.pyplot as plt

from mdkit import (
    LangevinBAOAB,
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    diffusion_coefficient,
    mean_squared_displacement,
    velocity_autocorrelation,
)
from mdkit.visualization.plots import plot_green_kubo_integral, plot_msd, plot_vacf

TEMPERATURE = 1.0
DENSITY = 0.8
DT = 0.004
SEED = 42


def main():
    system = ParticleSystem.lattice(6, density=DENSITY, temperature=1.5, seed=SEED)
    # Verlet neighbor list: same physics as the full O(N^2) evaluation, several times faster.
    potential = LennardJones(cutoff=2.5, neighbor_skin=0.3)

    # 1) NVT equilibration (melts the lattice and sets the temperature)
    thermostat = LangevinBAOAB(temperature=TEMPERATURE, gamma=1.0, seed=SEED)
    SimulationEngine(system, potential, thermostat, dt=DT).run(6000, sample_every=500)

    # 2) NVE production (Newtonian dynamics) after a short settling run
    engine = SimulationEngine(system, potential, VelocityVerlet(), dt=DT)
    engine.run(2000, sample_every=500)
    result = engine.run(
        50_000,
        sample_every=100,
        save_trajectory_every=10,  # frame spacing: 10 * dt = 0.04
        save_velocities=True,
    )
    print(f"<T*> = {result.temperature.mean():.3f}   energy drift = {result.energy_drift():.1e}")

    # 3) Analysis. The window must lie in the linear regime of the MSD / plateau of D(t).
    window = (4.0, 12.0)
    estimates = diffusion_coefficient(result, "both", window=window, max_lag=500)
    print("Einstein  :", estimates["msd"])
    print("Green-Kubo:", estimates["green_kubo"])

    t, msd = mean_squared_displacement(result, max_lag=500)
    tv, vacf = velocity_autocorrelation(result, max_lag=500)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    plot_msd(t, msd, estimates["msd"], ax=axes[0])
    axes[0].set_title("Mean squared displacement")
    plot_vacf(tv, vacf, ax=axes[1])
    axes[1].set_xlim(0, 4)
    axes[1].set_title("Velocity autocorrelation")
    plot_green_kubo_integral(tv, vacf, system.dim, estimates["green_kubo"], ax=axes[2])
    axes[2].set_title("Green-Kubo running integral")
    fig.tight_layout()
    fig.savefig("diffusion_lj.png", dpi=150)
    print("saved diffusion_lj.png")


if __name__ == "__main__":
    main()
