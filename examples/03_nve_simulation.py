"""NVE Lennard-Jones fluid: energies, temperature, pressure and g(r)."""

import matplotlib.pyplot as plt

from mdkit import (
    LennardJones,
    ParticleSystem,
    SimulationEngine,
    VelocityVerlet,
    radial_distribution,
)
from mdkit.io.trajectory import save_result
from mdkit.visualization.plots import plot_energy, plot_rdf, plot_temperature

SEED = 42
system = ParticleSystem.lattice(n_per_side=6, density=0.8, temperature=1.2, seed=SEED)
engine = SimulationEngine(system, LennardJones(cutoff=2.5), VelocityVerlet(), dt=0.004)

engine.run(2000)  # equilibration: melts the initial lattice
result = engine.run(4000, sample_every=20, save_trajectory_every=40)

print(f"relative energy drift: {result.energy_drift():.2e}")
print(f"<T*> = {result.temperature.mean():.3f}   <P*> = {result.pressure.mean():.3f}")

r, g = radial_distribution(result.trajectory, system.box_size, n_bins=80)
save_result(result, "lj_nve.npz", extra_metadata={"seed": SEED})

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
plot_energy(result, axes[0])
plot_temperature(result, axes[1])
plot_rdf(r, g, axes[2])
fig.tight_layout()
fig.savefig("lj_nve.png", dpi=150)
print("saved lj_nve.png and lj_nve.npz")
