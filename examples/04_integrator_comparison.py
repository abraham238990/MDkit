"""Compare integration algorithms from identical initial conditions."""

import matplotlib.pyplot as plt

from mdkit import LennardJones, ParticleSystem, compare_integrators
from mdkit.visualization.plots import (
    plot_integrator_comparison,
    plot_integrator_energy_error,
)

SEED = 42
DT = 0.002
STEPS = 3000

system = ParticleSystem.lattice(
    n_per_side=5,
    density=0.8,
    temperature=1.0,
    seed=SEED,
)

comparison = compare_integrators(
    system=system,
    potential=LennardJones(cutoff=2.5),
    dt=DT,
    steps=STEPS,
    sample_every=10,
)

print("Integrator comparison")
print("-" * 84)
print(
    f"{'Method':>16} | {'Energy drift':>14} | {'Energy fluct.':>14} "
    f"| {'Runtime (s)':>12}"
)
print("-" * 84)
for row in comparison.summary:
    print(
        f"{row['integrator']:>16} | "
        f"{row['energy_drift']:>14.3e} | "
        f"{row['relative_energy_fluctuation']:>14.3e} | "
        f"{row['runtime_seconds']:>12.3f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
plot_integrator_energy_error(comparison, ax=axes[0])
plot_integrator_comparison(comparison, metric="energy_drift", ax=axes[1])
fig.suptitle(f"Integrator comparison (dt={DT}, steps={STEPS})")
fig.tight_layout()
fig.savefig("docs/integrator_comparison.png", dpi=160)
plt.close(fig)
print("\nSaved docs/integrator_comparison.png")
