"""Compare direct Ewald, PME, and PPPM in a triclinic periodic cell."""

import numpy as np

from mdkit import Ewald, PME, PPPM, ParticleSystem

box = np.array(
    [
        [12.0, 0.0, 0.0],
        [1.7, 10.0, 0.0],
        [0.8, 1.1, 11.0],
    ]
)
fractional = np.array(
    [
        [0.13, 0.16, 0.18],
        [0.31, 0.24, 0.37],
        [0.53, 0.67, 0.28],
        [0.76, 0.82, 0.71],
        [0.24, 0.78, 0.53],
        [0.84, 0.31, 0.43],
    ]
)
charges = np.array([1.0, -1.0, 0.5, -0.5, 0.7, -0.7])
positions = fractional @ box.T
system = ParticleSystem(
    positions,
    np.zeros_like(positions),
    np.ones(charges.size),
    box_matrix=box,
    charges=charges,
)

methods = {
    "Direct Ewald": Ewald(
        alpha=0.35, real_cutoff=4.2, kmax=9, exclude_bonded=False
    ),
    "PME": PME(alpha=0.35, real_cutoff=4.2, mesh=(48, 48, 48), exclude_bonded=False),
    "PPPM": PPPM(
        alpha=0.35, real_cutoff=4.2, mesh=(48, 48, 48), exclude_bonded=False
    ),
}

reference = methods["Direct Ewald"].compute(system)
for name, method in methods.items():
    result = method.compute(system)
    force_rms = np.sqrt(np.mean((result.forces - reference.forces) ** 2))
    print(
        f"{name:12s} energy={result.energy: .10f} "
        f"dE={result.energy - reference.energy:+.3e} "
        f"force_RMS={force_rms:.3e}"
    )

print("\nThe mesh size, alpha, real cutoff, and Ewald kmax should be converged together.")
