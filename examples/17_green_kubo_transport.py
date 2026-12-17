"""Example 17: Green-Kubo viscosity and thermal conductivity estimators.

The generated time series are synthetic correlated observables. Replace them
with microscopic stress tensors and extensive heat-current samples from a
validated equilibrium trajectory before interpreting transport coefficients.
"""

import numpy as np

from mdkit import thermal_conductivity_from_heat_flux, viscosity_from_stress

rng = np.random.default_rng(17)
n_frames = 20_000
frame_interval = 0.002

# Correlated synthetic data, not a physical MD stress/heat-flux calculation.
def correlated_noise(shape, persistence=0.92):
    noise = rng.normal(size=shape)
    result = np.zeros_like(noise)
    for frame in range(1, shape[0]):
        result[frame] = persistence * result[frame - 1] + np.sqrt(1 - persistence**2) * noise[frame]
    return result

stress = np.zeros((n_frames, 3, 3))
for i, j in ((0, 1), (0, 2), (1, 2)):
    values = correlated_noise((n_frames,))
    stress[:, i, j] = values
    stress[:, j, i] = values
heat_flux = correlated_noise((n_frames, 3), persistence=0.95)

time_eta, eta_running = viscosity_from_stress(
    stress,
    frame_interval=frame_interval,
    volume=1000.0,
    temperature=1.0,
    max_lag=5000,
)
time_kappa, kappa_running = thermal_conductivity_from_heat_flux(
    heat_flux,
    frame_interval=frame_interval,
    volume=1000.0,
    temperature=1.0,
    max_lag=5000,
)

print(f"Viscosity integral at final lag: {eta_running[-1]:.6g}")
print(f"Thermal conductivity at final lag: {kappa_running[-1]:.6g}")
print("These synthetic values are only an API demonstration, not material properties.")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(time_eta, eta_running)
    axes[0].set(xlabel="Time", ylabel="Running viscosity", title="Green-Kubo viscosity")
    axes[1].plot(time_kappa, kappa_running)
    axes[1].set(xlabel="Time", ylabel="Running conductivity", title="Green-Kubo conductivity")
    fig.tight_layout()
    output_path = output_dir / "green_kubo_transport.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Plot saved to: {output_path}")
except ImportError:
    pass
