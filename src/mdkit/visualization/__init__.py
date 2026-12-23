"""Optional Matplotlib plotting helpers (Matplotlib is imported lazily)."""

from mdkit.visualization.plots import (
    plot_energy,
    plot_green_kubo_integral,
    plot_integrator_comparison,
    plot_integrator_energy_error,
    plot_msd,
    plot_rdf,
    plot_temperature,
    plot_vacf,
    plot_velocity_component_distribution,
)

__all__ = [
    "plot_energy",
    "plot_green_kubo_integral",
    "plot_integrator_comparison",
    "plot_integrator_energy_error",
    "plot_msd",
    "plot_rdf",
    "plot_temperature",
    "plot_vacf",
    "plot_velocity_component_distribution",
]
