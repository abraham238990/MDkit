"""Matplotlib helpers (requires the optional ``plot`` extra)."""

from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib.pyplot as plt

    return plt


def plot_energy(result, ax=None):
    """Kinetic, potential and total energy versus time."""
    ax = ax or _plt().subplots()[1]
    ax.plot(result.time, result.kinetic, label="K")
    ax.plot(result.time, result.potential, label="U")
    ax.plot(result.time, result.total, label="E = K + U")
    ax.set_xlabel("t*")
    ax.set_ylabel("Energy (ε)")
    ax.legend()
    return ax


def plot_temperature(result, ax=None):
    """Instantaneous temperature versus time."""
    ax = ax or _plt().subplots()[1]
    ax.plot(result.time, result.temperature)
    ax.set_xlabel("t*")
    ax.set_ylabel("T*")
    return ax


def plot_rdf(r, g, ax=None):
    """Radial distribution function."""
    ax = ax or _plt().subplots()[1]
    ax.plot(r, g)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("r*")
    ax.set_ylabel("g(r)")
    return ax


def plot_integrator_energy_error(comparison, ax=None):
    """Plot relative total-energy error versus time for each integrator."""
    ax = ax or _plt().subplots()[1]
    for name, result in comparison.results.items():
        initial_energy = float(result.total[0])
        scale = max(abs(initial_energy), np.finfo(float).eps)
        relative_error = (result.total - initial_energy) / scale
        ax.plot(result.time, relative_error, label=name)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("t*")
    ax.set_ylabel("Relative total-energy error")
    ax.legend()
    return ax


def plot_integrator_comparison(comparison, metric="energy_drift", ax=None):
    """Plot a summary metric from an :class:`IntegratorComparison`.

    Supported metrics are ``energy_drift``, ``relative_energy_fluctuation``,
    ``mean_temperature``, ``temperature_std``, ``max_momentum_norm`` and
    ``runtime_seconds``.
    """
    labels = {
        "energy_drift": "Maximum relative energy drift",
        "relative_energy_fluctuation": "Relative energy fluctuation",
        "mean_temperature": "Mean temperature (T*)",
        "temperature_std": "Temperature standard deviation (T*)",
        "max_momentum_norm": "Maximum momentum norm",
        "runtime_seconds": "Runtime (s)",
    }
    if metric not in labels:
        choices = ", ".join(labels)
        raise ValueError(f"Unsupported metric {metric!r}. Choose from: {choices}")

    rows = comparison.summary
    ax = ax or _plt().subplots()[1]
    ax.bar([row["integrator"] for row in rows], [row[metric] for row in rows])
    ax.set_ylabel(labels[metric])
    ax.set_xlabel("Integrator")
    ax.tick_params(axis="x", rotation=20)
    return ax


def plot_velocity_component_distribution(
    system, temperature, mass=None, component=0, bins=40, ax=None
):
    """Plot a velocity-component histogram with its Maxwell-Boltzmann PDF.

    The selected component is one Cartesian direction (0, 1 or 2). For a
    system with non-identical particle masses, pass the mass whose
    distribution is being inspected; otherwise the system must be
    monodisperse.
    """
    from mdkit.analysis.maxwell_boltzmann import maxwell_boltzmann_velocity_pdf

    if component not in range(system.dim):
        raise ValueError("component must identify an existing Cartesian direction")
    if not isinstance(bins, int) or bins <= 0:
        raise ValueError("bins must be a positive integer")
    if mass is None:
        if not np.allclose(system.masses, system.masses[0]):
            raise ValueError("mass must be provided for systems with different particle masses")
        mass = float(system.masses[0])

    values = system.velocities[:, component]
    ax = ax or _plt().subplots()[1]
    ax.hist(values, bins=bins, density=True, alpha=0.55, label="Simulation")
    sigma = np.sqrt(float(temperature) / float(mass))
    lower = min(float(np.min(values)), -4.0 * sigma)
    upper = max(float(np.max(values)), 4.0 * sigma)
    grid = np.linspace(lower, upper, 400)
    pdf = maxwell_boltzmann_velocity_pdf(grid, temperature, mass=mass)
    ax.plot(grid, pdf, label="Maxwell-Boltzmann")
    ax.set_xlabel(f"Velocity component v[{component}] (reduced units)")
    ax.set_ylabel("Probability density")
    ax.legend()
    return ax


def plot_msd(time, msd, estimate=None, ax=None, loglog=False):
    """Mean squared displacement; if an Einstein ``estimate`` is given, draw its fit window."""
    ax = ax or _plt().subplots()[1]
    ax.plot(time, msd, label="MSD")
    if estimate is not None:
        lo, hi = estimate.window
        t = np.linspace(lo, hi, 50)
        line = estimate.details["intercept"] + 2.0 * estimate.dim * estimate.value * t
        ax.axvspan(lo, hi, color="gray", alpha=0.12, label="fit window")
        ax.plot(t, line, "k--", lw=1.5, label=f"D* = {estimate.value:.3g}")
    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("t*")
    ax.set_ylabel("MSD (σ²)")
    ax.legend()
    return ax


def plot_vacf(time, vacf, ax=None, normalized=True):
    """Velocity autocorrelation function (pass ``normalize=True`` data or normalize here)."""
    ax = ax or _plt().subplots()[1]
    vacf = np.asarray(vacf, dtype=float)
    ax.plot(time, vacf / vacf[0] if normalized else vacf)
    ax.axhline(0.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("t*")
    ax.set_ylabel("C(t) / C(0)" if normalized else "C(t)")
    return ax


def plot_green_kubo_integral(time, vacf, dim, estimate=None, ax=None):
    """Running Green-Kubo integral D(t); the plateau is the diffusion coefficient."""
    from mdkit.analysis.transport import green_kubo_running_integral

    ax = ax or _plt().subplots()[1]
    ax.plot(time, green_kubo_running_integral(time, vacf, dim), label="D(t)")
    if estimate is not None:
        lo, hi = estimate.window
        ax.axvspan(lo, hi, color="gray", alpha=0.12, label="plateau window")
        ax.axhline(estimate.value, color="k", ls="--", lw=1.5, label=f"D* = {estimate.value:.3g}")
    ax.set_xlabel("t*")
    ax.set_ylabel("D*(t)")
    ax.legend()
    return ax
