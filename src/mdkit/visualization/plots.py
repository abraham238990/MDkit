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
