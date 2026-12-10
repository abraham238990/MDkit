"""Matplotlib helpers (requires the optional ``plot`` extra)."""

from __future__ import annotations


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
    ax = ax or _plt().subplots()[1]
    ax.plot(result.time, result.temperature)
    ax.set_xlabel("t*")
    ax.set_ylabel("T*")
    return ax


def plot_rdf(r, g, ax=None):
    ax = ax or _plt().subplots()[1]
    ax.plot(r, g)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("r*")
    ax.set_ylabel("g(r)")
    return ax
