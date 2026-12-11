"""Instantaneous mechanical properties (reduced units, k_B = 1)."""

from __future__ import annotations

import numpy as np


def kinetic_energy(system) -> float:
    """K = sum_i (1/2) m_i v_i^2."""
    return 0.5 * float(np.sum(system.masses[:, None] * system.velocities**2))


def temperature(system) -> float:
    """T = 2K / (N_f k_B)."""
    return 2.0 * kinetic_energy(system) / system.degrees_of_freedom


def total_momentum(system) -> np.ndarray:
    return (system.masses[:, None] * system.velocities).sum(axis=0)


def center_of_mass(system) -> np.ndarray:
    return (system.masses[:, None] * system.positions).sum(axis=0) / system.masses.sum()


def pressure(system, virial: float) -> float:
    """P = (2K + W) / (dim V), with W = sum_{i<j} r_ij . F_ij."""
    return (2.0 * kinetic_energy(system) + virial) / (system.dim * system.volume)
