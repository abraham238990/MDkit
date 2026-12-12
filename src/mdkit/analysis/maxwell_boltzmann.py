"""Maxwell-Boltzmann probability densities in reduced or physical units."""

from __future__ import annotations

import numpy as np


def _validate_thermal_parameters(
    temperature: float, mass: float, k_b: float
) -> tuple[float, float, float]:
    temperature = float(temperature)
    mass = float(mass)
    k_b = float(k_b)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite, positive number")
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mass must be a finite, positive number")
    if not np.isfinite(k_b) or k_b <= 0:
        raise ValueError("k_b must be a finite, positive number")
    return temperature, mass, k_b


def maxwell_boltzmann_velocity_pdf(
    velocity, temperature: float, mass: float = 1.0, k_b: float = 1.0
):
    r"""Probability density of one Cartesian velocity component.

    .. math::
        f(v_\alpha)=\sqrt{\frac{m}{2\pi k_B T}}
        \exp\left(-\frac{m v_\alpha^2}{2k_B T}\right).

    ``velocity`` may be a scalar or NumPy-compatible array. MDkit's reduced
    units use ``k_b=1`` by default.
    """
    temperature, mass, k_b = _validate_thermal_parameters(temperature, mass, k_b)
    velocity = np.asarray(velocity, dtype=float)
    if not np.all(np.isfinite(velocity)):
        raise ValueError("velocity values must be finite")
    variance = k_b * temperature / mass
    return np.exp(-(velocity**2) / (2.0 * variance)) / np.sqrt(2.0 * np.pi * variance)


def maxwell_boltzmann_speed_pdf(
    speed, temperature: float, mass: float = 1.0, dim: int = 3, k_b: float = 1.0
):
    r"""Probability density of particle speed in two or three dimensions.

    In 2D this is the Rayleigh distribution; in 3D it is the usual
    Maxwell speed distribution. The input speed must be non-negative.
    """
    temperature, mass, k_b = _validate_thermal_parameters(temperature, mass, k_b)
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    speed = np.asarray(speed, dtype=float)
    if not np.all(np.isfinite(speed)) or np.any(speed < 0):
        raise ValueError("speed values must be finite and non-negative")

    thermal_energy = k_b * temperature
    exponent = np.exp(-mass * speed**2 / (2.0 * thermal_energy))
    if dim == 2:
        return (mass / thermal_energy) * speed * exponent
    prefactor = np.sqrt(2.0 / np.pi) * (mass / thermal_energy) ** 1.5
    return prefactor * speed**2 * exponent
