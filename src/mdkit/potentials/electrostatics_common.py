"""Shared validation and macroscopic corrections for periodic electrostatics."""

from __future__ import annotations

import numpy as np


def normalize_surface_dielectric(value: float | str) -> float:
    """Return the external dielectric constant used by spherical Ewald sums.

    ``"tin-foil"`` (or ``"conducting"``) disables the dipole surface term.
    ``"vacuum"`` selects epsilon=1. A positive finite number selects that
    external dielectric constant. Positive infinity is equivalent to tin foil.
    """
    if isinstance(value, str):
        normalized = value.strip().lower().replace("_", "-")
        if normalized in {"tin-foil", "conducting", "conductor", "infinite"}:
            return float("inf")
        if normalized == "vacuum":
            return 1.0
        raise ValueError(
            "surface_dielectric must be 'tin-foil', 'vacuum', or a positive number"
        )
    dielectric = float(value)
    if np.isnan(dielectric) or dielectric <= 0.0:
        raise ValueError("surface_dielectric must be positive")
    return dielectric


def validate_charges(charges: np.ndarray, n_particles: int, neutralizing_background: bool):
    """Validate charges and return total charge and a scale-aware neutrality flag."""
    q = np.asarray(charges, dtype=float)
    if q.shape != (n_particles,) or not np.all(np.isfinite(q)):
        raise ValueError("system.charges must contain one finite value per particle")
    total_charge = float(np.sum(q))
    charge_scale = max(1.0, float(np.sum(np.abs(q))))
    neutral = abs(total_charge) <= 1e-10 * charge_scale
    if not neutral and not neutralizing_background:
        raise ValueError(
            "periodic Ewald methods require a neutral cell; set "
            "neutralizing_background=True to add a uniform neutralizing background"
        )
    return q, total_charge, neutral


def macroscopic_corrections(
    system,
    charges: np.ndarray,
    *,
    coulomb_constant: float,
    alpha: float,
    neutralizing_background: bool,
    surface_dielectric: float,
):
    """Return (energy, forces, virial) for background and spherical surface terms.

    The neutralizing background is the standard uniform jellium term
    ``-pi*k_e*Q**2/(2*alpha**2*V)``. The finite-dielectric surface term is the
    spherical-boundary dipole correction
    ``2*pi*k_e*|M|**2/((2*epsilon+1)*V)``.
    """
    q = np.asarray(charges, dtype=float)
    forces = np.zeros_like(system.positions)
    volume = float(system.volume)
    energy = 0.0
    virial = 0.0

    total_charge = float(np.sum(q))
    if neutralizing_background and total_charge != 0.0:
        background_energy = (
            -np.pi
            * coulomb_constant
            * total_charge**2
            / (2.0 * alpha**2 * volume)
        )
        energy += background_energy
        # U_bg is proportional to V^-1, so -dU/dln(scale) = 3 U.
        virial += 3.0 * background_energy

    if np.isfinite(surface_dielectric):
        scale = max(1.0, float(np.sum(np.abs(q))))
        if abs(total_charge) > 1e-10 * scale:
            raise ValueError(
                "a finite surface_dielectric requires a neutral cell because "
                "the dipole moment of a charged cell depends on the origin"
            )
        dipole = np.sum(q[:, None] * system.positions, axis=0)
        coefficient = (
            2.0
            * np.pi
            * coulomb_constant
            / ((2.0 * surface_dielectric + 1.0) * volume)
        )
        surface_energy = coefficient * float(np.dot(dipole, dipole))
        energy += surface_energy
        forces -= (2.0 * coefficient) * q[:, None] * dipole[None, :]
        # For a uniformly scaled cell and coordinates, U_surface scales as L^-1.
        virial += surface_energy

    return float(energy), forces, float(virial)


def correction_metadata(neutralizing_background: bool, surface_dielectric: float) -> dict:
    if np.isfinite(surface_dielectric):
        dielectric_value: float | str = float(surface_dielectric)
        surface_name = "spherical dipole correction"
    else:
        dielectric_value = "tin-foil"
        surface_name = "conducting (tin-foil), zero surface term"
    return {
        "neutralizing_background": bool(neutralizing_background),
        "surface_dielectric": dielectric_value,
        "surface_correction": surface_name,
    }
