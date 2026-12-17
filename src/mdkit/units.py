"""Explicit dimensional conversion between MDkit units and SI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOLTZMANN_CONSTANT = 1.380649e-23  # J K^-1, exact SI value
ELEMENTARY_CHARGE = 1.602176634e-19  # C, exact SI value
BOHR_RADIUS = 5.29177210903e-11  # m
HARTREE_ENERGY = 4.3597447222071e-18  # J
ELECTRON_MASS = 9.1093837139e-31  # kg


@dataclass(frozen=True)
class UnitSystem:
    """Base-unit scales expressed as SI values per one simulation unit.

    Derived time, force, pressure and temperature scales follow dimensional
    analysis. This object converts numerical values; it does not silently
    change the units used internally by a running MDkit simulation.
    """

    length_m: float = 1.0
    energy_j: float = 1.0
    mass_kg: float = 1.0
    charge_c: float = 1.0
    temperature_k: float = 1.0

    def __post_init__(self):
        for name in ("length_m", "energy_j", "mass_kg", "charge_c", "temperature_k"):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite positive number") from exc
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)

    @classmethod
    def lennard_jones(cls, epsilon_j: float, sigma_m: float, mass_kg: float,
                      charge_c: float = ELEMENTARY_CHARGE):
        """Create an LJ reduced-unit system from epsilon, sigma and particle mass."""
        return cls(length_m=sigma_m, energy_j=epsilon_j, mass_kg=mass_kg,
                   charge_c=charge_c, temperature_k=epsilon_j / BOLTZMANN_CONSTANT)

    @classmethod
    def atomic_units(cls):
        """Create the conventional atomic unit system (Bohr, Hartree, electron mass)."""
        return cls(length_m=BOHR_RADIUS, energy_j=HARTREE_ENERGY,
                   mass_kg=ELECTRON_MASS, charge_c=ELEMENTARY_CHARGE,
                   temperature_k=HARTREE_ENERGY / BOLTZMANN_CONSTANT)

    @property
    def time_s(self):
        return float(np.sqrt(self.mass_kg * self.length_m**2 / self.energy_j))

    @property
    def force_n(self):
        return self.energy_j / self.length_m

    @property
    def pressure_pa(self):
        return self.energy_j / self.length_m**3

    @property
    def velocity_m_s(self):
        return self.length_m / self.time_s

    @property
    def acceleration_m_s2(self):
        return self.length_m / self.time_s**2

    @property
    def density_kg_m3(self):
        return self.mass_kg / self.length_m**3

    def scale_to_si(self, quantity: str) -> float:
        scales = {
            "length": self.length_m,
            "area": self.length_m**2,
            "volume": self.length_m**3,
            "mass": self.mass_kg,
            "charge": self.charge_c,
            "energy": self.energy_j,
            "time": self.time_s,
            "frequency": 1.0 / self.time_s,
            "velocity": self.velocity_m_s,
            "acceleration": self.acceleration_m_s2,
            "force": self.force_n,
            "pressure": self.pressure_pa,
            "temperature": self.temperature_k,
            "density": self.density_kg_m3,
        }
        try:
            return float(scales[quantity.lower()])
        except KeyError as exc:
            raise ValueError(f"unsupported physical quantity: {quantity}") from exc

    def to_si(self, value, quantity: str):
        """Convert a scalar or array from this unit system to SI."""
        return np.asarray(value) * self.scale_to_si(quantity)

    def from_si(self, value, quantity: str):
        """Convert a scalar or array from SI to this unit system."""
        return np.asarray(value) / self.scale_to_si(quantity)
