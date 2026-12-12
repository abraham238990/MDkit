"""Physical state of a particle system, stored as NumPy arrays.

All quantities are in reduced Lennard-Jones units (epsilon = sigma = m = k_B = 1)
unless stated otherwise.
"""

from __future__ import annotations

import numpy as np

from mdkit.system.boundary import minimum_image, wrap_positions


class ParticleSystem:
    """Positions, velocities and masses of N particles in a periodic box.

    Parameters
    ----------
    positions : (N, dim) array
    velocities : (N, dim) array
    masses : (N,) array
    box_size : float
        Edge length L of the periodic cubic (3D) or square (2D) box.
    """

    def __init__(self, positions, velocities, masses, box_size: float):
        self.positions = np.array(positions, dtype=float)
        self.velocities = np.array(velocities, dtype=float)
        self.masses = np.array(masses, dtype=float)
        self.box_size = float(box_size)

        if self.positions.ndim != 2 or self.positions.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (N, 2) or (N, 3)")
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must have the same shape as positions")
        if self.masses.shape != (self.positions.shape[0],):
            raise ValueError("masses must have shape (N,)")
        if not np.all(np.isfinite(self.positions)) or not np.all(np.isfinite(self.velocities)):
            raise ValueError("positions and velocities must contain only finite values")
        if not np.all(np.isfinite(self.masses)) or np.any(self.masses <= 0):
            raise ValueError("masses must contain finite, positive values")
        if not np.isfinite(self.box_size) or self.box_size <= 0:
            raise ValueError("box_size must be finite and positive")

        self.positions = wrap_positions(self.positions, self.box_size)

    # ------------------------------------------------------------------ basics
    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    @property
    def dim(self) -> int:
        return self.positions.shape[1]

    @property
    def volume(self) -> float:
        return self.box_size**self.dim

    @property
    def density(self) -> float:
        return self.n_particles / self.volume

    @property
    def degrees_of_freedom(self) -> int:
        """dim*N minus dim constrained by total-momentum conservation."""
        return self.dim * self.n_particles - self.dim

    def copy(self) -> ParticleSystem:
        return ParticleSystem(
            self.positions.copy(), self.velocities.copy(), self.masses.copy(), self.box_size
        )

    def wrap(self) -> None:
        self.positions = wrap_positions(self.positions, self.box_size)

    def minimum_image(self, dr: np.ndarray) -> np.ndarray:
        return minimum_image(dr, self.box_size)

    def remove_com_velocity(self) -> None:
        """Subtract the center-of-mass velocity (zero total linear momentum)."""
        v_com = (self.masses[:, None] * self.velocities).sum(axis=0) / self.masses.sum()
        self.velocities -= v_com

    # --------------------------------------------------------------- factories
    @classmethod
    def lattice(
        cls,
        n_per_side: int,
        density: float,
        temperature: float,
        dim: int = 3,
        seed: int | None = None,
    ) -> ParticleSystem:
        """Simple-cubic (3D) or square (2D) lattice with Maxwell-Boltzmann velocities.

        N = n_per_side**dim particles at the requested reduced density and
        temperature. Velocities are drawn with a seeded generator, the total
        momentum is removed and the kinetic energy is rescaled so that the
        instantaneous temperature is exactly ``temperature``.
        """
        if dim not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        n = n_per_side**dim
        box = (n / density) ** (1.0 / dim)
        spacing = box / n_per_side

        axes = (np.arange(n_per_side) + 0.5) * spacing
        grid = np.meshgrid(*([axes] * dim), indexing="ij")
        positions = np.stack([g.ravel() for g in grid], axis=1)

        rng = np.random.default_rng(seed)
        masses = np.ones(n)
        velocities = rng.normal(0.0, np.sqrt(temperature), size=(n, dim))

        system = cls(positions, velocities, masses, box)
        system.remove_com_velocity()

        from mdkit.properties.energy import temperature as inst_temperature

        t_now = inst_temperature(system)
        if t_now > 0:
            system.velocities *= np.sqrt(temperature / t_now)
        return system
