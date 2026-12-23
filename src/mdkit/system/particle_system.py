"""Physical state of a particle system, stored as NumPy arrays.

All quantities are in reduced Lennard-Jones units (epsilon = sigma = m = k_B = 1)
unless stated otherwise.
"""

from __future__ import annotations

import numpy as np

from mdkit.system.boundary import (
    as_box_matrix,
    box_volume,
    face_heights,
    fractional_coordinates,
    minimum_image,
    minimum_image_radius,
    wrap_positions,
)
from mdkit.system.topology import Topology


class ParticleSystem:
    """Positions, velocities and masses of N particles in a periodic box.

    Parameters
    ----------
    positions : (N, dim) array
    velocities : (N, dim) array
    masses : (N,) array
    box_size : float, vector, or matrix
        Legacy cubic edge length, orthorhombic edge lengths, or a lattice
        matrix. The columns of a matrix are the periodic box vectors. The
        equivalent keyword ``box=`` may be used for clarity.
    topology : :class:`~mdkit.system.topology.Topology`, optional
        Bonded connectivity and parameters (bonds, angles, torsions and fixed
        distance constraints). ``None`` (default) means no bonded terms.
    charges : (N,) array, optional
        Particle charges. Defaults to zero for every particle.
    """

    def __init__(
        self, positions, velocities, masses, box_size=None, topology=None, charges=None,
        *, box=None, box_matrix=None,
    ):
        self.positions = np.array(positions, dtype=float)
        self.velocities = np.array(velocities, dtype=float)
        self.masses = np.array(masses, dtype=float)
        self.charges = (
            np.zeros(self.positions.shape[0], dtype=float)
            if charges is None
            else np.array(charges, dtype=float)
        )
        supplied_boxes = [value is not None for value in (box_size, box, box_matrix)]
        if sum(supplied_boxes) != 1:
            raise ValueError("supply exactly one of box_size, box, or box_matrix")
        selected_box = box if box is not None else box_matrix if box_matrix is not None else box_size

        if self.positions.ndim != 2 or self.positions.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (N, 2) or (N, 3)")
        if self.positions.shape[0] < 1:
            raise ValueError("a particle system must contain at least one particle")
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must have the same shape as positions")
        if self.masses.shape != (self.positions.shape[0],):
            raise ValueError("masses must have shape (N,)")
        if self.charges.shape != (self.positions.shape[0],):
            raise ValueError("charges must have shape (N,)")
        if not np.all(np.isfinite(self.positions)) or not np.all(np.isfinite(self.velocities)):
            raise ValueError("positions and velocities must contain only finite values")
        if not np.all(np.isfinite(self.masses)) or np.any(self.masses <= 0):
            raise ValueError("masses must contain finite, positive values")
        if not np.all(np.isfinite(self.charges)):
            raise ValueError("charges must contain only finite values")
        self._box_matrix = as_box_matrix(selected_box, self.positions.shape[1])
        self._minimum_image_radius = minimum_image_radius(self._box_matrix)
        self.positions = wrap_positions(self.positions, self._box_matrix)
        self._topology = None
        self.topology = topology

    # ---------------------------------------------------------------- topology
    @property
    def topology(self):
        """Bond connectivity (:class:`~mdkit.system.topology.Topology`) or ``None``."""
        return self._topology

    @topology.setter
    def topology(self, topology) -> None:
        if topology is not None and not isinstance(topology, Topology):
            raise TypeError("topology must be a Topology instance or None")
        if topology is not None and topology.max_index >= self.positions.shape[0]:
            raise ValueError(
                f"topology refers to particle {topology.max_index}, but the system has only "
                f"{self.positions.shape[0]} particles"
            )
        self._topology = topology

    # ------------------------------------------------------------------ basics
    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    @property
    def dim(self) -> int:
        return self.positions.shape[1]

    @property
    def box_matrix(self) -> np.ndarray:
        """Periodic lattice matrix; its columns are the box vectors."""
        return self._box_matrix.copy()

    @box_matrix.setter
    def box_matrix(self, value) -> None:
        self.set_box(value)

    @property
    def box(self) -> np.ndarray:
        """Alias for :attr:`box_matrix`. The returned array is a copy."""
        return self.box_matrix

    @box.setter
    def box(self, value) -> None:
        self.set_box(value)

    @property
    def box_size(self):
        """Compatibility view of the cell.

        A scalar is returned for the original cubic/square case. For other
        cells, the lattice matrix is returned; use ``box_matrix`` explicitly
        in new code.
        """
        if np.allclose(self._box_matrix, np.eye(self.dim) * self._box_matrix[0, 0]):
            return float(self._box_matrix[0, 0])
        return self._box_matrix.copy()

    @box_size.setter
    def box_size(self, value) -> None:
        self.set_box(value)

    @property
    def box_lengths(self) -> np.ndarray:
        """Lengths of the lattice vectors (not the perpendicular face heights)."""
        return np.linalg.norm(self._box_matrix, axis=0)

    @property
    def cell_heights(self) -> np.ndarray:
        """Perpendicular distances between opposite faces of the cell."""
        return face_heights(self._box_matrix)

    @property
    def minimum_image_radius(self) -> float:
        """Largest spherical cutoff with a unique nearest periodic image."""
        return self._minimum_image_radius

    @property
    def is_orthorhombic(self) -> bool:
        gram = self._box_matrix.T @ self._box_matrix
        return bool(np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-12, atol=1e-14))

    def set_box(self, value, *, wrap: bool = True) -> None:
        """Replace the cell, optionally wrapping current positions into it."""
        matrix = as_box_matrix(value, self.dim)
        radius = minimum_image_radius(matrix)
        self._box_matrix = matrix
        self._minimum_image_radius = radius
        if wrap:
            self.positions = wrap_positions(self.positions, self._box_matrix)

    def fractional_positions(self) -> np.ndarray:
        """Return the current positions in fractional cell coordinates."""
        return fractional_coordinates(self.positions, self._box_matrix)

    @property
    def volume(self) -> float:
        return box_volume(self._box_matrix)

    @property
    def density(self) -> float:
        return self.n_particles / self.volume

    @property
    def degrees_of_freedom(self) -> int:
        """dim*N minus dim constrained by total-momentum conservation."""
        return self.dim * self.n_particles - self.dim

    def copy(self) -> ParticleSystem:
        return ParticleSystem(
            self.positions.copy(),
            self.velocities.copy(),
            self.masses.copy(),
            self._box_matrix.copy(),
            topology=None if self._topology is None else self._topology.copy(),
            charges=self.charges.copy(),
        )

    def wrap(self) -> None:
        self.positions = wrap_positions(self.positions, self._box_matrix)

    def minimum_image(self, dr: np.ndarray) -> np.ndarray:
        return minimum_image(dr, self._box_matrix)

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
        charges=None,
    ) -> ParticleSystem:
        """Simple-cubic (3D) or square (2D) lattice with Maxwell-Boltzmann velocities.

        N = n_per_side**dim particles at the requested reduced density and
        temperature. Velocities are drawn with a seeded generator, the total
        momentum is removed and the kinetic energy is rescaled so that the
        instantaneous temperature is exactly ``temperature``.
        """
        if dim not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        if not isinstance(n_per_side, (int, np.integer)) or n_per_side < 1:
            raise ValueError("n_per_side must be a positive integer")
        if not np.isfinite(density) or density <= 0:
            raise ValueError("density must be finite and positive")
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        n = n_per_side**dim
        box = (n / density) ** (1.0 / dim)
        spacing = box / n_per_side

        axes = (np.arange(n_per_side) + 0.5) * spacing
        grid = np.meshgrid(*([axes] * dim), indexing="ij")
        positions = np.stack([g.ravel() for g in grid], axis=1)

        rng = np.random.default_rng(seed)
        masses = np.ones(n)
        velocities = rng.normal(0.0, np.sqrt(temperature), size=(n, dim))

        system = cls(positions, velocities, masses, box, charges=charges)
        system.remove_com_velocity()

        from mdkit.properties.energy import temperature as inst_temperature

        t_now = inst_temperature(system)
        if t_now > 0:
            system.velocities *= np.sqrt(temperature / t_now)
        return system

    @classmethod
    def chains(
        cls,
        n_per_side: int,
        chain_length: int,
        density: float,
        temperature: float,
        k: float | None = None,
        r0: float | None = None,
        dim: int = 3,
        seed: int | None = None,
        charges=None,
    ) -> ParticleSystem:
        """Linear chains (bead-spring polymers) laid out on a lattice.

        The ``n_per_side**dim`` lattice sites are visited along a serpentine
        path in which consecutive sites are nearest neighbours; the path is cut
        into chains of ``chain_length`` beads and consecutive beads are bonded.
        The initial bond length is therefore the lattice spacing
        ``(1/density)**(1/dim)``. Velocities are drawn as in :meth:`lattice`.

        ``k`` and ``r0`` are stored on every bond (``None`` leaves them to the
        potential's defaults). Optional ``charges`` supplies one charge per
        bead. ``n_per_side**dim`` must be divisible by ``chain_length``.
        """
        from mdkit.system.topology import Topology

        system = cls.lattice(
            n_per_side, density, temperature, dim=dim, seed=seed, charges=charges
        )
        n = system.n_particles
        if not isinstance(chain_length, (int, np.integer)) or chain_length < 2:
            raise ValueError("chain_length must be an integer >= 2")
        if n % chain_length:
            raise ValueError(f"chain_length must divide N = {n}")

        spacing = system.box_size / n_per_side
        sites = []
        forward = True
        outer = range(n_per_side) if dim == 3 else [0]
        for z in outer:
            rows = range(n_per_side) if z % 2 == 0 else range(n_per_side - 1, -1, -1)
            for y in rows:
                cols = range(n_per_side) if forward else range(n_per_side - 1, -1, -1)
                for x in cols:
                    sites.append((x, y, z)[:dim] if dim == 3 else (x, y))
                forward = not forward
        system.positions = (np.array(sites, dtype=float) + 0.5) * spacing
        system.topology = Topology.chain(chain_length, n_chains=n // chain_length, k=k, r0=r0)
        return system
