"""Lennard-Jones potential with optional cutoff and energy shift."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult
from mdkit.system.neighbor_list import VerletNeighborList


class LennardJones(Potential):
    r"""U(r) = 4 eps [ (sigma/r)^12 - (sigma/r)^6 ].

    Parameters
    ----------
    epsilon, sigma : well depth and length scale.
    cutoff : interaction cutoff r_c (default 2.5 sigma). ``None`` disables truncation.
    shift : if True (default) the energy is shifted so that U(r_c) = 0,
        which makes the truncated energy continuous. Forces are not altered
        unless ``force_shift=True``.
    force_shift : if True, subtract the radial force at the cutoff and apply the
        matching linear energy correction. Both energy and force then approach
        zero continuously at the cutoff. Requires a finite cutoff and takes
        precedence over the energy-only ``shift`` option.
    neighbor_skin : if given, a private Verlet neighbor list is created and
        rebuilt only when a particle has moved more than ``neighbor_skin / 2``.
        Requires a finite ``cutoff`` and ``cutoff + neighbor_skin`` no larger than the unique-image radius.
    neighbor_list : optional :class:`~mdkit.system.neighbor_list.VerletNeighborList`
        A reusable list that can be shared with other finite-range pair
        potentials such as :class:`~mdkit.potentials.coulomb.Coulomb`. Its
        cutoff must be at least as large as this potential's cutoff.
    exclude_bonded : if True (default) pairs connected through the system's
        :class:`~mdkit.system.topology.Topology` are left out of the
        Lennard-Jones interaction, as is standard for bonded particles (the
        bond potential replaces it). Systems without bonds are unaffected. Pass
        ``False`` to keep the LJ interaction between bonded particles too
        (for instance in some bead-spring models).
    exclusion_depth : how many bonds apart two particles can be and still be
        excluded when ``exclude_bonded`` is True (1: bonded pairs only, 2: also
        1-3 pairs, ...). Default 1.

    Notes
    -----
    Pair distances use the minimum image convention. The cutoff must not
    exceed half the shortest nonzero lattice-vector length. Direct evaluation
    remains O(N^2), vectorized with NumPy. With a neighbor list, periodic cell
    lists build candidates and force evaluation visits only those pairs.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        sigma: float = 1.0,
        cutoff: float | None = 2.5,
        shift: bool = True,
        neighbor_skin: float | None = None,
        exclude_bonded: bool = True,
        exclusion_depth: int = 1,
        neighbor_list: VerletNeighborList | None = None,
        force_shift: bool = False,
        particle_epsilon=None,
        particle_sigma=None,
        mixing_rule: str = "lorentz-berthelot",
        one_four_scale: float | None = None,
        block_size: int = 256,
    ):
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        if mixing_rule not in ("lorentz-berthelot", "geometric"):
            raise ValueError("mixing_rule must be 'lorentz-berthelot' or 'geometric'")
        if (particle_epsilon is None) != (particle_sigma is None):
            raise ValueError("particle_epsilon and particle_sigma must be supplied together")
        self.particle_epsilon = None if particle_epsilon is None else np.asarray(particle_epsilon, dtype=float)
        self.particle_sigma = None if particle_sigma is None else np.asarray(particle_sigma, dtype=float)
        if self.particle_epsilon is not None:
            if (self.particle_epsilon.ndim != 1 or self.particle_sigma.ndim != 1
                    or self.particle_epsilon.shape != self.particle_sigma.shape
                    or np.any(~np.isfinite(self.particle_epsilon))
                    or np.any(~np.isfinite(self.particle_sigma))
                    or np.any(self.particle_epsilon <= 0) or np.any(self.particle_sigma <= 0)):
                raise ValueError("per-particle epsilon and sigma must be matching positive finite 1D arrays")
        self.mixing_rule = mixing_rule
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        self.cutoff = None if cutoff is None else float(cutoff)
        if self.cutoff is not None and (
            not np.isfinite(self.cutoff) or self.cutoff <= 0
        ):
            raise ValueError("cutoff must be finite and positive, or None")
        self.force_shift = bool(force_shift)
        if self.force_shift and self.cutoff is None:
            raise ValueError("force_shift requires a finite cutoff")
        self.shift = bool(shift) and self.cutoff is not None
        self._u_shift = (
            self.pair_energy(self.cutoff) if self.shift or self.force_shift else 0.0
        )
        self._f_shift = self.pair_force(self.cutoff) if self.force_shift else 0.0

        if neighbor_skin is not None and neighbor_list is not None:
            raise ValueError("pass neighbor_skin or neighbor_list, not both")
        if neighbor_skin is not None:
            if self.cutoff is None:
                raise ValueError("neighbor_skin requires a finite cutoff")
            neighbor_list = VerletNeighborList(self.cutoff, neighbor_skin)
        if neighbor_list is not None:
            if not isinstance(neighbor_list, VerletNeighborList):
                raise TypeError("neighbor_list must be a VerletNeighborList")
            if self.cutoff is None:
                raise ValueError("neighbor_list requires a finite Lennard-Jones cutoff")
            if self.cutoff > neighbor_list.cutoff:
                raise ValueError("Lennard-Jones cutoff cannot exceed neighbor-list cutoff")
        self.neighbor_list = neighbor_list
        self.neighbor_skin = None if neighbor_list is None else neighbor_list.skin
        if not isinstance(exclusion_depth, (int, np.integer)) or exclusion_depth < 1:
            raise ValueError("exclusion_depth must be a positive integer")
        self.exclude_bonded = bool(exclude_bonded)
        self.exclusion_depth = int(exclusion_depth)
        if one_four_scale is not None and (
            not np.isfinite(one_four_scale) or one_four_scale < 0
        ):
            raise ValueError("one_four_scale must be finite and non-negative")
        self.one_four_scale = None if one_four_scale is None else float(one_four_scale)
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.block_size = int(block_size)
        self._excl_cache = None
        self._one_four_cache = None

    # ----------------------------------------------------------- pair functions
    def pair_energy(self, r):
        """Unshifted pair energy U(r)."""
        sr6 = (self.sigma / np.asarray(r, dtype=float)) ** 6
        return 4.0 * self.epsilon * (sr6**2 - sr6)

    def pair_force(self, r):
        """Radial force F(r) = -dU/dr (positive = repulsive)."""
        r = np.asarray(r, dtype=float)
        sr6 = (self.sigma / r) ** 6
        return 24.0 * self.epsilon * (2.0 * sr6**2 - sr6) / r

    def _pair_parameters(self, n_particles, i, j):
        if self.particle_epsilon is None:
            return self.epsilon, self.sigma
        if self.particle_epsilon.shape != (n_particles,):
            raise ValueError("per-particle LJ parameters must match system.n_particles")
        eps_i, eps_j = self.particle_epsilon[i], self.particle_epsilon[j]
        sig_i, sig_j = self.particle_sigma[i], self.particle_sigma[j]
        epsilon = np.sqrt(eps_i * eps_j)
        sigma = 0.5 * (sig_i + sig_j) if self.mixing_rule == "lorentz-berthelot" else np.sqrt(sig_i * sig_j)
        return epsilon, sigma

    def _cutoff_shifts(self, epsilon, sigma):
        if self.cutoff is None:
            return 0.0, 0.0
        sr6 = (sigma / self.cutoff) ** 6
        u_shift = 4.0 * epsilon * (sr6**2 - sr6) if self.shift or self.force_shift else 0.0
        f_shift = 24.0 * epsilon * (2.0 * sr6**2 - sr6) / self.cutoff if self.force_shift else 0.0
        return u_shift, f_shift

    def _matrix_parameters(self, n_particles):
        if self.particle_epsilon is None:
            return self.epsilon, self.sigma
        if self.particle_epsilon.shape != (n_particles,):
            raise ValueError("per-particle LJ parameters must match system.n_particles")
        eps = np.sqrt(self.particle_epsilon[:, None] * self.particle_epsilon[None, :])
        if self.mixing_rule == "lorentz-berthelot":
            sig = 0.5 * (self.particle_sigma[:, None] + self.particle_sigma[None, :])
        else:
            sig = np.sqrt(self.particle_sigma[:, None] * self.particle_sigma[None, :])
        return eps, sig

    # -------------------------------------------------------------- exclusions
    def _topology_key(self, system):
        topo = system.topology if self.exclude_bonded else None
        if topo is None or topo.n_bonds == 0:
            return None
        depth = max(2, self.exclusion_depth) if self.one_four_scale is not None else self.exclusion_depth
        return (id(topo), topo.version, system.n_particles, depth)

    def _excluded_keys(self, system):
        """Sorted linear pair keys, avoiding an additional dense N x N mask."""
        key = self._topology_key(system)
        if key is None:
            return None
        if self._excl_cache is None or self._excl_cache[0] != key:
            n = system.n_particles
            depth = max(2, self.exclusion_depth) if self.one_four_scale is not None else self.exclusion_depth
            pairs = system.topology.excluded_pairs(depth)
            keys = pairs[:, 0] * n + pairs[:, 1]
            self._excl_cache = (key, keys)
        return self._excl_cache[1]

    def _one_four_keys(self, system):
        if not self.exclude_bonded or self.one_four_scale is None or system.topology is None:
            return None
        key = (id(system.topology), system.topology.version, system.n_particles)
        if self._one_four_cache is None or self._one_four_cache[0] != key:
            pairs = system.topology.one_four_pairs
            keys = pairs[:, 0] * system.n_particles + pairs[:, 1]
            self._one_four_cache = (key, np.sort(keys))
        return self._one_four_cache[1]

    def _pair_scale(self, system, i, j):
        scales = np.ones(i.size, dtype=float)
        keys = self._one_four_keys(system)
        if keys is not None and keys.size:
            pair_keys = i * system.n_particles + j
            locations = np.searchsorted(keys, pair_keys)
            valid = locations < keys.size
            selected = np.zeros(pair_keys.size, dtype=bool)
            selected[valid] = keys[locations[valid]] == pair_keys[valid]
            scales[selected] = self.one_four_scale
        return scales

    # ------------------------------------------------------------ neighbor list
    @property
    def n_rebuilds(self) -> int:
        """Number of builds performed by the attached neighbor list."""
        return 0 if self.neighbor_list is None else self.neighbor_list.n_rebuilds

    def _compute_with_list(self, system) -> PotentialResult:
        i, j = self.neighbor_list.get_pairs(system, required_cutoff=self.cutoff)
        pos = system.positions
        dr = system.minimum_image(pos[i] - pos[j])
        r2 = np.einsum("ij,ij->i", dr, dr)
        mask = r2 < self.cutoff**2
        excluded = self._excluded_keys(system)
        if excluded is not None and np.any(mask):
            pair_keys = i * system.n_particles + j
            locations = np.searchsorted(excluded, pair_keys)
            in_range = locations < excluded.size
            is_excluded = np.zeros(pair_keys.size, dtype=bool)
            is_excluded[in_range] = excluded[locations[in_range]] == pair_keys[in_range]
            mask &= ~is_excluded
        dr, r2 = dr[mask], r2[mask]
        i, j = i[mask], j[mask]
        if r2.size == 0:
            return PotentialResult(0.0, np.zeros_like(pos), 0.0)
        if np.any(r2 <= 0.0):
            raise ValueError("Lennard-Jones particles cannot occupy the same position")

        inv_r2 = 1.0 / r2
        epsilon, sigma = self._pair_parameters(system.n_particles, i, j)
        pair_scale = self._pair_scale(system, i, j)
        sr6 = (sigma**2 * inv_r2) ** 3
        coeff = 24.0 * epsilon * (2.0 * sr6**2 - sr6) * inv_r2
        u_shift, f_shift = self._cutoff_shifts(epsilon, sigma)
        if self.force_shift:
            coeff -= f_shift * np.sqrt(inv_r2)
        pair_force = (coeff * pair_scale)[:, None] * dr

        forces = np.zeros_like(pos)
        for d in range(system.dim):
            forces[:, d] = np.bincount(i, pair_force[:, d], system.n_particles) - np.bincount(
                j, pair_force[:, d], system.n_particles
            )
        pair_energy = (4.0 * epsilon * (sr6**2 - sr6) - u_shift) * pair_scale
        if self.force_shift:
            pair_energy += (np.sqrt(r2) - self.cutoff) * f_shift * pair_scale
        energy = float(np.sum(pair_energy))
        virial = float(np.sum(coeff * pair_scale * r2))
        return PotentialResult(energy, forces, virial)

    # ------------------------------------------------------------------ system
    def _compute_direct_blocked(self, system) -> PotentialResult:
        """Direct O(N^2) evaluation with O(block_size*N) temporary memory."""
        pos = system.positions
        n = system.n_particles
        forces = np.zeros_like(pos)
        total_energy = 0.0
        total_virial = 0.0
        excluded = self._excluded_keys(system)
        one_four = self._one_four_keys(system)
        for start in range(0, n - 1, self.block_size):
            stop = min(n - 1, start + self.block_size)
            rows = np.arange(start, stop, dtype=np.intp)
            cols = np.arange(n, dtype=np.intp)
            row_grid = np.broadcast_to(rows[:, None], (rows.size, n))
            col_grid = np.broadcast_to(cols[None, :], (rows.size, n))
            upper = col_grid > row_grid
            i, j = row_grid[upper], col_grid[upper]
            if i.size == 0:
                continue
            dr = system.minimum_image(pos[i] - pos[j])
            r2 = np.einsum("ij,ij->i", dr, dr)
            mask = r2 > 0.0
            if self.cutoff is not None:
                mask &= r2 < self.cutoff**2
            keys = i * n + j
            if excluded is not None and excluded.size and np.any(mask):
                loc = np.searchsorted(excluded, keys)
                valid = loc < excluded.size
                is_excluded = np.zeros(keys.size, dtype=bool)
                is_excluded[valid] = excluded[loc[valid]] == keys[valid]
                mask &= ~is_excluded
            if not np.any(mask):
                continue
            i, j, dr, r2, keys = i[mask], j[mask], dr[mask], r2[mask], keys[mask]
            if np.any(r2 <= 0.0):
                raise ValueError("Lennard-Jones particles cannot occupy the same position")
            inv_r2 = 1.0 / r2
            epsilon, sigma = self._pair_parameters(n, i, j)
            sr6 = (sigma**2 * inv_r2) ** 3
            coeff = 24.0 * epsilon * (2.0 * sr6**2 - sr6) * inv_r2
            u_shift, f_shift = self._cutoff_shifts(epsilon, sigma)
            if self.force_shift:
                coeff -= f_shift * np.sqrt(inv_r2)
            scale = np.ones(r2.size, dtype=float)
            if one_four is not None and one_four.size:
                loc = np.searchsorted(one_four, keys)
                valid = loc < one_four.size
                match = np.zeros(keys.size, dtype=bool)
                match[valid] = one_four[loc[valid]] == keys[valid]
                scale[match] = self.one_four_scale
            pair_force = (coeff * scale)[:, None] * dr
            np.add.at(forces, i, pair_force)
            np.add.at(forces, j, -pair_force)
            pair_energy = (4.0 * epsilon * (sr6**2 - sr6) - u_shift) * scale
            if self.force_shift:
                pair_energy += (np.sqrt(r2) - self.cutoff) * f_shift * scale
            total_energy += float(np.sum(pair_energy))
            total_virial += float(np.sum(coeff * scale * r2))
        return PotentialResult(total_energy, forces, total_virial)

    def compute(self, system) -> PotentialResult:
        if self.neighbor_list is not None:
            return self._compute_with_list(system)
        if self.cutoff is not None and self.cutoff > system.minimum_image_radius + 1e-12:
            raise ValueError(
                f"cutoff ({self.cutoff}) must be <= the unique-image radius "
                f"(box_size/2 for cubic cells; current value {system.minimum_image_radius:.6g})"
            )
        return self._compute_direct_blocked(system)

    # --------------------------------------------------------- tail corrections
    def tail_energy_per_particle(self, density: float, dim: int = 3) -> float:
        """Mean-field energy per particle from the interactions beyond the cutoff.

        Assumes ``g(r) = 1`` for ``r > r_c``. It corrects the *unshifted*
        truncated energy; the shifted energy differs from it by the constant
        ``-U(r_c)`` per pair inside the cutoff, which is not included here.
        Not applied automatically.
        """
        if self.cutoff is None:
            return 0.0
        if self.particle_epsilon is not None:
            raise ValueError("tail corrections are not implemented for per-particle LJ parameters")
        if self.force_shift:
            raise ValueError("tail corrections are not implemented for force-shifted LJ")
        sr = self.sigma / self.cutoff
        eps, sig = self.epsilon, self.sigma
        if dim == 3:
            return (8.0 / 3.0) * np.pi * density * eps * sig**3 * (sr**9 / 3.0 - sr**3)
        if dim == 2:
            return 4.0 * np.pi * density * eps * sig**2 * (sr**10 / 10.0 - sr**4 / 4.0)
        raise ValueError("dim must be 2 or 3")

    def tail_pressure(self, density: float, dim: int = 3) -> float:
        """Mean-field pressure contribution beyond the cutoff (``g(r) = 1``).

        Independent of the energy shift. Add it to the measured pressure to
        estimate the full Lennard-Jones value. Not applied automatically.
        """
        if self.cutoff is None:
            return 0.0
        if self.particle_epsilon is not None:
            raise ValueError("tail corrections are not implemented for per-particle LJ parameters")
        if self.force_shift:
            raise ValueError("tail corrections are not implemented for force-shifted LJ")
        sr = self.sigma / self.cutoff
        eps, sig = self.epsilon, self.sigma
        if dim == 3:
            return (16.0 / 3.0) * np.pi * density**2 * eps * sig**3 * (2.0 * sr**9 / 3.0 - sr**3)
        if dim == 2:
            return 12.0 * np.pi * density**2 * eps * sig**2 * (sr**10 / 5.0 - sr**4 / 4.0)
        raise ValueError("dim must be 2 or 3")

    def metadata(self) -> dict:
        return {
            "epsilon": self.epsilon,
            "sigma": self.sigma,
            "cutoff": self.cutoff,
            "shifted": self.shift,
            "force_shift": self.force_shift,
            "per_particle_parameters": self.particle_epsilon is not None,
            "particle_epsilon": (None if self.particle_epsilon is None else self.particle_epsilon.tolist()),
            "particle_sigma": (None if self.particle_sigma is None else self.particle_sigma.tolist()),
            "mixing_rule": self.mixing_rule,
            "neighbor_skin": self.neighbor_skin,
            "neighbor_list_cutoff": (
                None if self.neighbor_list is None else self.neighbor_list.cutoff
            ),
            "exclude_bonded": self.exclude_bonded,
            "exclusion_depth": self.exclusion_depth,
            "one_four_scale": self.one_four_scale,
            "direct_block_size": self.block_size,
        }
