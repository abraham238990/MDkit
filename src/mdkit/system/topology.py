"""Connectivity and bonded parameters for a particle system.

A :class:`Topology` stores bonds, angles, proper dihedrals and improper
torsions together with per-term parameters. The functional forms live in
potential classes, so new bonded interactions can be added without changing
the integrators or simulation engine.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class Topology:
    """Bonded terms between particles, with per-term parameters.

    Bonds are undirected and stored with ``i < j``. Bonds, angles, proper
    dihedrals and impropers can carry their own force-field parameters; ``None``
    means that the corresponding potential default should be used (stored
    internally as NaN).

    The ``version`` counter increases whenever any bonded term changes, so
    potentials can invalidate cached data such as topological exclusions.
    """

    def __init__(self):
        self._pairs: list[tuple[int, int]] = []
        self._k: list[float] = []
        self._r0: list[float] = []
        self._morse_depth: list[float] = []
        self._morse_alpha: list[float] = []
        self._index: dict[tuple[int, int], int] = {}

        self._angles: list[tuple[int, int, int]] = []
        self._angle_k: list[float] = []
        self._angle_theta0: list[float] = []
        self._angle_ub_k: list[float] = []
        self._angle_ub_r0: list[float] = []
        self._angle_index: set[tuple[int, int, int]] = set()

        self._dihedrals: list[tuple[int, int, int, int]] = []
        self._dihedral_k: list[float] = []
        self._dihedral_multiplicity: list[int] = []
        self._dihedral_phase: list[float] = []
        self._dihedral_index: set[tuple[int, int, int, int]] = set()

        self._impropers: list[tuple[int, int, int, int]] = []
        self._improper_k: list[float] = []
        self._improper_phi0: list[float] = []
        self._improper_index: set[tuple[int, int, int, int]] = set()

        self._rb_dihedrals: list[tuple[int, int, int, int]] = []
        self._rb_coefficients: list[tuple[float, ...]] = []
        self._rb_index: set[tuple[int, int, int, int]] = set()

        self._constraints: list[tuple[int, int]] = []
        self._constraint_lengths: list[float] = []
        self._constraint_index: set[tuple[int, int]] = set()
        self.version = 0
        self._cache: dict = {}

    # ------------------------------------------------------------------ editing
    @staticmethod
    def _check_parameter(name, value):
        if value is None:
            return float("nan")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name == "k" and value < 0:
            raise ValueError("k must be non-negative")
        if name == "r0" and value < 0:
            raise ValueError("r0 must be non-negative")
        return value

    def add_bond(
        self, i: int, j: int, k: float | None = None, r0: float | None = None,
        morse_depth: float | None = None, morse_alpha: float | None = None,
    ) -> int:
        """Add a bond; optional Morse parameters are stored per bond."""
        for idx in (i, j):
            if not isinstance(idx, (int, np.integer)) or idx < 0:
                raise ValueError("particle indices must be non-negative integers")
        i, j = int(i), int(j)
        if i == j:
            raise ValueError("a particle cannot be bonded to itself")
        key = (min(i, j), max(i, j))
        if key in self._index:
            raise ValueError(f"bond {key} already exists")
        k = self._check_parameter("k", k)
        r0 = self._check_parameter("r0", r0)
        morse_depth = self._check_parameter("morse_depth", morse_depth)
        morse_alpha = self._check_parameter("morse_alpha", morse_alpha)
        if np.isfinite(morse_depth) and morse_depth <= 0:
            raise ValueError("morse_depth must be positive")
        if np.isfinite(morse_alpha) and morse_alpha <= 0:
            raise ValueError("morse_alpha must be positive")

        self._index[key] = len(self._pairs)
        self._pairs.append(key)
        self._k.append(k)
        self._r0.append(r0)
        self._morse_depth.append(morse_depth)
        self._morse_alpha.append(morse_alpha)
        self._touch()
        return len(self._pairs) - 1

    def add_bonds(self, pairs, k: float | None = None, r0: float | None = None) -> None:
        """Add several bonds that share the same parameters."""
        for i, j in pairs:
            self.add_bond(i, j, k=k, r0=r0)

    @staticmethod
    def _check_indices(indices):
        if any(not isinstance(i, (int, np.integer)) or i < 0 for i in indices):
            raise ValueError("particle indices must be non-negative integers")
        values = tuple(int(i) for i in indices)
        if len(set(values)) != len(values):
            raise ValueError("a bonded term must reference distinct particles")
        return values

    @staticmethod
    def _check_nonnegative(name, value, allow_none=False):
        if value is None and allow_none:
            return float("nan")
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return value

    def add_angle(
        self, i: int, j: int, k: int, force_constant=None, theta0=None,
        ub_force_constant=None, ub_distance=None,
    ) -> int:
        """Add angle ``i-j-k``; angles are in radians.

        Optional Urey--Bradley parameters describe the 1--3 distance term.
        They may be supplied here or as defaults to :class:`UreyBradley`.
        """
        i, j, k = self._check_indices((i, j, k))
        key = (min(i, k), j, max(i, k))
        if key in self._angle_index:
            raise ValueError(f"angle {key} already exists")
        fc = self._check_nonnegative("angle force_constant", force_constant, True)
        target = self._check_nonnegative("theta0", theta0, True)
        ub_k = self._check_nonnegative("ub_force_constant", ub_force_constant, True)
        ub_r0 = self._check_nonnegative("ub_distance", ub_distance, True)
        if np.isfinite(target) and target > np.pi:
            raise ValueError("theta0 must be between 0 and pi radians")
        if np.isfinite(ub_r0) and ub_r0 <= 0:
            raise ValueError("ub_distance must be positive")
        self._angle_index.add(key)
        self._angles.append((i, j, k))
        self._angle_k.append(fc)
        self._angle_theta0.append(target)
        self._angle_ub_k.append(ub_k)
        self._angle_ub_r0.append(ub_r0)
        self._touch()
        return len(self._angles) - 1

    def add_dihedral(
        self, i: int, j: int, k: int, l: int, force_constant=None,
        multiplicity: int = 1, phase: float = 0.0,
    ) -> int:
        """Add periodic proper torsion ``i-j-k-l`` (phase in radians)."""
        values = self._check_indices((i, j, k, l))
        i, j, k, l = values
        key = min(values, values[::-1])
        if key in self._dihedral_index:
            raise ValueError(f"dihedral {key} already exists")
        fc = self._check_nonnegative("dihedral force_constant", force_constant, True)
        if not isinstance(multiplicity, (int, np.integer)) or multiplicity < 1:
            raise ValueError("multiplicity must be a positive integer")
        phase = float(phase)
        if not np.isfinite(phase):
            raise ValueError("phase must be finite")
        self._dihedral_index.add(key)
        self._dihedrals.append(values)
        self._dihedral_k.append(fc)
        self._dihedral_multiplicity.append(int(multiplicity))
        self._dihedral_phase.append(phase)
        self._touch()
        return len(self._dihedrals) - 1

    def add_improper(self, i: int, j: int, k: int, l: int, force_constant=None, phi0=0.0) -> int:
        """Add harmonic improper torsion; ``phi0`` is in radians."""
        values = self._check_indices((i, j, k, l))
        key = min(values, values[::-1])
        if key in self._improper_index:
            raise ValueError(f"improper {key} already exists")
        fc = self._check_nonnegative("improper force_constant", force_constant, True)
        phi0 = float(phi0)
        if not np.isfinite(phi0):
            raise ValueError("phi0 must be finite")
        self._improper_index.add(key)
        self._impropers.append(values)
        self._improper_k.append(fc)
        self._improper_phi0.append(phi0)
        self._touch()
        return len(self._impropers) - 1

    def add_rb_dihedral(self, i: int, j: int, k: int, l: int, coefficients) -> int:
        """Add a Ryckaert--Bellemans torsion with six coefficients ``C0..C5``.

        The convention used by MDkit is ``U(phi) = sum(C_n*cos(phi-pi)**n)``.
        Coefficients use the simulation energy unit and ``phi`` is in radians.
        """
        values = self._check_indices((i, j, k, l))
        coeff = np.asarray(coefficients, dtype=float)
        if coeff.shape != (6,) or not np.all(np.isfinite(coeff)):
            raise ValueError("Ryckaert-Bellemans coefficients must be six finite values")
        key = min(values, values[::-1])
        if key in self._rb_index:
            raise ValueError(f"Ryckaert-Bellemans dihedral {key} already exists")
        self._rb_index.add(key)
        self._rb_dihedrals.append(values)
        self._rb_coefficients.append(tuple(float(x) for x in coeff))
        self._touch()
        return len(self._rb_dihedrals) - 1

    def add_constraint(self, i: int, j: int, length: float) -> int:
        """Constrain the distance between particles ``i`` and ``j``."""
        i, j = self._check_indices((i, j))
        distance = float(length)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("constraint length must be finite and positive")
        key = (min(i, j), max(i, j))
        if key in self._constraint_index:
            raise ValueError(f"constraint {key} already exists")
        self._constraint_index.add(key)
        self._constraints.append(key)
        self._constraint_lengths.append(distance)
        self._touch()
        return len(self._constraints) - 1

    def add_rigid_molecule(self, indices, system) -> list[int]:
        """Add an independent set of pair-distance constraints for a rigid molecule.

        ``system`` supplies coordinates and periodic-boundary handling. The
        current implementation supports non-collinear rigid groups in 2D/3D.
        For 3D groups it stores 3N-6 independent distances; for 2D groups it
        stores 2N-3. A two-particle group has one distance constraint.
        """
        values = self._check_indices(tuple(indices))
        if len(values) < 2:
            raise ValueError("a rigid molecule needs at least two particles")
        if max(values) >= system.n_particles:
            raise ValueError("rigid molecule indices exceed the system size")
        if system.dim not in (2, 3):
            raise ValueError("rigid molecules require 2D or 3D coordinates")
        origin = system.positions[values[0]].copy()
        local = np.array([
            system.minimum_image(system.positions[index] - origin) for index in values
        ])
        if len(values) >= 3:
            area_vector = np.cross(local[1], local[2]) if system.dim == 3 else None
            if system.dim == 3 and np.linalg.norm(area_vector) <= 1e-10:
                raise ValueError("the first three rigid-molecule particles must be non-collinear")
            if system.dim == 2:
                area = abs(float(local[1, 0] * local[2, 1] - local[1, 1] * local[2, 0]))
                if area <= 1e-10:
                    raise ValueError("the first three rigid-molecule particles must be non-collinear")
        pairs = [(0, 1)]
        if len(values) >= 3:
            pairs.extend([(0, 2), (1, 2)])
            for m in range(3, len(values)):
                if system.dim == 2:
                    pairs.extend([(0, m), (1, m)])
                else:
                    pairs.extend([(0, m), (1, m), (2, m)])
        created = []
        for a, b in pairs:
            created.append(self.add_constraint(
                values[a], values[b], float(np.linalg.norm(local[a] - local[b]))
            ))
        return created

    def _touch(self) -> None:
        self.version += 1
        self._cache = {}

    # -------------------------------------------------------------- inspection
    @property
    def n_bonds(self) -> int:
        return len(self._pairs)

    def __len__(self) -> int:
        return self.n_bonds

    @property
    def max_index(self) -> int:
        """Largest particle index referenced by any bonded term, or -1 if empty."""
        groups = (self._pairs, self._angles, self._dihedrals, self._impropers,
                  self._rb_dihedrals, self._constraints)
        values = [index for group in groups for term in group for index in term]
        return max(values, default=-1)

    def _array(self, name):
        if name not in self._cache:
            if name == "pairs":
                arr = np.array(self._pairs, dtype=np.intp).reshape(-1, 2)
            elif name == "k":
                arr = np.array(self._k, dtype=float)
            elif name == "r0":
                arr = np.array(self._r0, dtype=float)
            elif name == "morse_depth":
                arr = np.array(self._morse_depth, dtype=float)
            elif name == "morse_alpha":
                arr = np.array(self._morse_alpha, dtype=float)
            elif name == "angles":
                arr = np.array(self._angles, dtype=np.intp).reshape(-1, 3)
            elif name == "angle_k":
                arr = np.array(self._angle_k, dtype=float)
            elif name == "angle_theta0":
                arr = np.array(self._angle_theta0, dtype=float)
            elif name == "angle_ub_k":
                arr = np.array(self._angle_ub_k, dtype=float)
            elif name == "angle_ub_r0":
                arr = np.array(self._angle_ub_r0, dtype=float)
            elif name == "dihedrals":
                arr = np.array(self._dihedrals, dtype=np.intp).reshape(-1, 4)
            elif name == "dihedral_k":
                arr = np.array(self._dihedral_k, dtype=float)
            elif name == "dihedral_multiplicity":
                arr = np.array(self._dihedral_multiplicity, dtype=np.intp)
            elif name == "dihedral_phase":
                arr = np.array(self._dihedral_phase, dtype=float)
            elif name == "impropers":
                arr = np.array(self._impropers, dtype=np.intp).reshape(-1, 4)
            elif name == "improper_k":
                arr = np.array(self._improper_k, dtype=float)
            elif name == "improper_phi0":
                arr = np.array(self._improper_phi0, dtype=float)
            elif name == "rb_dihedrals":
                arr = np.array(self._rb_dihedrals, dtype=np.intp).reshape(-1, 4)
            elif name == "rb_coefficients":
                arr = np.array(self._rb_coefficients, dtype=float).reshape(-1, 6)
            elif name == "constraints":
                arr = np.array(self._constraints, dtype=np.intp).reshape(-1, 2)
            else:
                arr = np.array(self._constraint_lengths, dtype=float)
            arr.setflags(write=False)
            self._cache[name] = arr
        return self._cache[name]

    @property
    def pairs(self) -> np.ndarray:
        """(M, 2) array of bonded particle indices, ``i < j`` (read-only)."""
        return self._array("pairs")

    @property
    def k(self) -> np.ndarray:
        """(M,) force constants; NaN where the potential default applies."""
        return self._array("k")

    @property
    def r0(self) -> np.ndarray:
        """(M,) rest lengths; NaN where the potential default applies."""
        return self._array("r0")

    @property
    def morse_depth(self):
        return self._array("morse_depth")

    @property
    def morse_alpha(self):
        return self._array("morse_alpha")

    @property
    def n_angles(self):
        return len(self._angles)

    @property
    def angles(self):
        return self._array("angles")

    @property
    def angle_k(self):
        return self._array("angle_k")

    @property
    def angle_theta0(self):
        return self._array("angle_theta0")

    @property
    def angle_ub_k(self):
        return self._array("angle_ub_k")

    @property
    def angle_ub_r0(self):
        return self._array("angle_ub_r0")

    @property
    def n_dihedrals(self):
        return len(self._dihedrals)

    @property
    def dihedrals(self):
        return self._array("dihedrals")

    @property
    def dihedral_k(self):
        return self._array("dihedral_k")

    @property
    def dihedral_multiplicity(self):
        return self._array("dihedral_multiplicity")

    @property
    def dihedral_phase(self):
        return self._array("dihedral_phase")

    @property
    def n_impropers(self):
        return len(self._impropers)

    @property
    def impropers(self):
        return self._array("impropers")

    @property
    def improper_k(self):
        return self._array("improper_k")

    @property
    def improper_phi0(self):
        return self._array("improper_phi0")

    @property
    def n_rb_dihedrals(self):
        return len(self._rb_dihedrals)

    @property
    def rb_dihedrals(self):
        return self._array("rb_dihedrals")

    @property
    def rb_coefficients(self):
        return self._array("rb_coefficients")

    @property
    def n_constraints(self):
        return len(self._constraints)

    @property
    def constraints(self):
        return self._array("constraints")

    @property
    def constraint_lengths(self):
        return self._array("constraint_lengths")

    def has_bond(self, i: int, j: int) -> bool:
        return (min(i, j), max(i, j)) in self._index

    def __repr__(self) -> str:
        return (f"Topology(n_bonds={self.n_bonds}, n_angles={self.n_angles}, "
                f"n_dihedrals={self.n_dihedrals}, n_impropers={self.n_impropers}, "
                f"n_rb_dihedrals={self.n_rb_dihedrals}, n_constraints={self.n_constraints})")

    # ------------------------------------------------------------------ graph
    def _adjacency(self) -> dict[int, list[int]]:
        if "adjacency" not in self._cache:
            adj: dict[int, list[int]] = {}
            for i, j in self._pairs:
                adj.setdefault(i, []).append(j)
                adj.setdefault(j, []).append(i)
            self._cache["adjacency"] = adj
        return self._cache["adjacency"]

    def degree(self, n_particles: int) -> np.ndarray:
        """Number of bonds of each particle."""
        deg = np.zeros(n_particles, dtype=int)
        if self.n_bonds:
            if self.max_index >= n_particles:
                raise ValueError("topology refers to particles beyond n_particles")
            np.add.at(deg, self.pairs.ravel(), 1)
        return deg

    def excluded_pairs(self, depth: int = 1) -> np.ndarray:
        """Pairs separated by at most ``depth`` bonds (1: bonded, 2: also 1-3, ...).

        Returns an (P, 2) array with ``i < j``. These are the pairs normally
        left out of non-bonded interactions.
        """
        if not isinstance(depth, (int, np.integer)) or depth < 1:
            raise ValueError("depth must be a positive integer")
        key = ("excluded", int(depth))
        if key not in self._cache:
            adj = self._adjacency()
            found = set()
            for start in adj:
                seen = {start}
                frontier = [start]
                for _ in range(depth):
                    nxt = []
                    for a in frontier:
                        for b in adj[a]:
                            if b not in seen:
                                seen.add(b)
                                nxt.append(b)
                    frontier = nxt
                for other in seen - {start}:
                    found.add((min(start, other), max(start, other)))
            arr = np.array(sorted(found), dtype=np.intp).reshape(-1, 2)
            arr.setflags(write=False)
            self._cache[key] = arr
        return self._cache[key]

    def pairs_at_bond_distance(self, distance: int) -> np.ndarray:
        """Return particle pairs whose shortest bond-graph distance is exact.

        For example, ``distance=3`` identifies 1-4 pairs in a conventional
        four-atom chain. Pairs connected by a shorter alternate path are not
        included. The returned array has shape ``(P, 2)`` with ``i < j``.
        """
        if not isinstance(distance, (int, np.integer)) or distance < 1:
            raise ValueError("distance must be a positive integer")
        key = ("distance", int(distance))
        if key not in self._cache:
            adj = self._adjacency()
            found = set()
            for start in adj:
                distances = {start: 0}
                frontier = [start]
                for level in range(1, int(distance) + 1):
                    nxt = []
                    for atom in frontier:
                        for neighbor in adj[atom]:
                            if neighbor not in distances:
                                distances[neighbor] = level
                                nxt.append(neighbor)
                    frontier = nxt
                    if not frontier:
                        break
                found.update(
                    (min(start, other), max(start, other))
                    for other, level in distances.items()
                    if level == distance
                )
            result = np.asarray(sorted(found), dtype=np.intp).reshape(-1, 2)
            result.setflags(write=False)
            self._cache[key] = result
        return self._cache[key]

    @property
    def one_four_pairs(self) -> np.ndarray:
        """Pairs separated by exactly three bonds (1-4 pairs)."""
        return self.pairs_at_bond_distance(3)

    def spanning_forest(self, n_particles: int):
        """Breadth-first spanning forest of the bond graph.

        Returns ``(labels, child, parent)``: ``labels[i]`` is the molecule index
        of particle ``i`` (unbonded particles are their own molecule, numbered by
        lowest particle index); ``child[m], parent[m]`` list the tree edges in an
        order such that each parent appears before its children.
        """
        key = ("forest", int(n_particles))
        if key not in self._cache:
            if self.n_bonds and self.max_index >= n_particles:
                raise ValueError("topology refers to particles beyond n_particles")
            adj = self._adjacency()
            labels = -np.ones(n_particles, dtype=int)
            child, parent = [], []
            n_mol = 0
            for root in range(n_particles):
                if labels[root] >= 0:
                    continue
                labels[root] = n_mol
                queue = deque([root])
                while queue:
                    a = queue.popleft()
                    for b in adj.get(a, ()):
                        if labels[b] < 0:
                            labels[b] = n_mol
                            child.append(b)
                            parent.append(a)
                            queue.append(b)
                n_mol += 1
            self._cache[key] = (
                labels,
                np.array(child, dtype=np.intp),
                np.array(parent, dtype=np.intp),
            )
        return self._cache[key]

    def molecule_labels(self, n_particles: int) -> np.ndarray:
        """Molecule index of every particle (connected components of the bond graph)."""
        return self.spanning_forest(n_particles)[0]

    def molecules(self, n_particles: int, min_size: int = 2) -> list[np.ndarray]:
        """Particle indices of each molecule with at least ``min_size`` particles."""
        labels = self.molecule_labels(n_particles)
        return [
            np.flatnonzero(labels == m)
            for m in range(labels.max() + 1 if labels.size else 0)
            if np.count_nonzero(labels == m) >= min_size
        ]

    # --------------------------------------------------------------- builders
    @classmethod
    def chain(
        cls,
        n_particles: int,
        n_chains: int = 1,
        k: float | None = None,
        r0: float | None = None,
    ) -> Topology:
        """Linear chains over consecutive particle indices.

        ``n_chains`` chains of ``n_particles`` beads each; chain ``c`` occupies
        indices ``c*n_particles ... (c+1)*n_particles - 1``.
        """
        if n_particles < 2 or n_chains < 1:
            raise ValueError("need n_particles >= 2 and n_chains >= 1")
        topo = cls()
        for c in range(n_chains):
            base = c * n_particles
            topo.add_bonds(((base + m, base + m + 1) for m in range(n_particles - 1)), k=k, r0=r0)
        return topo

    @classmethod
    def ring(cls, n_particles: int, k: float | None = None, r0: float | None = None) -> Topology:
        """A single closed ring of ``n_particles`` beads (at least 3)."""
        if n_particles < 3:
            raise ValueError("a ring needs at least 3 particles")
        topo = cls.chain(n_particles, k=k, r0=r0)
        topo.add_bond(0, n_particles - 1, k=k, r0=r0)
        return topo

    # ------------------------------------------------------------ persistence
    def copy(self) -> Topology:
        new = Topology()
        for (i, j), k, r0, depth, alpha in zip(
            self._pairs, self._k, self._r0, self._morse_depth, self._morse_alpha
        ):
            new.add_bond(
                i, j, k=None if np.isnan(k) else k, r0=None if np.isnan(r0) else r0,
                morse_depth=None if np.isnan(depth) else depth,
                morse_alpha=None if np.isnan(alpha) else alpha,
            )
        for indices, fc, target, ub_k, ub_r0 in zip(
            self._angles, self._angle_k, self._angle_theta0,
            self._angle_ub_k, self._angle_ub_r0,
        ):
            new.add_angle(
                *indices, force_constant=None if np.isnan(fc) else fc,
                theta0=None if np.isnan(target) else target,
                ub_force_constant=None if np.isnan(ub_k) else ub_k,
                ub_distance=None if np.isnan(ub_r0) else ub_r0,
            )
        for indices, fc, mult, phase in zip(
            self._dihedrals, self._dihedral_k, self._dihedral_multiplicity, self._dihedral_phase
        ):
            new.add_dihedral(*indices, force_constant=None if np.isnan(fc) else fc,
                             multiplicity=int(mult), phase=phase)
        for indices, fc, phi0 in zip(self._impropers, self._improper_k, self._improper_phi0):
            new.add_improper(*indices, force_constant=None if np.isnan(fc) else fc, phi0=phi0)
        for indices, coeff in zip(self._rb_dihedrals, self._rb_coefficients):
            new.add_rb_dihedral(*indices, coefficients=coeff)
        for (i, j), length in zip(self._constraints, self._constraint_lengths):
            new.add_constraint(i, j, length)
        return new

    def to_dict(self) -> dict:
        """Plain arrays, suitable for ``np.savez`` persistence."""
        return {
            "bond_pairs": self.pairs.copy(), "bond_k": self.k.copy(), "bond_r0": self.r0.copy(),
            "bond_morse_depth": self.morse_depth.copy(), "bond_morse_alpha": self.morse_alpha.copy(),
            "angle_indices": self.angles.copy(), "angle_k": self.angle_k.copy(),
            "angle_theta0": self.angle_theta0.copy(),
            "angle_ub_k": self.angle_ub_k.copy(),
            "angle_ub_r0": self.angle_ub_r0.copy(),
            "dihedral_indices": self.dihedrals.copy(), "dihedral_k": self.dihedral_k.copy(),
            "dihedral_multiplicity": self.dihedral_multiplicity.copy(),
            "dihedral_phase": self.dihedral_phase.copy(),
            "improper_indices": self.impropers.copy(), "improper_k": self.improper_k.copy(),
            "improper_phi0": self.improper_phi0.copy(),
            "rb_dihedral_indices": self.rb_dihedrals.copy(),
            "rb_coefficients": self.rb_coefficients.copy(),
            "constraint_indices": self.constraints.copy(),
            "constraint_lengths": self.constraint_lengths.copy(),
        }

    @classmethod
    def from_dict(cls, data) -> Topology:
        """Reconstruct a topology; legacy archives containing bonds only remain valid."""
        pairs = np.asarray(data["bond_pairs"]).reshape(-1, 2)
        k, r0 = np.asarray(data["bond_k"], float), np.asarray(data["bond_r0"], float)
        depth = np.asarray(data["bond_morse_depth"], float) if "bond_morse_depth" in data else np.full(len(pairs), np.nan)
        alpha = np.asarray(data["bond_morse_alpha"], float) if "bond_morse_alpha" in data else np.full(len(pairs), np.nan)
        topo = cls()
        for (i, j), ki, ri, di, ai in zip(pairs, k, r0, depth, alpha):
            topo.add_bond(
                int(i), int(j), k=None if np.isnan(ki) else ki,
                r0=None if np.isnan(ri) else ri,
                morse_depth=None if np.isnan(di) else di,
                morse_alpha=None if np.isnan(ai) else ai,
            )
        if "angle_indices" in data:
            ub_k = np.asarray(data["angle_ub_k"], float) if "angle_ub_k" in data else np.full(len(data["angle_indices"]), np.nan)
            ub_r0 = np.asarray(data["angle_ub_r0"], float) if "angle_ub_r0" in data else np.full(len(data["angle_indices"]), np.nan)
            for ids, fc, target, kub, rub in zip(
                data["angle_indices"], data["angle_k"], data["angle_theta0"], ub_k, ub_r0
            ):
                topo.add_angle(
                    *map(int, ids), force_constant=None if np.isnan(fc) else float(fc),
                    theta0=None if np.isnan(target) else float(target),
                    ub_force_constant=None if np.isnan(kub) else float(kub),
                    ub_distance=None if np.isnan(rub) else float(rub),
                )
        if "dihedral_indices" in data:
            for ids, fc, mult, phase in zip(data["dihedral_indices"], data["dihedral_k"],
                                             data["dihedral_multiplicity"], data["dihedral_phase"]):
                topo.add_dihedral(*map(int, ids), force_constant=None if np.isnan(fc) else float(fc),
                                  multiplicity=int(mult), phase=float(phase))
        if "improper_indices" in data:
            for ids, fc, phi0 in zip(data["improper_indices"], data["improper_k"], data["improper_phi0"]):
                topo.add_improper(*map(int, ids), force_constant=None if np.isnan(fc) else float(fc),
                                  phi0=float(phi0))
        if "rb_dihedral_indices" in data:
            for ids, coeff in zip(data["rb_dihedral_indices"], data["rb_coefficients"]):
                topo.add_rb_dihedral(*map(int, ids), coefficients=coeff)
        if "constraint_indices" in data:
            for (i, j), length in zip(data["constraint_indices"], data["constraint_lengths"]):
                topo.add_constraint(int(i), int(j), float(length))
        return topo
