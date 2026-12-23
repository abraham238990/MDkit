"""Explicit atom-type tables for heterogeneous non-bonded systems."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mdkit.potentials.coulomb import Coulomb
from mdkit.potentials.lennard_jones import LennardJones


@dataclass(frozen=True)
class AtomType:
    """Non-bonded atom-type data in MDkit's currently selected unit convention."""

    name: str
    mass: float
    charge: float
    sigma: float
    epsilon: float

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("atom type name must be a non-empty string")
        for field in ("mass", "charge", "sigma", "epsilon"):
            try:
                value = float(getattr(self, field))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"atom-type {field} must be numeric") from exc
            if not np.isfinite(value):
                raise ValueError(f"atom-type {field} must be finite")
            if field in ("mass", "sigma") and value <= 0:
                raise ValueError(f"atom-type {field} must be positive")
            if field == "epsilon" and value < 0:
                raise ValueError("atom-type epsilon must be non-negative")
            object.__setattr__(self, field, value)


class ForceField:
    """Atom-type registry with LJ mixing and optional direct-pair 1-4 scaling.

    The implementation assigns per-particle mass and charge and generates
    heterogeneous Lennard-Jones parameters. It is not a complete biomolecular
    force field: residue templates, automatic bonded-parameter lookup and
    external topology-file readers are not provided.
    """

    def __init__(self, atom_types):
        values = list(atom_types.values()) if isinstance(atom_types, dict) else list(atom_types)
        if not values or any(not isinstance(item, AtomType) for item in values):
            raise TypeError("atom_types must contain AtomType instances")
        self.atom_types = {item.name: item for item in values}
        if len(self.atom_types) != len(values):
            raise ValueError("atom type names must be unique")

    def _select_and_assign(self, system, particle_types):
        names = tuple(particle_types)
        if len(names) != system.n_particles:
            raise ValueError("particle_types must contain one name per particle")
        unknown = sorted(set(names) - self.atom_types.keys())
        if unknown:
            raise ValueError(f"unregistered atom types: {unknown}")
        selected = [self.atom_types[name] for name in names]
        system.masses = np.array([item.mass for item in selected], dtype=float)
        system.charges = np.array([item.charge for item in selected], dtype=float)
        return selected

    def assign(
        self,
        system,
        particle_types,
        *,
        cutoff=2.5,
        mixing_rule="lorentz-berthelot",
        **lj_options,
    ):
        """Assign particle types and return a heterogeneous ``LennardJones``.

        The system's ``masses`` and ``charges`` arrays are updated in place.
        Optional ``one_four_scale`` and ``exclusion_depth`` are passed to the
        returned Lennard-Jones potential.
        """
        selected = self._select_and_assign(system, particle_types)
        return LennardJones(
            cutoff=cutoff,
            particle_epsilon=[item.epsilon for item in selected],
            particle_sigma=[item.sigma for item in selected],
            mixing_rule=mixing_rule,
            **lj_options,
        )

    def assign_nonbonded(
        self,
        system,
        particle_types,
        *,
        lj_cutoff=2.5,
        coulomb_cutoff=None,
        coulomb_constant=1.0,
        mixing_rule="lorentz-berthelot",
        lj_14_scale=None,
        coulomb_14_scale=None,
        coulomb_shift="force",
        exclusion_depth=2,
        **lj_options,
    ):
        """Assign types and build separate LJ and direct Coulomb potentials.

        Returns ``(lj, coulomb)`` so bonded terms can be added explicitly.
        Pairs separated by up to ``exclusion_depth`` bonds are excluded. If
        supplied, the two independent ``*_14_scale`` factors scale pairs at
        exact graph distance three. Ewald/PME reciprocal exclusion corrections
        are not applied by this helper.
        """
        lj = self.assign(
            system,
            particle_types,
            cutoff=lj_cutoff,
            mixing_rule=mixing_rule,
            one_four_scale=lj_14_scale,
            exclusion_depth=exclusion_depth,
            **lj_options,
        )
        coulomb = Coulomb(
            coulomb_constant=coulomb_constant,
            cutoff=coulomb_cutoff,
            shift=coulomb_shift,
            one_four_scale=coulomb_14_scale,
            exclusion_depth=exclusion_depth,
        )
        return lj, coulomb

    def __repr__(self):
        return f"ForceField(atom_types={list(self.atom_types)})"
