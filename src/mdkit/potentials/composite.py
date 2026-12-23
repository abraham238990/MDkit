"""Sum of several potentials acting on the same system."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class CompositePotential(Potential):
    """Total potential ``U = sum_c U_c`` of several components.

    Energy, forces and virial are additive, so the composite behaves like any
    other potential and works unchanged with every integrator and ensemble.
    Usually built with the ``+`` operator::

        potential = LennardJones(neighbor_skin=0.3) + HarmonicBond(k=100.0, r0=1.0)
    """

    def __init__(self, *components: Potential):
        flat: list[Potential] = []
        for comp in components:
            if not isinstance(comp, Potential):
                raise TypeError("components must be Potential instances")
            flat.extend(comp.components if isinstance(comp, CompositePotential) else [comp])
        if not flat:
            raise ValueError("at least one component is required")
        self.components = flat

    def compute(self, system) -> PotentialResult:
        energy, virial = 0.0, 0.0
        forces = np.zeros_like(system.positions)
        for comp in self.components:
            res = comp.compute(system)
            energy += res.energy
            virial += res.virial
            forces += res.forces
        return PotentialResult(energy, forces, virial)

    def energy_breakdown(self, system) -> dict[str, float]:
        """Energy of each component, keyed by class name (``#2``... for repeated classes)."""
        out: dict[str, float] = {}
        for comp in self.components:
            name = type(comp).__name__
            key, n = name, 1
            while key in out:
                n += 1
                key = f"{name}#{n}"
            out[key] = comp.compute(system).energy
        return out

    def max_frequency(self, system) -> float | None:
        values = [f for f in (c.max_frequency(system) for c in self.components) if f is not None]
        return max(values) if values else None

    def metadata(self) -> dict:
        return {"components": [{"name": type(c).__name__, **c.metadata()} for c in self.components]}

    def __repr__(self) -> str:
        return " + ".join(type(c).__name__ for c in self.components)
