"""Per-bond Morse interaction driven by topology parameters."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


class MorseBond(Potential):
    r"""Morse potential for bonds explicitly stored in ``Topology``.

    ``U(r)=D_e [1-exp(-alpha*(r-r0))]^2`` has zero energy at its minimum.
    Per-bond ``morse_depth`` and ``morse_alpha`` values take precedence over
    constructor defaults. Bond equilibrium distances use the topology's ``r0``.
    """

    def __init__(self, depth: float | None = None, alpha: float | None = None):
        for name, value in (("depth", depth), ("alpha", alpha)):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        self.depth = None if depth is None else float(depth)
        self.alpha = None if alpha is None else float(alpha)

    def compute(self, system) -> PotentialResult:
        topo = system.topology
        if topo is None:
            raise ValueError("MorseBond requires a Topology attached to the particle system")
        forces = np.zeros_like(system.positions)
        if topo.n_bonds == 0:
            return PotentialResult(0.0, forces, 0.0)
        depth = np.where(np.isnan(topo.morse_depth), np.nan if self.depth is None else self.depth,
                         topo.morse_depth)
        alpha = np.where(np.isnan(topo.morse_alpha), np.nan if self.alpha is None else self.alpha,
                         topo.morse_alpha)
        r0 = topo.r0
        if np.any(~np.isfinite(depth)) or np.any(~np.isfinite(alpha)) or np.any(~np.isfinite(r0)):
            raise ValueError("each Morse bond needs r0, morse_depth and morse_alpha")
        if np.any(depth <= 0) or np.any(alpha <= 0) or np.any(r0 >= system.minimum_image_radius):
            raise ValueError(
                "Morse bond parameters must be positive and r0 must be below the "
                "unique-image radius (box_size/2 for cubic cells)"
            )
        i, j = topo.pairs.T
        dr = system.minimum_image(system.positions[i] - system.positions[j])
        r = np.linalg.norm(dr, axis=1)
        if np.any(r <= 1e-14):
            raise ValueError("MorseBond encountered coincident bonded particles")
        exponential = np.exp(-alpha * (r - r0))
        energy = depth * (1.0 - exponential) ** 2
        radial_force = -2.0 * depth * alpha * exponential * (1.0 - exponential)
        pair_forces = (radial_force / r)[:, None] * dr
        np.add.at(forces, i, pair_forces)
        np.add.at(forces, j, -pair_forces)
        virial = float(np.sum(np.einsum("ij,ij->i", dr, pair_forces)))
        return PotentialResult(float(np.sum(energy)), forces, virial)

    def metadata(self):
        return {"default_depth": self.depth, "default_alpha": self.alpha,
                "parameters_source": "Topology per-bond Morse data"}
