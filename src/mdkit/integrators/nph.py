"""Isotropic extended-Hamiltonian NPH integrator."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator


class NPHIntegrator(Integrator):
    r"""Reversible split integrator for isotropic constant-enthalpy dynamics.

    The cell shape is fixed and its volume changes through ``eta = ln(s)``,
    with ``h = exp(eta) * h_reference``. The extended Hamiltonian is

    ``H = K_peculiar + U + P_ext*V + p_eta**2/(2*W)``.

    Particle coordinates are represented in reference-cell Cartesian
    coordinates. Particle velocities stored in :class:`ParticleSystem` are
    peculiar velocities; affine cell streaming is handled by the coordinate
    transformation. The symmetric A-B-C-B-A splitting is symplectic for the
    stated extended Hamiltonian. This first NPH implementation is isotropic:
    it does not evolve cell angles or independent edge lengths.

    Parameters
    ----------
    pressure : target external pressure in reduced units.
    piston_mass : positive barostat inertia, with units of energy*time**2.
    """

    ensemble = "NPH"

    def __init__(self, pressure: float, piston_mass: float = 1000.0):
        self.pressure = float(pressure)
        self.piston_mass = float(piston_mass)
        if not np.isfinite(self.pressure):
            raise ValueError("pressure must be finite")
        if not np.isfinite(self.piston_mass) or self.piston_mass <= 0:
            raise ValueError("piston_mass must be finite and positive")
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._reference_box = None
        self._reference_positions = None
        self._canonical_momenta = None
        self.eta = 0.0
        self.p_eta = 0.0

    def _initialize(self, system) -> None:
        self._reference_box = system.box_matrix
        self._reference_positions = system.positions.copy()
        self._canonical_momenta = system.masses[:, None] * system.velocities.copy()
        self.eta = 0.0
        self.p_eta = 0.0
        self._initialized = True

    def _install_state(self, system) -> None:
        scale = float(np.exp(self.eta))
        system.set_box(scale * self._reference_box, wrap=False)
        system.positions = scale * self._reference_positions
        system.wrap()
        system.velocities = self._canonical_momenta / (system.masses[:, None] * scale)

    def _kinetic(self, system) -> float:
        scale = float(np.exp(self.eta))
        return 0.5 * float(
            np.sum(self._canonical_momenta**2 / (system.masses[:, None] * scale**2))
        )

    def extended_energy(self, system, potential_result) -> float:
        """Return the conserved extended enthalpy for the current state."""
        if not self._initialized:
            self._initialize(system)
        return float(
            self._kinetic(system)
            + potential_result.energy
            + self.pressure * system.volume
            + self.p_eta**2 / (2.0 * self.piston_mass)
        )

    def step(self, system, potential, dt, current):
        self.validate_timestep(dt)
        if system.dim not in (2, 3):
            raise ValueError("NPHIntegrator supports 2D and 3D systems")
        if not self._initialized:
            self._initialize(system)

        half = 0.5 * dt
        dim = system.dim

        # A half-step: particle kinetic energy and its conjugate barostat force.
        scale = float(np.exp(self.eta))
        kinetic = self._kinetic(system)
        self._reference_positions += (
            half * self._canonical_momenta / (system.masses[:, None] * scale**2)
        )
        self.p_eta += 2.0 * kinetic * half
        self._install_state(system)
        current = potential.compute(system)

        # B half-step: potential forces and external-pressure contribution.
        scale = float(np.exp(self.eta))
        self._canonical_momenta += half * scale * current.forces
        self.p_eta += half * (current.virial - dim * self.pressure * system.volume)

        # C full-step: piston coordinate.
        self.eta += dt * self.p_eta / self.piston_mass
        self._install_state(system)
        current = potential.compute(system)

        # B half-step at the updated cell.
        scale = float(np.exp(self.eta))
        self._canonical_momenta += half * scale * current.forces
        self.p_eta += half * (current.virial - dim * self.pressure * system.volume)

        # A half-step and final force refresh for the next integration step.
        scale = float(np.exp(self.eta))
        kinetic = self._kinetic(system)
        self._reference_positions += (
            half * self._canonical_momenta / (system.masses[:, None] * scale**2)
        )
        self.p_eta += 2.0 * kinetic * half
        self._install_state(system)
        return potential.compute(system)

    def metadata(self) -> dict:
        return {
            "integrator": "NPHIntegrator",
            "ensemble": "NPH",
            "target_pressure": self.pressure,
            "piston_mass": self.piston_mass,
            "barostat_dynamics": "isotropic extended Hamiltonian",
            "cell_shape": "fixed",
            "velocity_convention": "peculiar velocities",
        }
