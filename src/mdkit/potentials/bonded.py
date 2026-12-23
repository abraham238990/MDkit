"""Topology-driven angular and torsional interactions."""

from __future__ import annotations

import numpy as np

from mdkit.potentials.base import Potential, PotentialResult


def _topology(system, term: str):
    topo = system.topology
    if topo is None:
        raise ValueError(f"{term} requires a Topology attached to the particle system")
    return topo


def _effective(values, default, label):
    result = np.where(np.isnan(values), np.nan if default is None else default, values)
    if np.any(~np.isfinite(result)):
        raise ValueError(f"some topology terms have no {label}; set them on the topology or potential")
    return result


class HarmonicAngle(Potential):
    r"""Harmonic angle potential: ``U = 1/2 k_theta (theta-theta0)^2``.

    Angles and equilibrium angles are in radians. Terms are stored in
    ``Topology.add_angle(i, j, k, force_constant=..., theta0=...)``.
    """

    def __init__(self, k: float | None = None, theta0: float | None = None):
        for name, value in (("k", k), ("theta0", theta0)):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if theta0 is not None and theta0 > np.pi:
            raise ValueError("theta0 must be in radians and no greater than pi")
        self.k = None if k is None else float(k)
        self.theta0 = None if theta0 is None else float(theta0)

    def compute(self, system) -> PotentialResult:
        topo = _topology(system, "HarmonicAngle")
        forces = np.zeros_like(system.positions)
        if topo.n_angles == 0:
            return PotentialResult(0.0, forces, 0.0)
        indices = topo.angles
        k = _effective(topo.angle_k, self.k, "angle force constant")
        theta0 = _effective(topo.angle_theta0, self.theta0, "equilibrium angle")
        if np.any(theta0 > np.pi):
            raise ValueError("equilibrium angles must be <= pi radians")

        energy = 0.0
        virial = 0.0
        pos = system.positions
        for (i, j, m), fc, target in zip(indices, k, theta0):
            a = system.minimum_image(pos[i] - pos[j])
            b = system.minimum_image(pos[m] - pos[j])
            ra, rb = np.linalg.norm(a), np.linalg.norm(b)
            if ra <= 1e-14 or rb <= 1e-14:
                raise ValueError("HarmonicAngle encountered a zero-length angle arm")
            ah, bh = a / ra, b / rb
            cosine = float(np.clip(np.dot(ah, bh), -1.0, 1.0))
            sine = np.sqrt(max(0.0, 1.0 - cosine * cosine))
            if sine <= 1e-10:
                raise ValueError("HarmonicAngle is singular for a collinear angle")
            theta = float(np.arccos(cosine))
            delta = theta - target
            prefactor = fc * delta / sine
            fi = prefactor * (bh - cosine * ah) / ra
            fk = prefactor * (ah - cosine * bh) / rb
            fj = -(fi + fk)
            forces[i] += fi
            forces[j] += fj
            forces[m] += fk
            energy += 0.5 * fc * delta * delta
            virial += float(np.dot(a, fi) + np.dot(b, fk))
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {"default_k": self.k, "default_theta0_radians": self.theta0}


def _dihedral_geometry(system, indices):
    """Return local unwrapped bond vectors and signed torsion angle."""
    if system.dim != 3:
        raise ValueError("torsional potentials currently require 3D coordinates")
    i, j, k, l = indices
    pos = system.positions
    b1 = system.minimum_image(pos[j] - pos[i])
    b2 = system.minimum_image(pos[k] - pos[j])
    b3 = system.minimum_image(pos[l] - pos[k])
    b2norm = np.linalg.norm(b2)
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1sq = float(np.dot(n1, n1))
    n2sq = float(np.dot(n2, n2))
    if b2norm <= 1e-14 or n1sq <= 1e-20 or n2sq <= 1e-20:
        raise ValueError("torsion is undefined for zero-length or collinear bond vectors")
    phi = float(np.arctan2(np.dot(np.cross(n1, n2), b2 / b2norm), np.dot(n1, n2)))

    # Analytic gradient of the atan2 torsion convention above.
    g0 = -b2norm * n1 / n1sq
    g3 = b2norm * n2 / n2sq
    a = float(np.dot(b1, b2) / np.dot(b2, b2))
    b = float(np.dot(b3, b2) / np.dot(b2, b2))
    g1 = (-a - 1.0) * g0 + b * g3
    g2 = a * g0 + (-b - 1.0) * g3
    return phi, np.array([g0, g1, g2, g3]), (b1, b2, b3)


class PeriodicTorsion(Potential):
    r"""Periodic proper torsion: ``U = k_phi [1 + cos(n*phi - phase)]``.

    The force constant is in energy units, multiplicity is a positive integer,
    and ``phase`` is in radians. Data are added with ``Topology.add_dihedral``.
    """

    def __init__(self, k: float | None = None):
        if k is not None and (not np.isfinite(k) or k < 0):
            raise ValueError("k must be finite and non-negative")
        self.k = None if k is None else float(k)

    def compute(self, system) -> PotentialResult:
        topo = _topology(system, "PeriodicTorsion")
        forces = np.zeros_like(system.positions)
        if topo.n_dihedrals == 0:
            return PotentialResult(0.0, forces, 0.0)
        constants = _effective(topo.dihedral_k, self.k, "dihedral force constant")
        energy = 0.0
        virial = 0.0
        for indices, fc, mult, phase in zip(
            topo.dihedrals, constants, topo.dihedral_multiplicity, topo.dihedral_phase
        ):
            phi, gradient, bonds = _dihedral_geometry(system, indices)
            argument = int(mult) * phi - phase
            energy += fc * (1.0 + np.cos(argument))
            dU_dphi = -fc * int(mult) * np.sin(argument)
            local_forces = -dU_dphi * gradient
            for particle, force in zip(indices, local_forces):
                forces[particle] += force
            # Virial in a local, continuously unwrapped coordinate frame.
            r0 = np.zeros(system.dim)
            local_positions = np.array([r0, bonds[0], bonds[0] + bonds[1],
                                        bonds[0] + bonds[1] + bonds[2]])
            virial += float(np.sum(local_positions * local_forces))
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {"default_k": self.k, "functional_form": "k*[1+cos(n*phi-phase)]"}


class HarmonicImproper(Potential):
    r"""Harmonic improper torsion with a wrapped angular difference.

    ``U = 1/2 k (wrap(phi-phi0))^2``; ``phi0`` is in radians.
    Terms are added with ``Topology.add_improper``.
    """

    def __init__(self, k: float | None = None):
        if k is not None and (not np.isfinite(k) or k < 0):
            raise ValueError("k must be finite and non-negative")
        self.k = None if k is None else float(k)

    def compute(self, system) -> PotentialResult:
        topo = _topology(system, "HarmonicImproper")
        forces = np.zeros_like(system.positions)
        if topo.n_impropers == 0:
            return PotentialResult(0.0, forces, 0.0)
        constants = _effective(topo.improper_k, self.k, "improper force constant")
        energy = 0.0
        virial = 0.0
        for indices, fc, target in zip(topo.impropers, constants, topo.improper_phi0):
            phi, gradient, bonds = _dihedral_geometry(system, indices)
            delta = float(np.arctan2(np.sin(phi - target), np.cos(phi - target)))
            energy += 0.5 * fc * delta * delta
            local_forces = -fc * delta * gradient
            for particle, force in zip(indices, local_forces):
                forces[particle] += force
            local_positions = np.array([
                np.zeros(system.dim), bonds[0], bonds[0] + bonds[1],
                bonds[0] + bonds[1] + bonds[2],
            ])
            virial += float(np.sum(local_positions * local_forces))
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {"default_k": self.k, "functional_form": "0.5*k*wrapped(phi-phi0)^2"}


class UreyBradley(Potential):
    r"""Urey--Bradley 1--3 distance term for stored angle triplets.

    ``U = 1/2 k_UB (r_13 - r_UB)^2``.  Parameters can be stored per angle
    with ``Topology.add_angle(..., ub_force_constant=..., ub_distance=...)``
    or supplied as defaults to this potential.  The ordinary angular term is
    evaluated separately by :class:`HarmonicAngle`.
    """

    def __init__(self, k: float | None = None, r0: float | None = None):
        for name, value in (("k", k), ("r0", r0)):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if r0 is not None and r0 == 0:
            raise ValueError("r0 must be positive")
        self.k = None if k is None else float(k)
        self.r0 = None if r0 is None else float(r0)

    def compute(self, system) -> PotentialResult:
        topo = _topology(system, "UreyBradley")
        forces = np.zeros_like(system.positions)
        if topo.n_angles == 0:
            return PotentialResult(0.0, forces, 0.0)
        constants = _effective(topo.angle_ub_k, self.k, "Urey-Bradley force constant")
        targets = _effective(topo.angle_ub_r0, self.r0, "Urey-Bradley equilibrium distance")
        if np.any(targets <= 0):
            raise ValueError("Urey-Bradley equilibrium distances must be positive")
        if np.any(targets >= system.minimum_image_radius):
            raise ValueError("Urey-Bradley distances must be smaller than the unique-image radius")

        energy = 0.0
        virial = 0.0
        for (i, _, k), fc, target in zip(topo.angles, constants, targets):
            # The 1--3 distance joins the terminal atoms of the angle.
            dr = system.minimum_image(system.positions[i] - system.positions[k])
            distance = float(np.linalg.norm(dr))
            if distance <= 1e-14:
                raise ValueError("UreyBradley encountered a zero-length 1-3 distance")
            magnitude = -fc * (distance - target) / distance
            force_i = magnitude * dr
            forces[i] += force_i
            forces[k] -= force_i
            energy += 0.5 * fc * (distance - target) ** 2
            virial += float(np.dot(dr, force_i))
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {"default_k": self.k, "default_r0": self.r0,
                "functional_form": "0.5*k_UB*(r_13-r_UB)^2"}


class RyckaertBellemans(Potential):
    r"""Ryckaert--Bellemans torsion using ``sum(C_n*cos(phi-pi)**n)``.

    Six coefficients are stored per proper torsion through
    ``Topology.add_rb_dihedral(i, j, k, l, coefficients=[C0, ..., C5])``.
    The angle convention is the signed dihedral returned by MDkit's bonded
    geometry routine, in radians.
    """

    def compute(self, system) -> PotentialResult:
        topo = _topology(system, "RyckaertBellemans")
        forces = np.zeros_like(system.positions)
        if topo.n_rb_dihedrals == 0:
            return PotentialResult(0.0, forces, 0.0)
        energy = 0.0
        virial = 0.0
        powers = np.arange(6, dtype=int)
        for indices, coefficients in zip(topo.rb_dihedrals, topo.rb_coefficients):
            phi, gradient, bonds = _dihedral_geometry(system, indices)
            cosine = float(np.cos(phi - np.pi))
            sine = float(np.sin(phi - np.pi))
            energy += float(np.dot(coefficients, cosine ** powers))
            derivative = 0.0
            for n in range(1, 6):
                derivative += -n * coefficients[n] * sine * cosine ** (n - 1)
            local_forces = -derivative * gradient
            for particle, force in zip(indices, local_forces):
                forces[particle] += force
            local_positions = np.array([
                np.zeros(system.dim), bonds[0], bonds[0] + bonds[1],
                bonds[0] + bonds[1] + bonds[2],
            ])
            virial += float(np.sum(local_positions * local_forces))
        return PotentialResult(float(energy), forces, float(virial))

    def metadata(self):
        return {"functional_form": "sum(C_n*cos(phi-pi)^n, n=0..5)",
                "coefficients_stored_per_topology_term": True}
