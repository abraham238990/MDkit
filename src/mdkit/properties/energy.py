"""Instantaneous mechanical properties (reduced units, k_B = 1)."""

from __future__ import annotations

import copy

import numpy as np


def kinetic_energy(system) -> float:
    """K = sum_i (1/2) m_i v_i^2."""
    return 0.5 * float(np.sum(system.masses[:, None] * system.velocities**2))


def temperature(system, degrees_of_freedom: int | None = None) -> float:
    """Return kinetic temperature in reduced units (``k_B = 1``).

    By default, the system's configured degrees of freedom are used. A
    simulation engine may supply an override when its ensemble has a different
    momentum constraint. For unconstrained Langevin dynamics this is ``N * dim``.
    """
    dof = system.degrees_of_freedom if degrees_of_freedom is None else degrees_of_freedom
    if not isinstance(dof, (int, np.integer)) or dof <= 0:
        raise ValueError("degrees_of_freedom must be a positive integer")
    return 2.0 * kinetic_energy(system) / dof


def total_momentum(system) -> np.ndarray:
    return (system.masses[:, None] * system.velocities).sum(axis=0)


def center_of_mass(system) -> np.ndarray:
    return (system.masses[:, None] * system.positions).sum(axis=0) / system.masses.sum()


def pressure(system, virial: float) -> float:
    """P = (2K + W) / (dim V), with W = sum_{i<j} r_ij . F_ij."""
    return (2.0 * kinetic_energy(system) + virial) / (system.dim * system.volume)


def pressure_tensor(system, potential, step: float = 1e-5) -> np.ndarray:
    r"""Return the instantaneous pressure tensor by finite-strain differentiation.

    The configurational virial tensor is evaluated as ``W_ab = -dU/de_ab``
    using symmetric affine strains at fixed fractional coordinates. This
    generic route works for pair, bonded and mesh electrostatic potentials,
    although it requires two additional potential evaluations per independent
    strain component. Use it for diagnostics and directional barostat tuning;
    it is intentionally opt-in in :class:`SimulationEngine`.

    The returned tensor is ``(K_tensor + W_tensor) / V`` with
    ``K_ab = sum_i m_i v_ia v_ib``. ``step`` is the dimensionless strain
    increment used by the central difference.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    if not callable(getattr(potential, "compute", None)):
        raise TypeError("potential must provide a compute(system) method")

    dim = system.dim
    old_box = system.box_matrix
    old_positions = system.positions.copy()
    virial_tensor = np.zeros((dim, dim), dtype=float)

    try:
        probe_potential = copy.deepcopy(potential)
    except Exception:
        probe_potential = potential

    def strained_energy(strain):
        values, vectors = np.linalg.eigh(0.5 * (strain + strain.T))
        deformation = (vectors * np.exp(values)) @ vectors.T
        trial = system.copy()
        trial.set_box(deformation @ old_box, wrap=False)
        trial.positions = old_positions @ deformation.T
        trial.wrap()
        return float(probe_potential.compute(trial).energy)

    for axis_a in range(dim):
        for axis_b in range(axis_a, dim):
            basis = np.zeros((dim, dim), dtype=float)
            if axis_a == axis_b:
                basis[axis_a, axis_b] = 1.0
            else:
                basis[axis_a, axis_b] = 0.5
                basis[axis_b, axis_a] = 0.5
            energy_plus = strained_energy(step * basis)
            energy_minus = strained_energy(-step * basis)
            component = -(energy_plus - energy_minus) / (2.0 * step)
            virial_tensor[axis_a, axis_b] = component
            virial_tensor[axis_b, axis_a] = component

    kinetic_tensor = np.einsum(
        "i,ia,ib->ab", system.masses, system.velocities, system.velocities
    )
    return (kinetic_tensor + virial_tensor) / system.volume
