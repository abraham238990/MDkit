"""SHAKE/RATTLE distance constraints and constrained Velocity Verlet."""

from __future__ import annotations

import numpy as np

from mdkit.integrators.base import Integrator


class ConstraintConvergenceError(RuntimeError):
    """Raised when a SHAKE or RATTLE projection does not converge."""


def _constraint_data(system):
    topology = system.topology
    if topology is None or topology.n_constraints == 0:
        raise ValueError(
            "constrained integration requires distance constraints in system.topology"
        )
    if topology.max_index >= system.n_particles:
        raise ValueError("a constraint refers to a particle outside the system")
    pairs = topology.constraints
    lengths = topology.constraint_lengths
    if np.any(lengths >= system.minimum_image_radius):
        raise ValueError(
            "constraint lengths must be smaller than the periodic unique-image radius"
        )
    return pairs, lengths


class SHAKE:
    """Project particle positions onto fixed pair-distance constraints.

    The solver uses sequential mass-weighted corrections and repeats sweeps
    until every squared-distance residual is below ``tolerance``.
    """

    def __init__(self, tolerance: float = 1e-10, max_iterations: int = 100):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

    def apply(self, system) -> float:
        pairs, targets = _constraint_data(system)
        positions = system.positions.copy()
        inverse_mass = 1.0 / system.masses
        target_sq = targets**2
        residual = np.inf
        for _ in range(self.max_iterations):
            for (i, j), target2 in zip(pairs, target_sq):
                dr = system.minimum_image(positions[i] - positions[j])
                r2 = float(np.dot(dr, dr))
                if r2 <= 1e-24:
                    raise ConstraintConvergenceError(
                        f"SHAKE encountered coincident particles in constraint ({i}, {j})"
                    )
                error = r2 - float(target2)
                denominator = 2.0 * (inverse_mass[i] + inverse_mass[j]) * r2
                multiplier = -error / denominator
                correction = multiplier * dr
                positions[i] += inverse_mass[i] * correction
                positions[j] -= inverse_mass[j] * correction

            drs = system.minimum_image(
                positions[pairs[:, 0]] - positions[pairs[:, 1]]
            )
            current_sq = np.einsum("ij,ij->i", drs, drs)
            residual = float(np.max(np.abs(current_sq - target_sq) / target_sq))
            if residual <= self.tolerance:
                system.positions = positions
                system.wrap()
                return residual

        raise ConstraintConvergenceError(
            f"SHAKE did not converge in {self.max_iterations} sweeps "
            f"(maximum relative squared-distance residual {residual:.3e})"
        )


class RATTLE:
    """Project velocities so their relative radial component vanishes."""

    def __init__(self, tolerance: float = 1e-10, max_iterations: int = 100):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

    def apply(self, system) -> float:
        pairs, _ = _constraint_data(system)
        inverse_mass = 1.0 / system.masses
        residual = np.inf
        for _ in range(self.max_iterations):
            for i, j in pairs:
                dr = system.minimum_image(system.positions[i] - system.positions[j])
                r2 = float(np.dot(dr, dr))
                if r2 <= 1e-24:
                    raise ConstraintConvergenceError(
                        f"RATTLE encountered coincident particles in constraint ({i}, {j})"
                    )
                relative_velocity = system.velocities[i] - system.velocities[j]
                radial = float(np.dot(dr, relative_velocity))
                multiplier = -radial / ((inverse_mass[i] + inverse_mass[j]) * r2)
                impulse = multiplier * dr
                system.velocities[i] += inverse_mass[i] * impulse
                system.velocities[j] -= inverse_mass[j] * impulse

            drs = system.minimum_image(
                system.positions[pairs[:, 0]] - system.positions[pairs[:, 1]]
            )
            dv = system.velocities[pairs[:, 0]] - system.velocities[pairs[:, 1]]
            radial = np.einsum("ij,ij->i", drs, dv)
            scale = np.maximum(
                1.0,
                np.linalg.norm(drs, axis=1) * np.linalg.norm(dv, axis=1),
            )
            residual = float(np.max(np.abs(radial) / scale))
            if residual <= self.tolerance:
                return residual

        raise ConstraintConvergenceError(
            f"RATTLE did not converge in {self.max_iterations} sweeps "
            f"(maximum scaled velocity residual {residual:.3e})"
        )


class ConstrainedVelocityVerlet(Integrator):
    """Velocity Verlet with SHAKE position and RATTLE velocity projections.

    This integrator is intended for NVE trajectories with holonomic
    distance constraints. It uses ordinary forces between projections.
    Other thermostats and barostats should not be combined with it unless
    their equations are derived for the constrained phase space.
    """

    ensemble = "NVE"

    def __init__(self, tolerance: float = 1e-10, max_iterations: int = 100):
        self.shake = SHAKE(tolerance=tolerance, max_iterations=max_iterations)
        self.rattle = RATTLE(tolerance=tolerance, max_iterations=max_iterations)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self._prepared = False

    def prepare(self, system) -> None:
        """Enforce the constraints on the initial coordinates and velocities."""
        _constraint_data(system)
        self.shake.apply(system)
        self.rattle.apply(system)
        self._prepared = True

    def step(self, system, potential, dt, current):
        self.validate_timestep(dt)
        if not self._prepared:
            self.prepare(system)
        inverse_mass = 1.0 / system.masses[:, None]

        # RATTLE at t: the half-step velocity must be tangent to the
        # constraint manifold before the coordinate drift.
        system.velocities += 0.5 * dt * current.forces * inverse_mass
        self.rattle.apply(system)

        system.positions += dt * system.velocities
        self.shake.apply(system)
        new = potential.compute(system)

        system.velocities += 0.5 * dt * new.forces * inverse_mass
        self.rattle.apply(system)
        return new

    def temperature_degrees_of_freedom(self, system) -> int:
        n_constraints = 0 if system.topology is None else system.topology.n_constraints
        return max(1, system.degrees_of_freedom - n_constraints)

    def metadata(self) -> dict:
        return {
            "integrator": type(self).__name__,
            "ensemble": "NVE constrained",
            "constraint_algorithm": "SHAKE/RATTLE",
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
        }
