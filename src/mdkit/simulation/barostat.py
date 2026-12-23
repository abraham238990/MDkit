"""Monte Carlo barostats for isotropic and stress-controlled NPT sampling."""

from __future__ import annotations

import numpy as np


def _symmetric_matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    """Matrix exponential for a real symmetric strain tensor."""
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return (vectors * np.exp(values)) @ vectors.T


def _stress_tensor(value, dim: int) -> np.ndarray:
    """Normalize a scalar pressure or a symmetric target-stress tensor."""
    stress = np.asarray(value, dtype=float)
    if stress.ndim == 0:
        stress = np.eye(dim) * float(stress)
    if stress.shape != (dim, dim):
        raise ValueError(f"target_stress must be scalar or have shape ({dim}, {dim})")
    if not np.all(np.isfinite(stress)):
        raise ValueError("target_stress must contain only finite values")
    if not np.allclose(stress, stress.T, rtol=1e-12, atol=1e-14):
        raise ValueError("target_stress must be symmetric")
    return 0.5 * (stress + stress.T)


class MonteCarloBarostat:
    r"""Isotropic Metropolis volume moves for canonical molecular-dynamics simulations.

    Proposals are symmetric in ``ln(V)`` and accepted with
    ``min(1, exp[-beta*(delta_U + P*delta_V) + N*delta_ln_V])``.
    The cell shape is preserved. Coordinates are scaled affinely and
    velocities are left unchanged.
    """

    def __init__(
        self,
        pressure: float,
        temperature: float,
        interval: int = 25,
        max_log_volume_change: float = 0.02,
        seed: int | None = None,
    ):
        self.pressure = float(pressure)
        self.temperature = float(temperature)
        self.interval = int(interval)
        self.max_log_volume_change = float(max_log_volume_change)
        if not np.isfinite(self.pressure):
            raise ValueError("pressure must be finite")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isinstance(interval, (int, np.integer)) or interval < 1:
            raise ValueError("interval must be a positive integer")
        if not np.isfinite(self.max_log_volume_change) or self.max_log_volume_change <= 0:
            raise ValueError("max_log_volume_change must be finite and positive")
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("seed must be a non-negative integer or None")
        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.attempts = 0
        self.accepted = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempts if self.attempts else 0.0

    def attempt(self, system, potential, current):
        """Attempt one isotropic volume move; return the current potential result."""
        self.attempts += 1
        delta_ln_v = self._rng.uniform(
            -self.max_log_volume_change, self.max_log_volume_change
        )
        scale = float(np.exp(delta_ln_v / system.dim))
        old_box = system.box_matrix
        old_positions = system.positions.copy()
        old_volume = system.volume
        old_energy = current.energy

        system.set_box(old_box * scale, wrap=False)
        system.positions = old_positions * scale
        system.wrap()
        try:
            candidate = potential.compute(system)
        except (ValueError, FloatingPointError, OverflowError):
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            return current
        except BaseException:
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            raise

        if (
            not np.isfinite(candidate.energy)
            or not np.isfinite(candidate.virial)
            or not np.all(np.isfinite(candidate.forces))
        ):
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            return current

        delta_volume = system.volume - old_volume
        log_acceptance = (
            -(candidate.energy - old_energy + self.pressure * delta_volume)
            / self.temperature
            + system.n_particles * delta_ln_v
        )
        random_value = max(float(self._rng.random()), np.finfo(float).tiny)
        if np.log(random_value) < min(0.0, log_acceptance):
            self.accepted += 1
            return candidate

        system.set_box(old_box, wrap=False)
        system.positions = old_positions
        return current

    def metadata(self):
        return {
            "barostat": "MonteCarloBarostat",
            "target_pressure": self.pressure,
            "target_temperature": self.temperature,
            "volume_move_interval": self.interval,
            "max_log_volume_change": self.max_log_volume_change,
            "random_seed": self.seed,
        }


class AnisotropicMonteCarloBarostat:
    r"""Metropolis NPT barostat with directional stress control.

    The proposal is a symmetric increment ``E`` in logarithmic strain. The
    deformation gradient is ``F = exp(E)`` and acts on both the lattice and
    particle coordinates. ``mode='diagonal'`` samples independent edge
    lengths; ``mode='flexible'`` also samples symmetric shear strains.

    The generalized external work is integrated along the logarithmic-strain
    path. For hydrostatic stress this reduces exactly to ``P * delta_volume``.
    The configurational Jacobian contributes ``N * trace(E)`` to the log
    Metropolis probability. The cell-coordinate measure is uniform in the
    independent logarithmic-strain components.

    ``target_stress`` may be a scalar (hydrostatic pressure) or a symmetric
    matrix in the laboratory Cartesian frame. The flexible mode is suitable
    for triclinic cells; diagonal mode preserves orthogonality when started
    from an orthorhombic cell.
    """

    def __init__(
        self,
        target_stress,
        temperature: float,
        interval: int = 25,
        max_strain: float = 0.01,
        mode: str = "diagonal",
        seed: int | None = None,
    ):
        self.target_stress = np.asarray(target_stress, dtype=float).copy()
        if self.target_stress.ndim not in (0, 2):
            raise ValueError("target_stress must be a scalar or a square matrix")
        if self.target_stress.ndim == 2 and (
            self.target_stress.shape[0] != self.target_stress.shape[1]
            or self.target_stress.shape[0] not in (2, 3)
        ):
            raise ValueError("target_stress must be a 2x2 or 3x3 matrix")
        if self.target_stress.ndim == 2:
            if not np.all(np.isfinite(self.target_stress)):
                raise ValueError("target_stress must contain only finite values")
            if not np.allclose(self.target_stress, self.target_stress.T, atol=1e-12):
                raise ValueError("target_stress must be symmetric")
        self.temperature = float(temperature)
        self.interval = int(interval)
        self.max_strain = float(max_strain)
        self.mode = str(mode).lower()
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isinstance(interval, (int, np.integer)) or interval < 1:
            raise ValueError("interval must be a positive integer")
        if not np.isfinite(self.max_strain) or not 0 < self.max_strain <= 0.25:
            raise ValueError("max_strain must be finite and in (0, 0.25]")
        if self.mode not in {"diagonal", "flexible"}:
            raise ValueError("mode must be 'diagonal' or 'flexible'")
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("seed must be a non-negative integer or None")
        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.attempts = 0
        self.accepted = 0
        self.last_strain = None

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempts if self.attempts else 0.0

    def _draw_strain(self, dim: int) -> np.ndarray:
        strain = np.zeros((dim, dim), dtype=float)
        for axis in range(dim):
            strain[axis, axis] = self._rng.uniform(-self.max_strain, self.max_strain)
        if self.mode == "flexible":
            for i in range(dim):
                for j in range(i + 1, dim):
                    value = self._rng.uniform(-self.max_strain, self.max_strain)
                    strain[i, j] = strain[j, i] = 0.5 * value
        return strain

    def attempt(self, system, potential, current):
        """Attempt one anisotropic strain move and return the accepted result."""
        self.attempts += 1
        dim = system.dim
        stress = _stress_tensor(self.target_stress, dim)
        if self.mode == "diagonal" and not np.allclose(
            stress, np.diag(np.diag(stress)), rtol=1e-12, atol=1e-14
        ):
            raise ValueError("diagonal mode requires a diagonal target_stress tensor")
        strain = self._draw_strain(dim)
        deformation = _symmetric_matrix_exponential(strain)
        old_box = system.box_matrix
        old_positions = system.positions.copy()
        old_volume = system.volume
        old_energy = current.energy

        new_box = deformation @ old_box
        new_positions = old_positions @ deformation.T
        try:
            system.set_box(new_box, wrap=False)
            system.positions = new_positions
            system.wrap()
            candidate = potential.compute(system)
        except (ValueError, FloatingPointError, OverflowError):
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            return current
        except BaseException:
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            raise

        if (
            not np.isfinite(candidate.energy)
            or not np.isfinite(candidate.virial)
            or not np.all(np.isfinite(candidate.forces))
        ):
            system.set_box(old_box, wrap=False)
            system.positions = old_positions
            return current

        trace = float(np.trace(strain))
        if abs(trace) < 1e-10:
            volume_factor_over_trace = 1.0 + 0.5 * trace + trace**2 / 6.0
        else:
            volume_factor_over_trace = float(np.expm1(trace) / trace)
        external_work = old_volume * volume_factor_over_trace * float(
            np.sum(stress * strain)
        )
        log_acceptance = (
            -(candidate.energy - old_energy + external_work) / self.temperature
            + system.n_particles * trace
        )
        random_value = max(float(self._rng.random()), np.finfo(float).tiny)
        if np.log(random_value) < min(0.0, log_acceptance):
            self.accepted += 1
            self.last_strain = strain.copy()
            return candidate

        system.set_box(old_box, wrap=False)
        system.positions = old_positions
        return current

    def metadata(self):
        return {
            "barostat": "AnisotropicMonteCarloBarostat",
            "target_stress": self.target_stress.tolist(),
            "target_temperature": self.temperature,
            "volume_move_interval": self.interval,
            "max_strain": self.max_strain,
            "cell_mode": self.mode,
            "strain_measure": "symmetric logarithmic strain",
            "cell_measure": "uniform in independent logarithmic-strain components",
            "random_seed": self.seed,
        }
