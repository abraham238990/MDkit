"""Simulation engine coordinating systems, potentials and NVE/NVT/NPT dynamics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from mdkit.integrators.base import Integrator
from mdkit.integrators.velocity_verlet import VelocityVerlet
from mdkit.potentials.base import Potential
from mdkit.properties import energy as props
from mdkit.system.boundary import wrap_positions


def _component_attr(potential, name):
    """Attribute of a potential, or of the first component of a composite that has it."""
    for comp in getattr(potential, "components", [potential]):
        value = getattr(comp, name, None)
        if value is not None:
            return value
    return None


def _potential_parameters(potential) -> dict:
    hook = getattr(potential, "metadata", None)
    return hook() if callable(hook) else {}


@dataclass
class SimulationResult:
    """Time series sampled during a run (all in reduced units)."""

    time: np.ndarray
    kinetic: np.ndarray
    potential: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    momentum: np.ndarray  # (n_samples, dim)
    trajectory: np.ndarray | None = None  # (n_frames, N, dim), wrapped positions
    metadata: dict = field(default_factory=dict)
    velocities: np.ndarray | None = None  # (n_frames, N, dim), same frames as trajectory
    frame_times: np.ndarray | None = None  # (n_frames,), time of each saved frame
    unwrapped_trajectory: np.ndarray | None = None  # continuous positions, same frames
    volumes: np.ndarray | None = None  # instantaneous box volumes (useful for NPT)
    pressure_tensor: np.ndarray | None = None  # (n_samples, dim, dim), opt-in finite-strain estimate
    extended_energy: np.ndarray | None = None  # NPH extended enthalpy, when available
    box_matrices: np.ndarray | None = None  # (n_samples, dim, dim), cell history at sample times

    @property
    def total(self) -> np.ndarray:
        return self.kinetic + self.potential

    def energy_drift(self) -> float:
        """Maximum relative drift of total energy, or extended NPH enthalpy."""
        e = self.extended_energy if self.extended_energy is not None else self.total
        scale = max(abs(float(e[0])), np.finfo(float).eps)
        return float(np.max(np.abs(e - e[0])) / scale)


class SimulationEngine:
    """Run a simulation using the ensemble associated with its integrator.

    Deterministic integrators default to NVE. Canonical integrators declare NVT;
    an optional Monte Carlo volume barostat upgrades an NVT trajectory to NPT.
    """

    def __init__(
        self,
        system,
        potential: Potential,
        integrator: Integrator | None = None,
        dt: float = 0.005,
        barostat=None,
        sample_pressure_tensor: bool = False,
    ):
        self.system = system
        self.potential = potential
        self.integrator = integrator or VelocityVerlet()
        self.barostat = barostat
        self.sample_pressure_tensor = bool(sample_pressure_tensor)
        self.ensemble = getattr(self.integrator, "ensemble", "NVE")
        if barostat is not None:
            if self.ensemble != "NVT":
                raise ValueError("MonteCarloBarostat requires an NVT (canonical) integrator")
            target = getattr(self.integrator, "target_temperature", None)
            if target is not None and not np.isclose(target, barostat.temperature, rtol=1e-10, atol=1e-12):
                raise ValueError("barostat temperature must match the NVT integrator target")
            if system.dim not in (2, 3):
                raise ValueError("isotropic barostat supports 2D and 3D systems")
            self.ensemble = "NPT"
        self.dt = float(dt)
        self.integrator.validate_timestep(self.dt)
        self.time = 0.0
        prepare = getattr(self.integrator, "prepare", None)
        if callable(prepare):
            prepare(system)
        self._state = potential.compute(system)
        self._check_fast_motion()

    def _check_fast_motion(self) -> None:
        """Warn when the time step cannot resolve the fastest bond vibration."""
        # duck-typed potentials (not subclassing Potential) may not define the hook
        hook = getattr(self.potential, "max_frequency", None)
        omega = hook(self.system) if callable(hook) else None
        if omega is not None and np.isfinite(omega) and omega * self.dt > 0.5:
            warnings.warn(
                f"omega_max * dt = {omega * self.dt:.2f} for the stiffest bond. Velocity Verlet "
                "is unstable above 2 and inaccurate well before that; use dt <= "
                f"{0.1 / omega:.3g} for good energy conservation.",
                stacklevel=3,
            )

    def _sample(self):
        s = self.system
        dof = self.integrator.temperature_degrees_of_freedom(s)
        tensor = (
            props.pressure_tensor(s, self.potential)
            if self.sample_pressure_tensor
            else None
        )
        extended_energy = None
        extended_hook = getattr(self.integrator, "extended_energy", None)
        if callable(extended_hook):
            extended_energy = extended_hook(s, self._state)
        return (
            self.time,
            props.kinetic_energy(s),
            self._state.energy,
            props.temperature(s, degrees_of_freedom=dof),
            props.pressure(s, self._state.virial),
            props.total_momentum(s),
            s.volume,
            tensor,
            extended_energy,
            s.box_matrix,
        )

    def run(
        self,
        steps: int,
        sample_every: int = 10,
        save_trajectory_every: int | None = None,
        save_velocities: bool = False,
        save_unwrapped_trajectory: bool = False,
        stream_trajectory_path: str | None = None,
    ) -> SimulationResult:
        """Advance ``steps`` steps and return the sampled time series.

        Parameters
        ----------
        sample_every : thermodynamic sampling interval, in steps.
        save_trajectory_every : if given, wrapped positions are stored every
            this many steps (the initial frame is always included) together
            with ``frame_times``.
        save_velocities : also store the velocities of every saved frame
            (needed for the VACF and the Green-Kubo diffusion coefficient).
            Requires ``save_trajectory_every``.
        save_unwrapped_trajectory : additionally store continuous positions
            accumulated at every integration step. This avoids ambiguity when
            particles cross the periodic boundary multiple times between saved
            frames. The displacement in one integration step must still be smaller than
            half the unique-image radius for reconstruction from wrapped frames.
            Accepted NPT cell moves, including anisotropic shear, are applied
            affinely to these continuous coordinates. Requires ``save_trajectory_every``.
        """
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        if not isinstance(sample_every, (int, np.integer)) or sample_every <= 0:
            raise ValueError("sample_every must be a positive integer")
        if save_trajectory_every is not None and (
            not isinstance(save_trajectory_every, (int, np.integer))
            or save_trajectory_every <= 0
        ):
            raise ValueError("save_trajectory_every must be a positive integer or None")

        if save_velocities and not save_trajectory_every:
            raise ValueError("save_velocities=True requires save_trajectory_every")
        if save_unwrapped_trajectory and not save_trajectory_every:
            raise ValueError("save_unwrapped_trajectory=True requires save_trajectory_every")
        if stream_trajectory_path is not None and not save_trajectory_every:
            raise ValueError("stream_trajectory_path requires save_trajectory_every")

        stream_writer = None
        if stream_trajectory_path is not None:
            from mdkit.io.streaming import StreamingTrajectoryWriter

            n_frames = 1 + steps // save_trajectory_every
            stream_writer = StreamingTrajectoryWriter(
                stream_trajectory_path,
                n_frames,
                self.system.n_particles,
                self.system.dim,
                save_velocities=save_velocities,
                save_unwrapped=save_unwrapped_trajectory,
            )
            frames = vel_frames = frame_times = None
            try:
                stream_writer.append(
                    self.system.positions,
                    self.time,
                    velocities=self.system.velocities if save_velocities else None,
                    unwrapped=(self.system.positions if save_unwrapped_trajectory else None),
                )
            except BaseException as exc:
                stream_writer.abort(reason=f"simulation setup interrupted: {exc}")
                raise
        else:
            frames = [self.system.positions.copy()] if save_trajectory_every else None
            vel_frames = [self.system.velocities.copy()] if save_velocities else None
            frame_times = [self.time] if save_trajectory_every else None

        try:
            rows = [self._sample()]
        except BaseException as exc:
            if stream_writer is not None:
                stream_writer.abort(reason=f"simulation setup interrupted: {exc}")
            raise

        unwrapped_positions = (
            self.system.positions.copy() if save_unwrapped_trajectory else None
        )
        unwrapped_frames = (
            [unwrapped_positions.copy()]
            if save_unwrapped_trajectory and stream_writer is None
            else None
        )
        unwrapped_warning_issued = False

        try:
            for step in range(1, steps + 1):
                old_step_box = self.system.box_matrix
                old_step_positions = self.system.positions.copy()
                self._state = self.integrator.step(self.system, self.potential, self.dt, self._state)
                if unwrapped_positions is not None:
                    # First apply any affine cell motion performed by an
                    # extended-system integrator (currently NPH), then add the
                    # particle displacement relative to that affine motion.
                    new_step_box = self.system.box_matrix
                    deformation = new_step_box @ np.linalg.inv(old_step_box)
                    unwrapped_positions = unwrapped_positions @ deformation.T
                    affine_previous = wrap_positions(
                        old_step_positions @ deformation.T, new_step_box
                    )
                    step_displacement = self.system.minimum_image(
                        self.system.positions - affine_previous
                    )
                    if (
                        not unwrapped_warning_issued
                        and np.max(np.abs(step_displacement), initial=0.0)
                        > 0.5 * self.system.minimum_image_radius
                    ):
                        warnings.warn(
                            "a particle moved more than half the unique-image radius in one integration step "
                            "(box_size/4 for cubic cells); the unwrapped trajectory may be "
                            "unreliable. Reduce dt or check the dynamics.",
                            stacklevel=2,
                        )
                        unwrapped_warning_issued = True
                    unwrapped_positions += step_displacement

                if self.barostat is not None and step % self.barostat.interval == 0:
                    old_box_matrix = self.system.box_matrix
                    self._state = self.barostat.attempt(self.system, self.potential, self._state)
                    # Apply the accepted affine cell deformation to continuous
                    # coordinates. This also handles anisotropic and shear moves.
                    if unwrapped_positions is not None and not np.array_equal(
                        self.system.box_matrix, old_box_matrix
                    ):
                        deformation = self.system.box_matrix @ np.linalg.inv(old_box_matrix)
                        unwrapped_positions = unwrapped_positions @ deformation.T
                self.time += self.dt
                if step % sample_every == 0:
                    rows.append(self._sample())
                if save_trajectory_every and step % save_trajectory_every == 0:
                    if stream_writer is not None:
                        stream_writer.append(
                            self.system.positions,
                            self.time,
                            velocities=self.system.velocities if save_velocities else None,
                            unwrapped=(unwrapped_positions if save_unwrapped_trajectory else None),
                        )
                    else:
                        frames.append(self.system.positions.copy())
                        frame_times.append(self.time)
                        if save_velocities:
                            vel_frames.append(self.system.velocities.copy())
                        if unwrapped_frames is not None:
                            unwrapped_frames.append(unwrapped_positions.copy())
        except BaseException as exc:
            if stream_writer is not None:
                stream_writer.abort(reason=f"simulation interrupted: {exc}")
            raise

        columns = list(zip(*rows))
        t, k, u, temp, p, mom, volumes = (
            np.asarray(columns[index]) for index in range(7)
        )
        pressure_tensor_series = (
            np.asarray(columns[7], dtype=float)
            if columns[7][0] is not None
            else None
        )
        extended_energy_series = (
            np.asarray(columns[8], dtype=float)
            if columns[8][0] is not None
            else None
        )
        box_matrix_series = np.asarray(columns[9], dtype=float)
        box_metadata = (
            self.system.box_size
            if np.isscalar(self.system.box_size)
            else self.system.box_matrix.tolist()
        )
        metadata = {
            "n_particles": self.system.n_particles,
            "dim": self.system.dim,
            "box_size": box_metadata,
            "box_matrix": self.system.box_matrix.tolist(),
            "density": self.system.density,
            "dt": self.dt,
            "steps": steps,
            "integrator": type(self.integrator).__name__,
            "ensemble": self.ensemble,
            "degrees_of_freedom": self.integrator.temperature_degrees_of_freedom(
                self.system
            ),
            "potential": type(self.potential).__name__,
            "epsilon": _component_attr(self.potential, "epsilon"),
            "sigma": _component_attr(self.potential, "sigma"),
            "cutoff": _component_attr(self.potential, "cutoff"),
            "shifted": _component_attr(self.potential, "shift"),
            "n_bonds": 0 if self.system.topology is None else self.system.topology.n_bonds,
            "n_constraints": 0 if self.system.topology is None else self.system.topology.n_constraints,
            "n_rb_dihedrals": 0 if self.system.topology is None else self.system.topology.n_rb_dihedrals,
            "n_charged_particles": int(np.count_nonzero(self.system.charges)),
            "total_charge": float(np.sum(self.system.charges)),
            "potential_parameters": _potential_parameters(self.potential),
            "pressure_tensor_sampled": self.sample_pressure_tensor,
        }
        if save_trajectory_every:
            metadata["trajectory_interval"] = save_trajectory_every * self.dt
        metadata["unwrapped_trajectory_saved"] = bool(save_unwrapped_trajectory)
        if stream_writer is not None:
            metadata["trajectory_storage"] = "npy_memmap"
            metadata["trajectory_path"] = str(stream_writer.path)
            import mdkit

            stream_writer.close(
                metadata={
                    "mdkit_version": mdkit.__version__,
                    "dt": self.dt,
                    "box_size": box_metadata,
                    "box_matrix": self.system.box_matrix.tolist(),
                    "trajectory_interval": save_trajectory_every * self.dt,
                    "unwrapped_trajectory_saved": bool(save_unwrapped_trajectory),
                }
            )
        metadata.update(self.integrator.metadata())
        if self.barostat is not None:
            metadata.update(self.barostat.metadata())
            metadata["barostat_attempts"] = self.barostat.attempts
            metadata["barostat_accepted"] = self.barostat.accepted
            metadata["barostat_acceptance_rate"] = self.barostat.acceptance_rate

        return SimulationResult(
            time=t,
            kinetic=k,
            potential=u,
            temperature=temp,
            pressure=p,
            momentum=mom,
            trajectory=(
                stream_writer.positions if stream_writer is not None
                else (None if frames is None else np.array(frames))
            ),
            metadata=metadata,
            velocities=(
                stream_writer.velocities if stream_writer is not None
                else (None if vel_frames is None else np.array(vel_frames))
            ),
            frame_times=(
                stream_writer.frame_times if stream_writer is not None
                else (None if frame_times is None else np.array(frame_times))
            ),
            unwrapped_trajectory=(
                stream_writer.unwrapped if stream_writer is not None
                else (None if unwrapped_frames is None else np.array(unwrapped_frames))
            ),
            volumes=volumes,
            pressure_tensor=pressure_tensor_series,
            extended_energy=extended_energy_series,
            box_matrices=box_matrix_series,
        )
