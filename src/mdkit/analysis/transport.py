r"""Transport analysis: MSD, VACF and the self-diffusion coefficient.

Two independent routes to the self-diffusion coefficient ``D`` are provided.

Einstein relation (from the mean squared displacement)
    .. math:: D = \lim_{t\to\infty} \frac{\langle |r(t)-r(0)|^2 \rangle}{2\,d\,t}

Green-Kubo relation (from the velocity autocorrelation function)
    .. math:: D = \frac{1}{d}\int_0^\infty \langle v(0)\cdot v(t) \rangle \, dt

where ``d`` is the dimensionality. All quantities are in reduced units.

Practical notes
---------------
* The MSD needs *unwrapped* positions. The engine can now save them directly
  with ``save_unwrapped_trajectory=True``, accumulating displacements every
  integration step. Otherwise :func:`unwrap_trajectory` reconstructs them from
  saved wrapped frames and requires displacements below half a box edge between
  consecutive saved frames.
* Averages use every time origin (sliding window), computed with FFTs, so the
  cost is O(T log T) in the number of frames T.
* Both estimators need a time window (linear regime of the MSD, plateau of the
  running Green-Kubo integral). Always inspect the plots.
* With Langevin (NVT) dynamics the friction perturbs the dynamics, so D then
  refers to the *thermostatted* dynamics. For transport coefficients of the
  Newtonian system, equilibrate with NVT and produce with NVE.
* ``D`` depends on the box size (it grows with 1/L in 3D); no finite-size
  correction is applied.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from mdkit.system.boundary import as_box_matrix, minimum_image, minimum_image_radius

# ----------------------------------------------------------------------------- inputs


def _from_source(source, kind, box_size, frame_interval):
    """Return data and metadata from results, streamed mappings or raw arrays."""
    metadata = {}
    if isinstance(source, dict) and "positions" in source:
        # Mapping returned by open_streaming_trajectory. np.asarray preserves
        # the memmap-backed view when dtype already matches float64.
        metadata = dict(source.get("metadata") or {})
        if kind == "trajectory":
            unwrapped = source.get("unwrapped")
            if unwrapped is not None:
                array = unwrapped
                metadata["trajectory_is_unwrapped"] = True
            else:
                array = source.get("positions")
        else:
            array = source.get("velocities")
        if array is None:
            label = "positions" if kind == "trajectory" else "velocities"
            raise ValueError(f"streamed trajectory does not contain {label}")
        box_size = metadata.get("box_matrix", metadata.get("box_size")) if box_size is None else box_size
        if frame_interval is None:
            frame_interval = metadata.get("trajectory_interval")
            frame_times = source.get("frame_times")
            if frame_times is not None:
                times = np.asarray(frame_times, dtype=float)
                if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)):
                    raise ValueError("streamed frame_times must be a finite 1D array")
                intervals = np.diff(times)
                if np.any(intervals <= 0) or not np.allclose(
                    intervals, intervals[0], rtol=1e-8, atol=1e-12
                ):
                    raise ValueError(
                        "MSD/VACF requires uniformly spaced trajectory frames; "
                        "resample the data or provide a suitable uniform series"
                    )
                frame_interval = float(intervals[0])
    elif hasattr(source, "trajectory") and hasattr(source, "metadata"):
        metadata = dict(source.metadata)
        if kind == "trajectory" and getattr(source, "unwrapped_trajectory", None) is not None:
            array = source.unwrapped_trajectory
            metadata["trajectory_is_unwrapped"] = True
        else:
            array = source.trajectory if kind == "trajectory" else source.velocities
        if array is None:
            if kind == "trajectory":
                raise ValueError(
                    "this result has no trajectory; run with save_trajectory_every=..."
                )
            raise ValueError(
                "this result has no saved velocities; run with save_trajectory_every=... "
                "and save_velocities=True"
            )
        box_size = metadata.get("box_matrix", metadata.get("box_size")) if box_size is None else box_size
        frame_interval = (
            metadata.get("trajectory_interval") if frame_interval is None else frame_interval
        )
    else:
        array = source

    array = np.asarray(array, dtype=float)
    if array.ndim != 3 or array.shape[2] not in (2, 3):
        raise ValueError("expected an array of shape (n_frames, N, dim) with dim = 2 or 3")
    if array.shape[0] < 3:
        raise ValueError("at least 3 frames are required")
    # Check mapped trajectories in frame blocks, avoiding a trajectory-sized
    # temporary boolean array when the source is backed by a large .npy file.
    for start in range(0, array.shape[0], 256):
        if not np.all(np.isfinite(array[start : start + 256])):
            raise ValueError("the data contain non-finite values")
    if frame_interval is None or not np.isfinite(frame_interval) or frame_interval <= 0:
        raise ValueError(
            "frame_interval (time between saved frames) is required and must be positive"
        )
    if kind == "trajectory":
        if box_size is None:
            raise ValueError("box_size (or box_matrix) is required for a wrapped trajectory")
        as_box_matrix(box_size, array.shape[2])
    return array, box_size, float(frame_interval), metadata


def _max_lag(n_frames, max_lag):
    if max_lag is None:
        return n_frames // 2
    if not isinstance(max_lag, (int, np.integer)) or not 1 <= max_lag < n_frames:
        raise ValueError("max_lag must be an integer with 1 <= max_lag < n_frames")
    return int(max_lag)


def _weights(masses, n):
    if masses is None:
        return np.full(n, 1.0 / n)
    masses = np.asarray(masses, dtype=float)
    if masses.shape != (n,) or np.any(masses <= 0):
        raise ValueError("masses must be a positive array of shape (N,)")
    return masses / masses.sum()


def _remove_com(array, masses):
    n = array.shape[1]
    if n < 2:
        raise ValueError("remove_com=True needs at least 2 particles; pass remove_com=False")
    w = _weights(masses, n)
    return array - np.einsum("n,tnd->td", w, array)[:, None, :]


# ------------------------------------------------------------------------------- MSD


def unwrap_trajectory(trajectory, box_size: float, *, warn: bool = True) -> np.ndarray:
    """Rebuild continuous (unwrapped) positions from wrapped periodic frames.

    Each frame-to-frame displacement is mapped with the minimum image
    convention and accumulated. This is only unambiguous if no particle moves
    farther than the unique-image radius between consecutive frames. A warning
    is issued once a step exceeds half that radius.
    """
    traj = np.asarray(trajectory, dtype=float)
    if traj.ndim != 3:
        raise ValueError("trajectory must have shape (n_frames, N, dim)")
    as_box_matrix(box_size, traj.shape[2])
    steps = minimum_image(np.diff(traj, axis=0), box_size)
    warning_threshold = 0.5 * minimum_image_radius(box_size, traj.shape[2])
    if warn and steps.size and np.max(np.linalg.norm(steps, axis=-1)) > warning_threshold:
        warnings.warn(
            "a particle moved more than half the unique-image radius (box_size/4 for "
            "cubic cells) between consecutive frames; unwrapping may be unreliable. "
            "Save frames more often.",
            stacklevel=2,
        )
    out = np.empty_like(traj)
    out[0] = traj[0]
    out[1:] = traj[0] + np.cumsum(steps, axis=0)
    return out


def _msd_per_particle_fft(r, max_lag, com_displacement=None, chunk_elements=4_000_000):
    """FFT MSD with particle-block copies, preserving out-of-core inputs."""
    t_frames, n, d = r.shape
    lags = np.arange(t_frames)
    out = np.empty((max_lag + 1, n))
    chunk = max(1, chunk_elements // (2 * t_frames * d))
    origin = np.asarray(r[0], dtype=float)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        # Only this particle block is materialized; r may be a disk-backed memmap.
        rc = np.array(r[:, start:stop, :], dtype=float, copy=True)
        rc -= origin[None, start:stop, :]
        if com_displacement is not None:
            rc -= com_displacement[:, None, :]
        r2 = np.einsum("tnd,tnd->tn", rc, rc)
        prefix = np.concatenate([np.zeros((1, r2.shape[1])), np.cumsum(r2, axis=0)])
        s1 = (prefix[t_frames - lags] + prefix[t_frames] - prefix[lags]) / (t_frames - lags)[
            :, None
        ]
        spec = np.fft.rfft(rc, n=2 * t_frames, axis=0)
        acf = np.fft.irfft(spec * np.conj(spec), n=2 * t_frames, axis=0)[:t_frames]
        s2 = acf.sum(axis=2) / (t_frames - lags)[:, None]
        out[:, start:stop] = (s1 - 2.0 * s2)[: max_lag + 1]
    return np.maximum(out, 0.0)


def _msd_per_particle_direct(r, max_lag, com_displacement=None):
    t_frames, n, d = r.shape
    out = np.empty((max_lag + 1, n))
    chunk = max(1, 4_000_000 // max(1, t_frames * d))
    origin = np.asarray(r[0], dtype=float)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        rc = np.array(r[:, start:stop, :], dtype=float, copy=True)
        rc -= origin[None, start:stop, :]
        if com_displacement is not None:
            rc -= com_displacement[:, None, :]
        for lag in range(max_lag + 1):
            diff = rc[lag:] - rc[: t_frames - lag]
            out[lag, start:stop] = np.einsum("tnd,tnd->tn", diff, diff).mean(axis=0)
    return out


def mean_squared_displacement(
    source,
    *,
    box_size: float | None = None,
    frame_interval: float | None = None,
    max_lag: int | None = None,
    unwrap: bool = True,
    remove_com: bool = True,
    masses=None,
    per_particle: bool = False,
    method: str = "fft",
):
    r"""Mean squared displacement averaged over particles and time origins.

    .. math:: \mathrm{MSD}(\tau) = \langle |r_i(t+\tau) - r_i(t)|^2 \rangle_{i,t}

    Parameters
    ----------
    source : :class:`~mdkit.simulation.engine.SimulationResult` (with a saved
        trajectory) or an array of shape ``(n_frames, N, dim)``.
    box_size, frame_interval : required for raw arrays; read from the result
        metadata otherwise.
    max_lag : largest lag, in frames (default ``n_frames // 2``, beyond which the
        statistics degrade quickly).
    unwrap : rebuild continuous positions from periodic frames (default). Pass
        ``False`` if the array is already unwrapped.
    remove_com : subtract the (mass-weighted) center-of-mass displacement.
        Needed for Langevin dynamics, whose independent noise makes the center
        of mass diffuse; harmless for NVE with zero total momentum.
    per_particle : also return the time-averaged MSD of every particle,
        shape ``(max_lag + 1, N)``.
    method : ``"fft"`` (default, O(T log T)) or ``"direct"`` (O(T^2), reference).

    Returns
    -------
    time, msd  (and ``msd_per_particle`` if requested)
    """
    r, box, dt_frame, metadata = _from_source(
        source, "trajectory", box_size, frame_interval
    )
    lag = _max_lag(r.shape[0], max_lag)
    if method not in ("fft", "direct"):
        raise ValueError("method must be 'fft' or 'direct'")

    if unwrap and not metadata.get("trajectory_is_unwrapped", False):
        r = unwrap_trajectory(r, box)
    com_displacement = None
    if remove_com:
        if r.shape[1] < 2:
            raise ValueError("remove_com=True needs at least 2 particles; pass remove_com=False")
        weights = _weights(masses, r.shape[1])
        com = np.einsum("n,tnd->td", weights, r)
        com_displacement = com - com[0]

    fn = _msd_per_particle_fft if method == "fft" else _msd_per_particle_direct
    per = fn(r, lag, com_displacement=com_displacement)
    time = np.arange(lag + 1) * dt_frame
    msd = per.mean(axis=1)
    return (time, msd, per) if per_particle else (time, msd)


# ------------------------------------------------------------------------------ VACF


def velocity_autocorrelation(
    source,
    *,
    frame_interval: float | None = None,
    max_lag: int | None = None,
    normalize: bool = False,
    remove_com: bool = True,
    masses=None,
    per_particle: bool = False,
):
    r"""Velocity autocorrelation function averaged over particles and time origins.

    .. math:: C(\tau) = \langle v_i(t)\cdot v_i(t+\tau) \rangle_{i,t}

    so that ``C(0) = <v^2> = dim * T`` at equilibrium. With ``normalize=True``
    the function is divided by ``C(0)``.

    ``source`` is a :class:`~mdkit.simulation.engine.SimulationResult` run with
    ``save_velocities=True``, or an array ``(n_frames, N, dim)`` (then
    ``frame_interval`` is required). See :func:`mean_squared_displacement` for
    ``max_lag``, ``remove_com`` and ``per_particle``.
    """
    v, _, dt_frame, _ = _from_source(source, "velocities", None, frame_interval)
    t_frames, n, d = v.shape
    lag = _max_lag(t_frames, max_lag)
    com_velocity = None
    if remove_com:
        if n < 2:
            raise ValueError("remove_com=True needs at least 2 particles; pass remove_com=False")
        weights = _weights(masses, n)
        com_velocity = np.einsum("n,tnd->td", weights, v)

    lags = np.arange(t_frames)
    per_full = np.empty((lag + 1, n))
    chunk = max(1, 4_000_000 // (2 * t_frames * d))
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        vc = np.array(v[:, start:stop, :], dtype=float, copy=True)
        if com_velocity is not None:
            vc -= com_velocity[:, None, :]
        spec = np.fft.rfft(vc, n=2 * t_frames, axis=0)
        acf = np.fft.irfft(spec * np.conj(spec), n=2 * t_frames, axis=0)[:t_frames]
        per_full[:, start:stop] = (acf.sum(axis=2) / (t_frames - lags)[:, None])[
            : lag + 1
        ]

    time = np.arange(lag + 1) * dt_frame
    vacf = per_full.mean(axis=1)
    if normalize:
        norm = vacf[0]
        if norm <= 0:
            raise ValueError("C(0) is not positive; cannot normalize")
        vacf = vacf / norm
        per_full = per_full / norm
    return (time, vacf, per_full) if per_particle else (time, vacf)


def green_kubo_running_integral(time, vacf, dim: int) -> np.ndarray:
    """Running Green-Kubo integral ``D(t) = (1/dim) * int_0^t C(s) ds`` (trapezoid rule)."""
    time = np.asarray(time, dtype=float)
    vacf = np.asarray(vacf, dtype=float)
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    if vacf.shape[0] != time.shape[0]:
        raise ValueError("time and vacf must have the same length")
    steps = 0.5 * (vacf[1:] + vacf[:-1]) * np.diff(time)[(slice(None),) + (None,) * (vacf.ndim - 1)]
    out = np.concatenate([np.zeros((1,) + vacf.shape[1:]), np.cumsum(steps, axis=0)])
    return out / dim


# ------------------------------------------------------------------------- diffusion


@dataclass(frozen=True)
class DiffusionEstimate:
    """Self-diffusion coefficient with the analysis that produced it.

    ``error`` is the standard error of the mean over particles (the particles
    are treated as independent replicas), which neglects collective
    correlations and therefore tends to be optimistic. ``None`` if unavailable.
    """

    value: float
    error: float | None
    method: str
    dim: int
    window: tuple
    details: dict = field(default_factory=dict)

    def __float__(self) -> float:
        return float(self.value)

    def __str__(self) -> str:
        err = "" if self.error is None else f" ± {self.error:.2g}"
        lo, hi = self.window
        return f"D* = {self.value:.4g}{err}  ({self.method}, t* in [{lo:.3g}, {hi:.3g}])"


def _select_window(time, window, default=(0.3, 0.7)):
    t_end = float(time[-1])
    lo, hi = (default[0] * t_end, default[1] * t_end) if window is None else window
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError("window must be (t_min, t_max) with t_min < t_max")
    mask = (time >= lo) & (time <= hi)
    if mask.sum() < 3:
        raise ValueError(
            f"window [{lo:.3g}, {hi:.3g}] contains fewer than 3 points "
            f"(available time range 0 to {t_end:.3g})"
        )
    return mask, (float(lo), float(hi))


def diffusion_from_msd(
    time, msd, dim: int, window=None, per_particle_msd=None
) -> DiffusionEstimate:
    """Einstein relation: fit ``MSD = a + b t`` in a window and return ``D = b / (2 dim)``.

    ``window = (t_min, t_max)`` should lie in the linear (diffusive) regime;
    the default is 30 % to 70 % of the available time. ``details['slope_ratio']``
    compares the MSD slope in the second and in the first half of the window
    (1 for a straight line); a warning is issued if it falls outside
    [0.8, 1.25], which means the window is not in the linear (diffusive) regime.
    """
    time = np.asarray(time, dtype=float)
    msd = np.asarray(msd, dtype=float)
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    mask, win = _select_window(time, window)
    t = time[mask]
    design = np.column_stack([np.ones_like(t), t])

    coef, *_ = np.linalg.lstsq(design, msd[mask], rcond=None)
    slope = coef[1]
    resid = msd[mask] - design @ coef
    ss_tot = np.sum((msd[mask] - msd[mask].mean()) ** 2)
    r2 = 1.0 - np.sum(resid**2) / ss_tot if ss_tot > 0 else 1.0

    half = t.size // 2
    slope_first = np.polyfit(t[: half + 1], msd[mask][: half + 1], 1)[0]
    slope_second = np.polyfit(t[half:], msd[mask][half:], 1)[0]
    slope_ratio = float(slope_second / slope_first) if slope_first > 0 else float("nan")
    if not 0.8 <= slope_ratio <= 1.25:
        warnings.warn(
            f"the MSD is not linear in the window (slope ratio {slope_ratio:.2f}, expected "
            "about 1); adjust `window` to the diffusive regime or run longer.",
            stacklevel=2,
        )

    error, error_kind = None, None
    if per_particle_msd is not None:
        pp = np.asarray(per_particle_msd, dtype=float)[mask]
        if pp.ndim == 2 and pp.shape[1] > 1:
            coefs, *_ = np.linalg.lstsq(design, pp, rcond=None)
            d_i = coefs[1] / (2.0 * dim)
            error = float(np.std(d_i, ddof=1) / np.sqrt(d_i.size))
            error_kind = "sem_over_particles"
    if error is None and t.size > 2:
        s2 = np.sum(resid**2) / (t.size - 2)
        error = float(np.sqrt(s2 / np.sum((t - t.mean()) ** 2)) / (2.0 * dim))
        error_kind = "ols_slope"

    return DiffusionEstimate(
        value=float(slope / (2.0 * dim)),
        error=error,
        method="einstein-msd",
        dim=dim,
        window=win,
        details={
            "intercept": float(coef[0]),
            "slope_ratio": slope_ratio,
            "r2": float(r2),
            "n_points": int(t.size),
            "error_kind": error_kind,
        },
    )


def diffusion_from_vacf(
    time, vacf, dim: int, window=None, per_particle_vacf=None
) -> DiffusionEstimate:
    """Green-Kubo: average the running integral ``(1/dim) int C(t) dt`` over a plateau window.

    The default window is 30 % to 70 % of the available time; use
    :func:`green_kubo_running_integral` (and ``plot_green_kubo_integral``) to
    choose it. ``details['plateau_std']`` is the standard deviation of the
    running integral inside the window (a plateau should be flat).
    """
    time = np.asarray(time, dtype=float)
    vacf = np.asarray(vacf, dtype=float)
    mask, win = _select_window(time, window)
    running = green_kubo_running_integral(time, vacf, dim)
    plateau = running[mask]

    error, error_kind = None, None
    if per_particle_vacf is not None:
        pp = np.asarray(per_particle_vacf, dtype=float)
        if pp.ndim == 2 and pp.shape[1] > 1:
            d_i = green_kubo_running_integral(time, pp, dim)[mask].mean(axis=0)
            error = float(np.std(d_i, ddof=1) / np.sqrt(d_i.size))
            error_kind = "sem_over_particles"

    return DiffusionEstimate(
        value=float(plateau.mean()),
        error=error,
        method="green-kubo",
        dim=dim,
        window=win,
        details={
            "plateau_std": float(plateau.std()),
            "n_points": int(plateau.size),
            "error_kind": error_kind,
        },
    )


def diffusion_coefficient(
    source,
    method: str = "msd",
    *,
    window=None,
    max_lag: int | None = None,
    box_size: float | None = None,
    frame_interval: float | None = None,
    remove_com: bool = True,
    masses=None,
    warn_thermostat: bool = True,
):
    """Self-diffusion coefficient from a simulation result (or raw arrays).

    Parameters
    ----------
    method : ``"msd"`` (Einstein), ``"green-kubo"`` (VACF) or ``"both"``, which
        returns a dict with both estimates.
    window : ``(t_min, t_max)`` in reduced time, see :func:`diffusion_from_msd`.

    For ``"msd"`` the result needs a saved trajectory; for ``"green-kubo"`` it
    needs saved velocities (``save_trajectory_every=...``,
    ``save_velocities=True``).
    """
    key = method.lower().replace("_", "-")
    if key not in ("msd", "green-kubo", "gk", "both"):
        raise ValueError("method must be 'msd', 'green-kubo' or 'both'")

    metadata = getattr(source, "metadata", {}) or {}
    if warn_thermostat and metadata.get("ensemble") == "NVT":
        warnings.warn(
            "this trajectory comes from thermostatted (NVT) dynamics; the friction perturbs "
            "transport coefficients. For Newtonian diffusion, produce with NVE.",
            stacklevel=2,
        )

    out = {}
    if key in ("msd", "both"):
        t, msd, per = mean_squared_displacement(
            source,
            box_size=box_size,
            frame_interval=frame_interval,
            max_lag=max_lag,
            remove_com=remove_com,
            masses=masses,
            per_particle=True,
        )
        dim = _from_source(source, "trajectory", box_size, frame_interval)[0].shape[2]
        out["msd"] = diffusion_from_msd(t, msd, dim, window=window, per_particle_msd=per)
    if key in ("green-kubo", "gk", "both"):
        t, c, per = velocity_autocorrelation(
            source,
            frame_interval=frame_interval,
            max_lag=max_lag,
            remove_com=remove_com,
            masses=masses,
            per_particle=True,
        )
        dim = _from_source(source, "velocities", None, frame_interval)[0].shape[2]
        out["green_kubo"] = diffusion_from_vacf(t, c, dim, window=window, per_particle_vacf=per)
    return out if key == "both" else next(iter(out.values()))

# ---------------------------------------------------------------- collective Green-Kubo transport


def green_kubo_autocorrelation(values, *, max_lag=None, center=True, component_average=False):
    """FFT autocorrelation of a sampled vector/tensor observable.

    ``values`` must have shape ``(n_frames, ...)``. The function computes the
    time-origin-averaged autocorrelation with an FFT and divides each lag by
    its number of valid time origins. Trailing dimensions are treated as
    independent components and summed (or averaged when requested).

    This helper is useful for microscopic fluxes and stress tensors collected
    by an external sampler. It does not infer fluxes from positions alone.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim < 2 or array.shape[0] < 3:
        raise ValueError("values must have shape (at least 3 frames, ...)")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    n_frames = array.shape[0]
    if max_lag is None:
        lag = n_frames // 2
    else:
        lag = _max_lag(n_frames, max_lag)
    flat = array.reshape(n_frames, -1).copy()
    if center:
        flat -= flat.mean(axis=0, keepdims=True)
    spectrum = np.fft.rfft(flat, n=2 * n_frames, axis=0)
    correlation = np.fft.irfft(
        np.conjugate(spectrum) * spectrum, n=2 * n_frames, axis=0
    )[: lag + 1]
    correlation /= (n_frames - np.arange(lag + 1))[:, None]
    result = correlation.sum(axis=1)
    if component_average:
        result /= flat.shape[1]
    return np.arange(lag + 1), result


def _running_green_kubo(values, frame_interval, prefactor, max_lag, component_average):
    lag, correlation = green_kubo_autocorrelation(
        values,
        max_lag=max_lag,
        center=True,
        component_average=component_average,
    )
    time = lag.astype(float) * float(frame_interval)
    integral = np.zeros_like(correlation)
    if correlation.size > 1:
        integral[1:] = np.cumsum(
            0.5 * (correlation[1:] + correlation[:-1]) * float(frame_interval)
        )
    return time, float(prefactor) * integral


def viscosity_from_stress(
    stress,
    *,
    frame_interval: float,
    volume: float,
    temperature: float,
    boltzmann_constant: float = 1.0,
    max_lag: int | None = None,
):
    r"""Shear viscosity from the Green-Kubo stress autocorrelation.

    Parameters
    ----------
    stress : array, shape (T, dim, dim) or (T, n_shear_components)
        Intensive microscopic pressure/stress tensor samples. For a tensor,
        the unique off-diagonal components are used (xy, xz, yz in 3D).
        The prefactor is ``V / (k_B T)`` for this intensive-stress convention.
    frame_interval, volume, temperature : sampling interval and thermodynamic
        state in the same unit convention as the stress samples.
    boltzmann_constant : k_B in that unit convention.
    max_lag : maximum lag in frames; defaults to T//2.

    Returns ``(time, running_viscosity)``. The long-time plateau, not the last
    point automatically, is the estimate; inspect convergence and use block
    averaging for uncertainties.
    """
    values = np.asarray(stress, dtype=float)
    if values.ndim == 3 and values.shape[1] == values.shape[2] and values.shape[1] in (2, 3):
        components = [values[:, i, j] for i in range(values.shape[1]) for j in range(i + 1, values.shape[1])]
        values = np.stack(components, axis=1)
    elif values.ndim != 2:
        raise ValueError("stress must have shape (T, dim, dim) or (T, n_components)")
    if values.shape[1] < 1:
        raise ValueError("at least one off-diagonal stress component is required")
    if not np.isfinite(frame_interval) or frame_interval <= 0:
        raise ValueError("frame_interval must be finite and positive")
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("volume must be finite and positive")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(boltzmann_constant) or boltzmann_constant <= 0:
        raise ValueError("boltzmann_constant must be finite and positive")
    prefactor = volume / (boltzmann_constant * temperature)
    return _running_green_kubo(values, frame_interval, prefactor, max_lag, True)


def thermal_conductivity_from_heat_flux(
    heat_flux,
    *,
    frame_interval: float,
    volume: float,
    temperature: float,
    boltzmann_constant: float = 1.0,
    max_lag: int | None = None,
):
    r"""Thermal conductivity from the Green-Kubo heat-flux autocorrelation.

    ``heat_flux`` has shape ``(T, dim)`` and must contain the microscopic
    extensive heat-current vector (not a flux density). The Green-Kubo
    prefactor is ``1 / (k_B T^2 V)`` for this extensive-current convention.
    Returns ``(time, running_conductivity)`` in the supplied consistent unit system.

    The estimator requires a suitable microscopic heat-flux definition for the
    chosen force field, sufficient sampling, and careful treatment of
    constraints/long-range electrostatics. MDkit does not yet construct the
    heat current automatically from its potential components.
    """
    values = np.asarray(heat_flux, dtype=float)
    if values.ndim != 2 or values.shape[1] not in (2, 3):
        raise ValueError("heat_flux must have shape (T, 2) or (T, 3)")
    if not np.isfinite(frame_interval) or frame_interval <= 0:
        raise ValueError("frame_interval must be finite and positive")
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("volume must be finite and positive")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(boltzmann_constant) or boltzmann_constant <= 0:
        raise ValueError("boltzmann_constant must be finite and positive")
    prefactor = 1.0 / (boltzmann_constant * temperature**2 * volume)
    return _running_green_kubo(values, frame_interval, prefactor, max_lag, False)
