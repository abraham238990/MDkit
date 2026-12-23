"""Memory-mapped trajectory writing and reopening helpers.

The on-disk representation consists of ordinary ``.npy`` arrays and a JSON
sidecar. Frames are appended incrementally; readers can reopen the arrays with
``mmap_mode='r'`` without loading the complete trajectory into RAM.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _validate_frame(name, values, expected_shape):
    array = np.asarray(values, dtype=float)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


class StreamingTrajectoryWriter:
    """Write trajectory frames incrementally to NumPy memory-mapped files.

    The writer has a fixed frame count because ``.npy`` memory maps require a
    known shape. A complete sidecar is written only after every declared frame
    has been appended. ``abort`` records an incomplete sidecar so readers do
    not mistake a partial trajectory for a finished simulation.
    """

    def __init__(
        self,
        path,
        n_frames: int,
        n_particles: int,
        dim: int,
        *,
        save_velocities: bool = False,
        save_unwrapped: bool = False,
    ):
        self.path = Path(path)
        if self.path.suffix.lower() != ".npy":
            self.path = self.path.with_suffix(".npy")
        self.path.parent.mkdir(parents=True, exist_ok=True)

        dimensions = (n_frames, n_particles, dim)
        if any(not isinstance(value, (int, np.integer)) for value in dimensions):
            raise ValueError("trajectory dimensions must be integers")
        self.n_frames, self.n_particles, self.dim = map(int, dimensions)
        if self.n_frames < 1 or self.n_particles < 1 or self.dim not in (2, 3):
            raise ValueError("invalid trajectory dimensions")

        self.positions = np.lib.format.open_memmap(
            self.path,
            mode="w+",
            dtype=np.float64,
            shape=(self.n_frames, self.n_particles, self.dim),
        )
        self.velocities = None
        self.unwrapped = None
        self.frame_times = np.lib.format.open_memmap(
            self._member_path("times"),
            mode="w+",
            dtype=np.float64,
            shape=(self.n_frames,),
        )
        if save_velocities:
            self.velocities = np.lib.format.open_memmap(
                self._member_path("velocities"),
                mode="w+",
                dtype=np.float64,
                shape=(self.n_frames, self.n_particles, self.dim),
            )
        if save_unwrapped:
            self.unwrapped = np.lib.format.open_memmap(
                self._member_path("unwrapped"),
                mode="w+",
                dtype=np.float64,
                shape=(self.n_frames, self.n_particles, self.dim),
            )
        self.index = 0
        self._closed = False
        self._aborted = False
        # Write an incomplete marker immediately. If the process exits before
        # close()/abort(), readers must not mistake the preallocated memmap
        # (whose unwritten frames are zero-filled) for a completed trajectory.
        self._write_sidecar(complete=False)

    def _member_path(self, suffix: str) -> Path:
        return self.path.with_name(f"{self.path.stem}_{suffix}.npy")

    def append(self, positions, time, *, velocities=None, unwrapped=None):
        """Append one fully validated frame.

        All inputs are validated before any array is modified, preventing a
        bad optional velocity/unwrapped array from leaving a half-written frame.
        """
        if self._closed:
            raise RuntimeError("trajectory writer is closed")
        if self.index >= self.n_frames:
            raise RuntimeError("more frames were written than declared")
        time = float(time)
        if not np.isfinite(time):
            raise ValueError("frame time must be finite")
        if self.index and time <= float(self.frame_times[self.index - 1]):
            raise ValueError("frame times must be strictly increasing")

        shape = (self.n_particles, self.dim)
        position_frame = _validate_frame("positions", positions, shape)
        velocity_frame = None
        unwrapped_frame = None
        if self.velocities is not None:
            if velocities is None:
                raise ValueError("velocities are required by this trajectory writer")
            velocity_frame = _validate_frame("velocities", velocities, shape)
        elif velocities is not None:
            raise ValueError("this trajectory writer was created without velocities")
        if self.unwrapped is not None:
            if unwrapped is None:
                raise ValueError("unwrapped positions are required by this trajectory writer")
            unwrapped_frame = _validate_frame("unwrapped positions", unwrapped, shape)
        elif unwrapped is not None:
            raise ValueError("this trajectory writer was created without unwrapped positions")

        self.positions[self.index] = position_frame
        self.frame_times[self.index] = time
        if velocity_frame is not None:
            self.velocities[self.index] = velocity_frame
        if unwrapped_frame is not None:
            self.unwrapped[self.index] = unwrapped_frame
        self.index += 1

    def flush(self):
        """Flush all currently written frames to the filesystem."""
        for array in (self.positions, self.velocities, self.unwrapped, self.frame_times):
            if array is not None:
                array.flush()

    @staticmethod
    def _reserved_sidecar_keys() -> set[str]:
        return {
            "format", "complete", "positions", "frame_times", "velocities",
            "unwrapped", "n_frames", "frames_written", "n_particles", "dim",
        }

    def _sidecar_data(self, metadata: dict | None = None, *, complete: bool):
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("trajectory metadata must be a dictionary")
        conflicting = self._reserved_sidecar_keys().intersection(metadata)
        if conflicting:
            names = ", ".join(sorted(conflicting))
            raise ValueError(f"trajectory metadata cannot override reserved fields: {names}")
        return {
            **metadata,
            "format": "MDkit streaming NPY trajectory",
            "complete": bool(complete),
            "positions": self.path.name,
            "frame_times": self._member_path("times").name,
            "velocities": None if self.velocities is None else self._member_path("velocities").name,
            "unwrapped": None if self.unwrapped is None else self._member_path("unwrapped").name,
            "n_frames": self.n_frames,
            "frames_written": self.index,
            "n_particles": self.n_particles,
            "dim": self.dim,
        }

    def _write_sidecar(self, *, metadata: dict | None = None, complete: bool):
        """Atomically replace the sidecar so interruption leaves valid JSON."""
        sidecar = self.path.with_suffix(".json")
        temporary = sidecar.with_name(sidecar.name + ".tmp")
        rendered = json.dumps(self._sidecar_data(metadata, complete=complete), indent=2)
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(sidecar)

    def close(self, *, metadata: dict | None = None):
        """Finalize a complete trajectory and write its JSON sidecar."""
        if self._closed:
            return
        if self.index != self.n_frames:
            raise RuntimeError(
                f"trajectory has {self.index} frames, expected {self.n_frames}; "
                "call abort() to mark a partial trajectory"
            )
        # Validate metadata before flushing or declaring the file complete.
        self._sidecar_data(metadata, complete=True)
        self.flush()
        self._write_sidecar(metadata=metadata, complete=True)
        self._closed = True

    def abort(self, *, reason: str | None = None):
        """Mark an interrupted trajectory incomplete and flush written frames."""
        if self._closed:
            return
        self.flush()
        details = {"abort_reason": reason} if reason else None
        self._write_sidecar(metadata=details, complete=False)
        self._aborted = True
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if not self._closed:
            if exc_type is None and self.index == self.n_frames:
                self.close()
            else:
                self.abort(reason=None if exc_value is None else str(exc_value))
        return False


def _safe_member_path(main: Path, name: str) -> Path:
    """Resolve a sidecar member while forbidding path traversal."""
    if not isinstance(name, str) or not name:
        raise ValueError("invalid trajectory sidecar member name")
    candidate = Path(name)
    if candidate.is_absolute() or candidate.name != name or name in (".", ".."):
        raise ValueError("trajectory sidecar members must be simple file names")
    return main.parent / candidate


def open_streaming_trajectory(path, mmap_mode: str = "r") -> dict:
    """Open a completed streamed trajectory using memory-mapped NumPy arrays.

    The returned mapping contains ``positions``, ``frame_times`` and optional
    ``velocities``/``unwrapped`` arrays, along with their metadata. Incomplete
    trajectories are rejected unless the caller explicitly inspects the files
    outside this helper.
    """
    if mmap_mode not in ("r", "r+", "w+", "c"):
        raise ValueError("mmap_mode must be one of 'r', 'r+', 'w+', or 'c'")
    main = Path(path)
    if main.suffix.lower() != ".npy":
        main = main.with_suffix(".npy")
    sidecar = main.with_suffix(".json")
    if not main.exists():
        raise FileNotFoundError(main)
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if metadata.get("complete") is False:
        raise ValueError(
            f"streamed trajectory is incomplete ({metadata.get('frames_written', 0)} "
            f"of {metadata.get('n_frames', '?')} frames)"
        )
    if metadata.get("complete") is True:
        try:
            declared_frames = int(metadata["n_frames"])
            written_frames = int(metadata["frames_written"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("completed trajectory sidecar has invalid frame counters") from exc
        if declared_frames < 1 or written_frames != declared_frames:
            raise ValueError("completed trajectory sidecar has inconsistent frame counters")

    positions = np.load(main, mmap_mode=mmap_mode, allow_pickle=False)
    if positions.ndim != 3 or positions.shape[2] not in (2, 3):
        raise ValueError("positions file must have shape (n_frames, N, 2 or 3)")
    n_frames, n_particles, dim = positions.shape
    declared = (metadata.get("n_frames"), metadata.get("n_particles"), metadata.get("dim"))
    actual = (n_frames, n_particles, dim)
    if all(value is not None for value in declared) and tuple(map(int, declared)) != actual:
        raise ValueError("trajectory sidecar dimensions do not match the positions file")

    result = {
        "positions": positions,
        "frame_times": None,
        "velocities": None,
        "unwrapped": None,
        "metadata": metadata,
    }
    for field in ("frame_times", "velocities", "unwrapped"):
        name = metadata.get(field)
        if not name:
            continue
        candidate = _safe_member_path(main, name)
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        array = np.load(candidate, mmap_mode=mmap_mode, allow_pickle=False)
        expected = (n_frames,) if field == "frame_times" else actual
        if array.shape != expected:
            raise ValueError(f"{field} file has shape {array.shape}; expected {expected}")
        result[field] = array

    times = result["frame_times"]
    if times is not None:
        if not np.all(np.isfinite(times)) or (n_frames > 1 and np.any(np.diff(times) <= 0)):
            raise ValueError("frame_times must be finite and strictly increasing")
    return result
