"""Persistent, restartable checkpoints for real-time propagation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np

_FORMAT_NAME = "grid-tdse-real-time-checkpoint"
_FORMAT_VERSION = 4
_DENSE_FORMAT_VERSION = 3
_SUPPORTED_FORMAT_VERSIONS = {1, 2, 3, 4}


@dataclass(frozen=True)
class RealTimeCheckpointSegment:
    """One uninterrupted propagation stage stored in a checkpoint."""

    initial_time: float
    target_final_time: float
    requested_time_step: float
    time_step: float
    checkpoint_interval: int | None
    initial_norm: float
    times: np.ndarray
    norms: np.ndarray
    linear_iterations: np.ndarray
    linear_residual_norms: np.ndarray
    samples: dict[str, np.ndarray]
    integrator: dict[str, Any]
    dynamics: dict[str, Any]
    krylov_operator_calls: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    krylov_accepted_substeps: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    krylov_rejected_substeps: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    krylov_refinement_depths: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    krylov_dimensions: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    krylov_error_estimates: np.ndarray = field(default_factory=lambda: np.empty(0))
    step_wall_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    sample_intervals: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        initial_time = _finite_real(self.initial_time, "segment initial time")
        target_final_time = _finite_real(
            self.target_final_time,
            "segment target final time",
        )
        requested_time_step = _positive_real(
            self.requested_time_step,
            "segment requested time step",
        )
        time_step = _positive_real(self.time_step, "segment time step")
        checkpoint_interval = _optional_positive_integer(
            self.checkpoint_interval,
            "segment checkpoint interval",
        )
        initial_norm = _nonnegative_real(
            self.initial_norm,
            "segment initial norm",
        )
        if target_final_time <= initial_time:
            raise ValueError(
                "checkpoint segment target final time must exceed its initial time"
            )

        times = _finite_real_array(self.times, "segment times", ndim=1)
        norms = _finite_real_array(self.norms, "segment norms", ndim=1)
        iterations = np.asarray(self.linear_iterations)
        residuals = _finite_real_array(
            self.linear_residual_norms,
            "segment linear residual norms",
            ndim=1,
        )
        integer_diagnostics = {
            "krylov_operator_calls": np.asarray(self.krylov_operator_calls),
            "krylov_accepted_substeps": np.asarray(self.krylov_accepted_substeps),
            "krylov_rejected_substeps": np.asarray(self.krylov_rejected_substeps),
            "krylov_refinement_depths": np.asarray(self.krylov_refinement_depths),
            "krylov_dimensions": np.asarray(self.krylov_dimensions),
        }
        n_steps = times.size - 1
        integer_diagnostics = {
            name: (
                np.zeros(n_steps, dtype=int) if values.size == 0 and n_steps else values
            )
            for name, values in integer_diagnostics.items()
        }
        raw_krylov_errors = np.asarray(self.krylov_error_estimates)
        if raw_krylov_errors.size == 0 and n_steps:
            raw_krylov_errors = np.zeros(n_steps)
        krylov_errors = _finite_real_array(
            raw_krylov_errors,
            "segment Krylov error estimates",
            ndim=1,
        )
        raw_step_wall_times = np.asarray(self.step_wall_times)
        if raw_step_wall_times.size == 0 and n_steps:
            raw_step_wall_times = np.zeros(n_steps)
        step_wall_times = _finite_real_array(
            raw_step_wall_times,
            "segment step wall times",
            ndim=1,
        )
        if times.size == 0:
            raise ValueError("checkpoint segment must contain an initial time")
        if norms.shape != times.shape:
            raise ValueError("checkpoint segment norms must match its times")
        if iterations.ndim != 1 or iterations.size != times.size - 1:
            raise ValueError(
                "checkpoint segment linear iterations must contain one value "
                "per completed step"
            )
        if not np.issubdtype(iterations.dtype, np.integer):
            raise TypeError("checkpoint segment linear iterations must be integers")
        if np.any(iterations < 0):
            raise ValueError(
                "checkpoint segment linear iterations must be non-negative"
            )
        if residuals.size != times.size - 1:
            raise ValueError(
                "checkpoint segment linear residuals must contain one value per "
                "completed step"
            )
        for name, values in integer_diagnostics.items():
            if values.ndim != 1 or values.size != times.size - 1:
                raise ValueError(
                    f"segment {name} must contain one value per completed step"
                )
            if not np.issubdtype(values.dtype, np.integer):
                raise TypeError(f"segment {name} must contain integers")
            if np.any(values < 0):
                raise ValueError(f"segment {name} must be non-negative")
        if krylov_errors.size != times.size - 1:
            raise ValueError(
                "segment Krylov error estimates must contain one value per "
                "completed step"
            )
        if step_wall_times.size != times.size - 1:
            raise ValueError(
                "segment step wall times must contain one value per completed " "step"
            )
        if np.any(norms < 0.0):
            raise ValueError("checkpoint segment norms must be non-negative")
        if np.any(residuals < 0.0):
            raise ValueError(
                "checkpoint segment linear residual norms must be non-negative"
            )
        if np.any(krylov_errors < 0.0):
            raise ValueError(
                "checkpoint segment Krylov error estimates must be non-negative"
            )
        if np.any(step_wall_times < 0.0):
            raise ValueError("checkpoint step wall times must be non-negative")
        if not np.all(np.diff(times) > 0.0):
            raise ValueError("checkpoint segment times must be strictly increasing")
        time_scale = max(
            1.0,
            abs(initial_time),
            abs(target_final_time),
            times.size * time_step,
        )
        time_tolerance = 64.0 * np.finfo(float).eps * time_scale
        expected_times = initial_time + time_step * np.arange(times.size)
        if not np.allclose(
            times,
            expected_times,
            rtol=0.0,
            atol=time_tolerance,
        ):
            raise ValueError(
                "checkpoint segment times are inconsistent with its time step"
            )
        if not np.isclose(
            times[0], initial_time, rtol=0.0, atol=time_tolerance
        ):
            raise ValueError("checkpoint segment initial time is inconsistent")
        if times[-1] > target_final_time + time_tolerance:
            raise ValueError("checkpoint segment extends beyond its target final time")

        intervals = _validated_sample_intervals(self.sample_intervals, self.samples)
        include_final = _segment_complete(
            float(times[-1]), target_final_time, initial_time, time_step, n_steps
        )
        checked_samples = {}
        for name, values in self.samples.items():
            if not isinstance(name, str) or not name:
                raise ValueError("checkpoint sample names must be nonempty strings")
            sample = _finite_array(values, f"checkpoint sample {name!r}")
            stride = intervals.get(name, 1)
            expected_count = n_steps // stride + 1
            if include_final and n_steps % stride:
                expected_count += 1
            if sample.ndim == 0 or sample.shape[0] != expected_count:
                raise ValueError(
                    f"checkpoint sample {name!r} must have one value per "
                    "scheduled sample time"
                )
            checked_samples[name] = _read_only_copy(sample)

        object.__setattr__(self, "times", _read_only_copy(times))
        object.__setattr__(self, "norms", _read_only_copy(norms))
        object.__setattr__(self, "linear_iterations", _read_only_copy(iterations))
        object.__setattr__(
            self,
            "linear_residual_norms",
            _read_only_copy(residuals),
        )
        for name, values in integer_diagnostics.items():
            object.__setattr__(self, name, _read_only_copy(values))
        object.__setattr__(
            self,
            "krylov_error_estimates",
            _read_only_copy(krylov_errors),
        )
        object.__setattr__(
            self,
            "step_wall_times",
            _read_only_copy(step_wall_times),
        )
        object.__setattr__(self, "samples", checked_samples)
        object.__setattr__(self, "sample_intervals", intervals)
        object.__setattr__(self, "initial_time", initial_time)
        object.__setattr__(self, "target_final_time", target_final_time)
        object.__setattr__(self, "requested_time_step", requested_time_step)
        object.__setattr__(self, "time_step", time_step)
        object.__setattr__(self, "checkpoint_interval", checkpoint_interval)
        object.__setattr__(self, "initial_norm", initial_norm)
        object.__setattr__(
            self,
            "integrator",
            _json_mapping(self.integrator, "integrator metadata"),
        )
        object.__setattr__(
            self,
            "dynamics",
            _json_mapping(self.dynamics, "dynamics metadata"),
        )

    @property
    def n_steps(self) -> int:
        """Number of completed steps in this segment."""

        return self.times.size - 1

    @property
    def current_time(self) -> float:
        """Time of the stored state at the end of this segment."""

        return float(self.times[-1])

    @property
    def complete(self) -> bool:
        """Whether this segment reached its requested target final time."""

        return _segment_complete(
            self.current_time,
            self.target_final_time,
            self.initial_time,
            self.time_step,
            self.n_steps,
        )

    def sample_steps(self, name: str) -> np.ndarray:
        """Return segment step indices for the stored samples of one observable."""

        if name not in self.samples:
            raise KeyError(name)
        return _sample_steps(
            self.n_steps, self.sample_intervals.get(name, 1), self.complete
        )

    def sample_times(self, name: str) -> np.ndarray:
        """Return physical times for the stored samples of one observable."""

        return self.times[self.sample_steps(name)]


@dataclass(frozen=True)
class RealTimeCheckpoint:
    """Stored state, propagation segments, and compatibility metadata."""

    state: np.ndarray
    segments: tuple[RealTimeCheckpointSegment, ...]
    compatibility: dict[str, Any]
    metadata: dict[str, Any]
    source_path: Path | None = None

    def __post_init__(self) -> None:
        state = _finite_array(self.state, "checkpoint state")
        if state.ndim == 0 or state.size == 0:
            raise ValueError("checkpoint state must be a nonempty array")
        if not self.segments:
            raise ValueError("checkpoint must contain at least one propagation segment")
        if any(
            not isinstance(segment, RealTimeCheckpointSegment)
            for segment in self.segments
        ):
            raise TypeError(
                "checkpoint segments must be RealTimeCheckpointSegment objects"
            )
        for previous, current in zip(self.segments, self.segments[1:], strict=False):
            if not np.isclose(
                previous.current_time,
                current.initial_time,
                rtol=0.0,
                atol=1.0e-13,
            ):
                raise ValueError("checkpoint propagation segments are not contiguous")

        object.__setattr__(self, "state", _read_only_copy(state))
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(
            self,
            "compatibility",
            _json_mapping(self.compatibility, "compatibility metadata"),
        )
        object.__setattr__(
            self,
            "metadata",
            _json_mapping(self.metadata, "checkpoint metadata"),
        )
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path))

    @property
    def current_time(self) -> float:
        """Time associated with the stored state."""

        return self.segments[-1].current_time

    @property
    def current_step(self) -> int:
        """Completed step count in the most recent propagation segment."""

        return self.segments[-1].n_steps

    @property
    def total_steps(self) -> int:
        """Total completed step count across all propagation segments."""

        return sum(segment.n_steps for segment in self.segments)

    @property
    def latest_segment(self) -> RealTimeCheckpointSegment:
        """Most recent propagation segment."""

        return self.segments[-1]

    @property
    def state_data_id(self) -> str:
        """SHA-256 identifier of the stored state data."""

        return _array_id(self.state)

    def state_copy(self) -> np.ndarray:
        """Return a writable copy of the checkpointed state."""

        return self.state.copy()

    def validate_compatibility(self, metadata: Mapping[str, Any]) -> None:
        """Require supplied representation and physical metadata to match."""

        candidate = _json_mapping(metadata, "compatibility metadata")
        if candidate != self.compatibility:
            raise ValueError("checkpoint compatibility metadata does not match")


def save_real_time_checkpoint(
    path: str | os.PathLike[str],
    checkpoint: RealTimeCheckpoint,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save a checkpoint at the exact user-provided path."""

    if not isinstance(checkpoint, RealTimeCheckpoint):
        raise TypeError("checkpoint must be a RealTimeCheckpoint")
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {destination}")
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"checkpoint directory does not exist: {destination.parent}"
        )

    arrays: dict[str, np.ndarray] = {"state": np.asarray(checkpoint.state)}
    segment_metadata = []
    sparse_samples = any(segment.sample_intervals for segment in checkpoint.segments)
    for segment_index, segment in enumerate(checkpoint.segments):
        prefix = f"segment_{segment_index:04d}"
        arrays[f"{prefix}_times"] = segment.times
        arrays[f"{prefix}_norms"] = segment.norms
        arrays[f"{prefix}_linear_iterations"] = segment.linear_iterations
        arrays[f"{prefix}_linear_residual_norms"] = segment.linear_residual_norms
        arrays[f"{prefix}_krylov_operator_calls"] = segment.krylov_operator_calls
        arrays[f"{prefix}_krylov_accepted_substeps"] = segment.krylov_accepted_substeps
        arrays[f"{prefix}_krylov_rejected_substeps"] = segment.krylov_rejected_substeps
        arrays[f"{prefix}_krylov_refinement_depths"] = segment.krylov_refinement_depths
        arrays[f"{prefix}_krylov_dimensions"] = segment.krylov_dimensions
        arrays[f"{prefix}_krylov_error_estimates"] = segment.krylov_error_estimates
        arrays[f"{prefix}_step_wall_times"] = segment.step_wall_times
        sample_names = list(segment.samples)
        for sample_index, name in enumerate(sample_names):
            arrays[f"{prefix}_sample_{sample_index:04d}"] = segment.samples[name]
        segment_metadata.append(
            {
                "initial_time": segment.initial_time,
                "target_final_time": segment.target_final_time,
                "requested_time_step": segment.requested_time_step,
                "time_step": segment.time_step,
                "checkpoint_interval": segment.checkpoint_interval,
                "initial_norm": segment.initial_norm,
                "integrator": segment.integrator,
                "dynamics": segment.dynamics,
                "sample_names": sample_names,
            }
        )
        if segment.sample_intervals:
            segment_metadata[-1]["sample_intervals"] = segment.sample_intervals

    trajectory_arrays = {
        name: values for name, values in arrays.items() if name != "state"
    }
    archive_metadata = {
        "format": _FORMAT_NAME,
        "format_version": _FORMAT_VERSION if sparse_samples else _DENSE_FORMAT_VERSION,
        "units": "atomic",
        "created_with": {
            "grid_tdse_version": _package_version(),
            "numpy_version": np.__version__,
        },
        "compatibility": checkpoint.compatibility,
        "metadata": checkpoint.metadata,
        "segments": segment_metadata,
        "state_data_id": _array_id(checkpoint.state),
        "trajectory_data_id": _arrays_id(trajectory_arrays),
    }
    metadata_json = _canonical_json(archive_metadata)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            np.savez(stream, metadata_json=np.asarray(metadata_json), **arrays)
        if overwrite:
            os.replace(temporary_path, destination)
        else:
            os.link(temporary_path, destination)
            temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def load_real_time_checkpoint(
    path: str | os.PathLike[str],
) -> RealTimeCheckpoint:
    """Load and validate a checkpoint without enabling pickle support."""

    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        if "state" not in archive.files or "metadata_json" not in archive.files:
            raise ValueError("real-time checkpoint is missing required arrays")
        try:
            archive_metadata = json.loads(str(archive["metadata_json"].item()))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                "real-time checkpoint contains invalid JSON metadata"
            ) from exc
        if archive_metadata.get("format") != _FORMAT_NAME:
            raise ValueError("file is not a grid-tdse real-time checkpoint")
        format_version = archive_metadata.get("format_version")
        if format_version not in _SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(
                "unsupported real-time checkpoint format version: "
                f"{format_version!r}"
            )

        segments = []
        trajectory_arrays = {}
        for segment_index, values in enumerate(archive_metadata.get("segments", [])):
            prefix = f"segment_{segment_index:04d}"
            required = {
                f"{prefix}_times",
                f"{prefix}_norms",
                f"{prefix}_linear_iterations",
                f"{prefix}_linear_residual_norms",
            }
            krylov_names = (
                "krylov_operator_calls",
                "krylov_accepted_substeps",
                "krylov_rejected_substeps",
                "krylov_refinement_depths",
                "krylov_dimensions",
                "krylov_error_estimates",
            )
            if format_version >= 2:
                required.update(f"{prefix}_{name}" for name in krylov_names)
            if format_version >= 3:
                required.add(f"{prefix}_step_wall_times")
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    "real-time checkpoint is missing segment arrays: "
                    + ", ".join(sorted(missing))
                )
            segment_arrays = {name: archive[name].copy() for name in sorted(required)}
            samples = {}
            for sample_index, name in enumerate(values.get("sample_names", [])):
                key = f"{prefix}_sample_{sample_index:04d}"
                if key not in archive.files:
                    raise ValueError(
                        f"real-time checkpoint is missing sample array {key!r}"
                    )
                samples[name] = archive[key].copy()
                segment_arrays[key] = samples[name]
            trajectory_arrays.update(segment_arrays)
            n_steps = archive[f"{prefix}_times"].size - 1

            def krylov_values(name, *, dtype=float):
                key = f"{prefix}_{name}"
                if format_version >= 2:
                    return archive[key].copy()
                return np.zeros(n_steps, dtype=dtype)

            def step_wall_values():
                if format_version >= 3:
                    return archive[f"{prefix}_step_wall_times"].copy()
                return np.zeros(n_steps)

            segments.append(
                RealTimeCheckpointSegment(
                    initial_time=values["initial_time"],
                    target_final_time=values["target_final_time"],
                    requested_time_step=values["requested_time_step"],
                    time_step=values["time_step"],
                    checkpoint_interval=values.get("checkpoint_interval"),
                    initial_norm=values["initial_norm"],
                    times=archive[f"{prefix}_times"].copy(),
                    norms=archive[f"{prefix}_norms"].copy(),
                    linear_iterations=archive[f"{prefix}_linear_iterations"].copy(),
                    linear_residual_norms=archive[
                        f"{prefix}_linear_residual_norms"
                    ].copy(),
                    krylov_operator_calls=krylov_values(
                        "krylov_operator_calls", dtype=int
                    ),
                    krylov_accepted_substeps=krylov_values(
                        "krylov_accepted_substeps", dtype=int
                    ),
                    krylov_rejected_substeps=krylov_values(
                        "krylov_rejected_substeps", dtype=int
                    ),
                    krylov_refinement_depths=krylov_values(
                        "krylov_refinement_depths", dtype=int
                    ),
                    krylov_dimensions=krylov_values("krylov_dimensions", dtype=int),
                    krylov_error_estimates=krylov_values("krylov_error_estimates"),
                    step_wall_times=step_wall_values(),
                    samples=samples,
                    sample_intervals=(
                        values.get("sample_intervals", {})
                        if format_version >= 4
                        else {}
                    ),
                    integrator=values["integrator"],
                    dynamics=values["dynamics"],
                )
            )
        checkpoint = RealTimeCheckpoint(
            state=archive["state"].copy(),
            segments=tuple(segments),
            compatibility=archive_metadata.get("compatibility", {}),
            metadata=archive_metadata.get("metadata", {}),
            source_path=source,
        )

    if checkpoint.state_data_id != archive_metadata.get("state_data_id"):
        raise ValueError("real-time checkpoint state checksum does not match")
    if _arrays_id(trajectory_arrays) != archive_metadata.get("trajectory_data_id"):
        raise ValueError("real-time checkpoint trajectory checksum does not match")
    return checkpoint


def _segment_complete(
    current_time: float,
    final_time: float,
    initial_time: float,
    time_step: float,
    n_steps: int,
) -> bool:
    # Absolute time tolerance alone can mark the penultimate step as final.
    target_steps = round((final_time - initial_time) / time_step)
    return n_steps == target_steps and bool(
        np.isclose(current_time, final_time, rtol=0.0, atol=1.0e-13)
    )


def _validated_sample_intervals(
    values: Mapping[str, int] | None, samplers: Mapping[str, Any]
) -> dict[str, int]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError(
            "sample_intervals must be a mapping from sample names to strides"
        )
    intervals = {}
    for name, raw_stride in values.items():
        if name not in samplers:
            raise ValueError(f"sample_intervals names an unknown sampler {name!r}")
        label = f"sample interval for {name!r}"
        stride = _optional_positive_integer(raw_stride, label)
        if stride is None:
            raise TypeError(f"{label} must be a positive integer")
        if stride > 1:
            intervals[name] = stride
    return intervals


def _sample_steps(n_steps: int, stride: int, include_final: bool) -> np.ndarray:
    steps = np.arange(0, n_steps + 1, min(stride, n_steps + 1), dtype=int)
    if include_final and n_steps % stride:
        steps = np.append(steps, n_steps)
    return steps


def _finite_array(values, name: str, *, ndim: int | None = None) -> np.ndarray:
    result = np.asarray(values)
    if not np.issubdtype(result.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    return result


def _finite_real_array(
    values,
    name: str,
    *,
    ndim: int | None = None,
) -> np.ndarray:
    result = _finite_array(values, name, ndim=ndim)
    if np.iscomplexobj(result):
        raise TypeError(f"{name} must contain real values")
    return result


def _finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise TypeError(f"{name} must be a real scalar")
    if np.iscomplexobj(value):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_real(value, name: str) -> float:
    result = _finite_real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_real(value, name: str) -> float:
    result = _finite_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _optional_positive_integer(value, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"{name} must be a positive integer or None")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _read_only_copy(values: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(values).copy()
    result.flags.writeable = False
    return result


def _json_mapping(values: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        return json.loads(_canonical_json(dict(values)))
    except TypeError as exc:
        raise TypeError(f"{name} must contain only JSON-serializable values") from exc


def _array_id(values: np.ndarray) -> str:
    return hashlib.sha256(_array_digest_bytes(values)).hexdigest()


def _arrays_id(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        digest.update(name.encode())
        digest.update(_array_digest_bytes(arrays[name]))
    return digest.hexdigest()


def _array_digest_bytes(values: np.ndarray) -> bytes:
    contiguous = np.ascontiguousarray(values)
    header = _canonical_json(
        {"dtype": contiguous.dtype.str, "shape": list(contiguous.shape)}
    ).encode()
    return header + contiguous.tobytes(order="C")


def _canonical_json(values: Mapping[str, Any]) -> str:
    return json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_value,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _package_version() -> str:
    try:
        return version("HyQD-grid-tdse")
    except PackageNotFoundError:
        return "unknown"
