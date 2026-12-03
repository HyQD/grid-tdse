r"""Representation-independent real-time Schrödinger propagation."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from os import PathLike
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np

from integrator_lib import (
    ArnoldiExponential,
    CommutatorFreeMagnus4,
    CrankNicolson,
    ShortIterativeLanczos,
)
from scipy.sparse.linalg import LinearOperator
from tqdm.auto import tqdm

from .checkpoint import (
    RealTimeCheckpoint,
    RealTimeCheckpointSegment,
    _sample_steps,
    _validated_sample_intervals,
    load_real_time_checkpoint,
    save_real_time_checkpoint,
)


@dataclass(frozen=True)
class RealTimePropagationStep:
    """Diagnostics after one accepted real-time step."""

    step: int
    time: float
    norm: float
    linear_iterations: int
    linear_residual_norm: float
    step_wall_time: float = 0.0
    krylov_operator_calls: int = 0
    krylov_accepted_substeps: int = 0
    krylov_rejected_substeps: int = 0
    krylov_refinement_depth: int = 0
    krylov_dimension: int = 0
    krylov_error_estimate: float = 0.0


@dataclass(frozen=True)
class RealTimePropagationResult:
    """Final state and diagnostics from a completed propagation interval."""

    state: np.ndarray
    initial_time: float
    final_time: float
    requested_time_step: float
    time_step: float
    initial_norm: float
    history: tuple[RealTimePropagationStep, ...]
    samples: dict[str, np.ndarray]
    sample_intervals: dict[str, int] = field(default_factory=dict)

    def sample_steps(self, name: str) -> np.ndarray:
        """Return step indices for the recorded samples of one observable."""

        if name not in self.samples:
            raise KeyError(name)
        return _sample_steps(self.n_steps, self.sample_intervals.get(name, 1), True)

    def sample_times(self, name: str) -> np.ndarray:
        """Return physical times for the recorded samples of one observable."""

        return self.times[self.sample_steps(name)]

    @property
    def n_steps(self) -> int:
        """Number of accepted propagation steps."""

        return len(self.history)

    @property
    def norm(self) -> float:
        """Physical norm of the returned state."""

        return self.history[-1].norm

    @property
    def times(self) -> np.ndarray:
        """Initial time followed by every accepted-step time."""

        return np.asarray(
            [self.initial_time, *(record.time for record in self.history)]
        )

    @property
    def norm_history(self) -> np.ndarray:
        """Physical norm at the initial time and after every step."""

        return np.asarray(
            [self.initial_norm, *(record.norm for record in self.history)]
        )

    @property
    def linear_iterations(self) -> np.ndarray:
        """Krylov iteration count for every accepted step."""

        return np.asarray(
            [record.linear_iterations for record in self.history], dtype=int
        )

    @property
    def linear_residual_norms(self) -> np.ndarray:
        """Linear-system residual norm for every accepted step."""

        return np.asarray([record.linear_residual_norm for record in self.history])

    @property
    def krylov_operator_calls(self) -> np.ndarray:
        """Hamiltonian calls made by the exponential integrator per step."""

        return np.asarray(
            [record.krylov_operator_calls for record in self.history], dtype=int
        )

    @property
    def krylov_accepted_substeps(self) -> np.ndarray:
        """Accepted Krylov substeps for every requested propagation step."""

        return np.asarray(
            [record.krylov_accepted_substeps for record in self.history],
            dtype=int,
        )

    @property
    def krylov_rejected_substeps(self) -> np.ndarray:
        """Rejected Krylov substeps for every requested propagation step."""

        return np.asarray(
            [record.krylov_rejected_substeps for record in self.history],
            dtype=int,
        )

    @property
    def krylov_refinement_depths(self) -> np.ndarray:
        """Maximum adaptive-refinement depth used in every step."""

        return np.asarray(
            [record.krylov_refinement_depth for record in self.history],
            dtype=int,
        )

    @property
    def krylov_dimensions(self) -> np.ndarray:
        """Largest accepted Krylov dimension used in every step."""

        return np.asarray(
            [record.krylov_dimension for record in self.history], dtype=int
        )

    @property
    def krylov_error_estimates(self) -> np.ndarray:
        """Accumulated accepted-substep error estimate for every step."""

        return np.asarray([record.krylov_error_estimate for record in self.history])

    @property
    def step_wall_times(self) -> np.ndarray:
        """Wall time spent in every accepted propagation step."""

        return np.asarray([record.step_wall_time for record in self.history])


StateObserver = Callable[
    [np.ndarray, int, float, RealTimePropagationStep | None, bool, bool],
    None,
]
InnerProducts = Callable[
    [Sequence[np.ndarray], np.ndarray],
    np.ndarray,
]


class RealTimePropagator:
    r"""Advance a linear time-dependent Schrödinger equation.

    The propagator knows nothing about the shape or spatial representation of
    the state. ``hamiltonian(state, time)`` supplies the action of ``H(t)``,
    and ``inner_product(left, right)`` supplies the representation's physical
    inner product.

    The interval is divided into uniform steps no larger than the requested
    time step, with the step size adjusted so that the final time is reached
    exactly. Each step ordinarily uses a matrix-free propagator from
    :mod:`integrator_lib`. Crank--Nicolson, short-iterative Lanczos (SIL),
    short-iterative Arnoldi (SIA), and fourth-order commutator-free Magnus
    integration with either exponential backend are supported. A callable
    integration object may instead provide a representation-specific step;
    it must expose a nonempty ``method`` string and mapping-valued
    ``integrator_metadata``. A custom integrator bound to a specific action
    can provide ``validate_hamiltonian(hamiltonian)`` to check it before
    propagation or restart. Its optional ``legacy_checkpoint_diagnostics``
    lists obsolete keys to drop from stored integrator metadata during
    exact resume. The second-order exponential methods sample a
    time-dependent Hamiltonian at the temporal midpoint; CF4 samples it at
    two Gauss--Legendre nodes.

    States are never normalized during real-time propagation. An optional
    post-step transformation can apply a representation-specific operation,
    such as an absorbing mask, after each accepted integrator step.

    Periodic text diagnostics are controlled by ``progress_interval``. Set
    ``progress_bar=True`` to replace them with a ``tqdm`` bar containing the
    physical time, norm, and integrator diagnostics. The bar is initialized
    at the stored accepted-step count when an interrupted segment is resumed.
    """

    _INTEGRATORS = {
        "crank-nicolson",
        "sil",
        "sia",
        "cf4-sil",
        "cf4-sia",
    }
    _LINEAR_SOLVERS = {"gmres", "bicgstab"}

    def __init__(
        self,
        *,
        initial_time: float = 0.0,
        final_time: float,
        time_step: float,
        integrator: (
            Literal[
                "crank-nicolson",
                "sil",
                "sia",
                "cf4-sil",
                "cf4-sia",
            ]
            | Callable
        ) = "crank-nicolson",
        linear_solver: str = "gmres",
        linear_rtol: float = 1.0e-10,
        linear_atol: float = 0.0,
        linear_max_iterations: int | None = None,
        gmres_restart: int | None = None,
        max_krylov_dimension: int = 20,
        krylov_rtol: float = 1.0e-10,
        krylov_atol: float = 0.0,
        max_krylov_refinements: int = 8,
        krylov_reorthogonalize: bool = True,
        krylov_breakdown_tolerance: float = 1.0e-14,
        reality_tolerance: float = 1.0e-10,
        progress_interval: int | None = 10,
        progress_bar: bool = False,
    ) -> None:
        self.initial_time = _finite_real(initial_time, "initial_time")
        self.final_time = _finite_real(final_time, "final_time")
        if self.final_time <= self.initial_time:
            raise ValueError("final_time must be larger than initial_time")
        self.requested_time_step = _positive_real(time_step, "time_step")
        duration = self.final_time - self.initial_time
        step_ratio = duration / self.requested_time_step
        nearest_step_count = round(step_ratio)
        if np.isclose(
            step_ratio,
            nearest_step_count,
            rtol=0.0,
            atol=16.0 * np.finfo(float).eps * max(1.0, abs(step_ratio)),
        ):
            self.n_steps = int(nearest_step_count)
        else:
            self.n_steps = int(np.ceil(step_ratio))
        self.time_step = duration / self.n_steps
        self.propagation_times = np.linspace(
            self.initial_time,
            self.final_time,
            self.n_steps + 1,
        )

        self._custom_integrator = None
        if isinstance(integrator, str):
            if integrator not in self._INTEGRATORS:
                choices = ", ".join(sorted(self._INTEGRATORS))
                raise ValueError(f"integrator must be one of: {choices}")
            self.integrator = integrator
        else:
            if not callable(integrator):
                raise TypeError(
                    "integrator must be a supported name or a callable "
                    "custom integrator"
                )
            method = getattr(integrator, "method", None)
            if not isinstance(method, str) or not method:
                raise TypeError(
                    "a custom integrator must define a nonempty string "
                    "attribute 'method'"
                )
            if method in self._INTEGRATORS:
                raise ValueError(
                    "a custom integrator method must not shadow a built-in "
                    f"integrator name: {method!r}"
                )
            self.integrator = method
            self._custom_integrator = integrator

        if linear_solver not in self._LINEAR_SOLVERS:
            choices = ", ".join(sorted(self._LINEAR_SOLVERS))
            raise ValueError(f"linear_solver must be one of: {choices}")
        self.linear_solver = linear_solver
        self.linear_rtol = _nonnegative_real(linear_rtol, "linear_rtol")
        self.linear_atol = _nonnegative_real(linear_atol, "linear_atol")
        if self.linear_rtol == self.linear_atol == 0.0:
            raise ValueError("at least one linear tolerance must be positive")
        self.linear_max_iterations = _optional_positive_integer(
            linear_max_iterations, "linear_max_iterations"
        )
        self.gmres_restart = _optional_positive_integer(gmres_restart, "gmres_restart")
        self.max_krylov_dimension = _positive_integer(
            max_krylov_dimension, "max_krylov_dimension"
        )
        self.krylov_rtol = _nonnegative_real(krylov_rtol, "krylov_rtol")
        self.krylov_atol = _nonnegative_real(krylov_atol, "krylov_atol")
        if self.krylov_rtol == self.krylov_atol == 0.0:
            raise ValueError("at least one Krylov tolerance must be positive")
        self.max_krylov_refinements = _nonnegative_integer(
            max_krylov_refinements, "max_krylov_refinements"
        )
        if not isinstance(krylov_reorthogonalize, (bool, np.bool_)):
            raise TypeError("krylov_reorthogonalize must be boolean")
        self.krylov_reorthogonalize = bool(krylov_reorthogonalize)
        self.krylov_breakdown_tolerance = _positive_real(
            krylov_breakdown_tolerance,
            "krylov_breakdown_tolerance",
        )
        self.reality_tolerance = _nonnegative_real(
            reality_tolerance, "reality_tolerance"
        )
        self.progress_interval = _optional_positive_integer(
            progress_interval, "progress_interval"
        )
        if not isinstance(progress_bar, (bool, np.bool_)):
            raise TypeError("progress_bar must be boolean")
        self.progress_bar = bool(progress_bar)

    @property
    def integrator_metadata(self) -> dict[str, Any]:
        """Return a JSON-serializable description of the configured integrator."""

        return self._integrator_metadata().copy()

    @property
    def custom_integrator(self) -> Callable | None:
        """Return the configured custom integration object, if any."""

        return self._custom_integrator

    def propagate(
        self,
        initial_state: np.ndarray,
        hamiltonian: Callable[[np.ndarray, float], np.ndarray],
        inner_product: Callable[[np.ndarray, np.ndarray], complex],
        *,
        inner_products: InnerProducts | None = None,
        linear_combination_factory: Callable | None = None,
        preconditioner: (
            Callable[[np.ndarray], np.ndarray] | LinearOperator | None
        ) = None,
        samplers: (
            Mapping[str, Callable[[np.ndarray, float], np.ndarray | complex | float]]
            | None
        ) = None,
        sample_intervals: Mapping[str, int] | None = None,
        state_observer: StateObserver | None = None,
        post_step: Callable[[np.ndarray, float], np.ndarray] | None = None,
        checkpoint_path: str | PathLike[str] | None = None,
        checkpoint_interval: int | None = None,
        compatibility_metadata: Mapping[str, Any] | None = None,
        dynamics_metadata: Mapping[str, Any] | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
        checkpoint_overwrite: bool = False,
    ) -> RealTimePropagationResult:
        """Propagate ``initial_state`` over the configured time interval.

        Parameters
        ----------
        initial_state
            Nonzero wavefunction. It is copied but not normalized.
        hamiltonian
            Linear Hamiltonian action ``hamiltonian(state, time)`` preserving
            the state shape. The time is the midpoint of the current step.
        inner_product
            Physical inner product for the representation.
        inner_products
            Optional batched physical inner product. It receives a sequence
            of left states and one right state, and returns one value per left
            state. All exponential methods use this callback to batch Krylov
            projections; it is not accepted by Crank--Nicolson.
        linear_combination_factory
            Optional matrix-free generator-combination factory forwarded to
            ``cf4-sil`` or ``cf4-sia``. It follows the integrator-lib CF4
            contract ``factory(linear_rhs, nodes, weights) -> action`` and is
            rejected by the other methods.
        preconditioner
            Optional shaped callable or SciPy ``LinearOperator`` forwarded to
            :class:`integrator_lib.CrankNicolson`. Preconditioners are not
            accepted by the exponential methods.
        samplers
            Optional mapping from result names to ``sampler(state, time)``
            callables. Each sampler is evaluated at the initial time and after
            every accepted step. Samplers must not modify the read-only state
            view they receive.
        sample_intervals
            Optional positive step strides for named samplers. Those samplers
            record the initial state, every accepted step divisible by their
            stride, and the final state. Access their individual time grids
            with ``result.sample_times(name)``.
        state_observer
            Optional callback evaluated for the initial state and every
            accepted state. It receives a read-only state view, accepted-step
            index, physical time, the accepted-step diagnostics (``None`` for
            a new initial state), and ``final`` and ``checkpoint`` flags. It
            is intended for structured observers whose output is retained by
            the callback rather than in ``result.samples``.
        post_step
            Optional ``post_step(state, time)`` transformation applied after
            each accepted step and before norms, samples, and checkpoints are
            recorded. It receives a read-only state view and must return a
            finite numeric array with the same shape. The initial state is not
            transformed.
        checkpoint_path
            Exact user path for an atomically replaced rolling checkpoint.
            When supplied, the final state is always checkpointed.
        checkpoint_interval
            Optional positive number of accepted steps between checkpoints.
            ``None`` saves only the final state.
        compatibility_metadata
            JSON-serializable physical-system and representation description
            used to validate resumed or continued calculations.
        dynamics_metadata
            JSON-serializable description of this propagation stage, such as
            its external field and gauge.
        checkpoint_metadata
            Additional JSON-serializable archive metadata.
        checkpoint_overwrite
            Permit replacing a checkpoint that exists before propagation.
        """

        return self._propagate(
            initial_state,
            hamiltonian,
            inner_product,
            inner_products=inner_products,
            linear_combination_factory=linear_combination_factory,
            preconditioner=preconditioner,
            samplers=samplers,
            sample_intervals=sample_intervals,
            state_observer=state_observer,
            post_step=post_step,
            checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval,
            compatibility_metadata=compatibility_metadata,
            dynamics_metadata=dynamics_metadata,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_overwrite=checkpoint_overwrite,
            previous_checkpoint=None,
            continuation_mode=None,
        )

    def resume(
        self,
        checkpoint: RealTimeCheckpoint | str | PathLike[str],
        hamiltonian: Callable[[np.ndarray, float], np.ndarray],
        inner_product: Callable[[np.ndarray, np.ndarray], complex],
        *,
        inner_products: InnerProducts | None = None,
        linear_combination_factory: Callable | None = None,
        preconditioner: (
            Callable[[np.ndarray], np.ndarray] | LinearOperator | None
        ) = None,
        samplers: (
            Mapping[str, Callable[[np.ndarray, float], np.ndarray | complex | float]]
            | None
        ) = None,
        sample_intervals: Mapping[str, int] | None = None,
        state_observer: StateObserver | None = None,
        post_step: Callable[[np.ndarray, float], np.ndarray] | None = None,
        checkpoint_path: str | PathLike[str] | None = None,
        checkpoint_interval: int | None = None,
        compatibility_metadata: Mapping[str, Any] | None = None,
        dynamics_metadata: Mapping[str, Any] | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
        checkpoint_overwrite: bool = False,
    ) -> RealTimePropagationResult:
        """Exactly resume an interrupted propagation segment.

        Exact recovery requires the original target time, time step,
        integrator settings, dynamics metadata, sampler names and sample
        intervals. Use :meth:`continue_from` to start a new stage with a
        different field or propagation configuration.
        """

        stored = _checkpoint_value(checkpoint)
        if checkpoint_path is None:
            checkpoint_path = stored.source_path
        return self._propagate(
            stored.state,
            hamiltonian,
            inner_product,
            inner_products=inner_products,
            linear_combination_factory=linear_combination_factory,
            preconditioner=preconditioner,
            samplers=samplers,
            sample_intervals=sample_intervals,
            state_observer=state_observer,
            post_step=post_step,
            checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval,
            compatibility_metadata=compatibility_metadata,
            dynamics_metadata=dynamics_metadata,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_overwrite=checkpoint_overwrite,
            previous_checkpoint=stored,
            continuation_mode="exact",
        )

    def continue_from(
        self,
        checkpoint: RealTimeCheckpoint | str | PathLike[str],
        hamiltonian: Callable[[np.ndarray, float], np.ndarray],
        inner_product: Callable[[np.ndarray, np.ndarray], complex],
        *,
        inner_products: InnerProducts | None = None,
        linear_combination_factory: Callable | None = None,
        preconditioner: (
            Callable[[np.ndarray], np.ndarray] | LinearOperator | None
        ) = None,
        samplers: (
            Mapping[str, Callable[[np.ndarray, float], np.ndarray | complex | float]]
            | None
        ) = None,
        sample_intervals: Mapping[str, int] | None = None,
        state_observer: StateObserver | None = None,
        post_step: Callable[[np.ndarray, float], np.ndarray] | None = None,
        checkpoint_path: str | PathLike[str] | None = None,
        checkpoint_interval: int | None = None,
        compatibility_metadata: Mapping[str, Any] | None = None,
        dynamics_metadata: Mapping[str, Any] | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
        checkpoint_overwrite: bool = False,
    ) -> RealTimePropagationResult:
        """Start a new propagation segment from a checkpointed state.

        Only the compatibility metadata and start time must match. The new
        segment may use a different field, gauge, integrator configuration,
        final time, and set of samplers.
        """

        stored = _checkpoint_value(checkpoint)
        if checkpoint_path is None:
            checkpoint_path = stored.source_path
        return self._propagate(
            stored.state,
            hamiltonian,
            inner_product,
            inner_products=inner_products,
            linear_combination_factory=linear_combination_factory,
            preconditioner=preconditioner,
            samplers=samplers,
            sample_intervals=sample_intervals,
            state_observer=state_observer,
            post_step=post_step,
            checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval,
            compatibility_metadata=compatibility_metadata,
            dynamics_metadata=dynamics_metadata,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_overwrite=checkpoint_overwrite,
            previous_checkpoint=stored,
            continuation_mode="compatible",
        )

    def _propagate(
        self,
        initial_state,
        hamiltonian,
        inner_product,
        *,
        inner_products,
        linear_combination_factory,
        preconditioner,
        samplers,
        sample_intervals,
        state_observer,
        post_step,
        checkpoint_path,
        checkpoint_interval,
        compatibility_metadata,
        dynamics_metadata,
        checkpoint_metadata,
        checkpoint_overwrite,
        previous_checkpoint: RealTimeCheckpoint | None,
        continuation_mode: Literal["exact", "compatible"] | None,
    ) -> RealTimePropagationResult:
        """Run a new, resumed, or continued propagation segment."""

        if not callable(hamiltonian):
            raise TypeError("hamiltonian must be callable")
        validate_hamiltonian = getattr(
            self._custom_integrator, "validate_hamiltonian", None
        )
        if validate_hamiltonian is not None:
            validate_hamiltonian(hamiltonian)
        if not callable(inner_product):
            raise TypeError("inner_product must be callable")
        if inner_products is not None and not callable(inner_products):
            raise TypeError("inner_products must be callable or None")
        if linear_combination_factory is not None and not callable(
            linear_combination_factory
        ):
            raise TypeError("linear_combination_factory must be callable or None")
        if (
            linear_combination_factory is not None
            and self.integrator not in {"cf4-sil", "cf4-sia"}
        ):
            raise ValueError(
                "linear_combination_factory is supported only by "
                "integrators 'cf4-sil' and 'cf4-sia'"
            )
        if post_step is not None and not callable(post_step):
            raise TypeError("post_step must be callable or None")
        if state_observer is not None and not callable(state_observer):
            raise TypeError("state_observer must be callable or None")

        interval = _optional_positive_integer(
            checkpoint_interval,
            "checkpoint_interval",
        )
        if not isinstance(checkpoint_overwrite, (bool, np.bool_)):
            raise TypeError("checkpoint_overwrite must be boolean")
        compatibility = _mapping_or_empty(
            compatibility_metadata,
            "compatibility_metadata",
        )
        dynamics = _mapping_or_empty(dynamics_metadata, "dynamics_metadata")
        archive_metadata = _mapping_or_empty(
            checkpoint_metadata,
            "checkpoint_metadata",
        )
        sampler_functions = _sampler_functions(samplers)
        sample_intervals = _validated_sample_intervals(
            sample_intervals, sampler_functions
        )
        integrator_metadata = self._integrator_metadata()
        destination = _checkpoint_destination(
            checkpoint_path,
            interval,
            overwrite=bool(checkpoint_overwrite),
            previous_checkpoint=previous_checkpoint,
        )

        state = _state_array(initial_state)
        shape = state.shape
        if previous_checkpoint is None:
            initial_norm = self._norm(state, inner_product)
            if initial_norm == 0.0:
                raise ValueError("initial_state has zero norm")
            history = []
            sample_storage = {name: [] for name in sampler_functions}
            _sample(
                state,
                self.initial_time,
                sampler_functions,
                sample_storage,
                sample_intervals,
                step=0,
            )
            segment_initial_time = self.initial_time
            segment_initial_norm = initial_norm
            segment_prefix: tuple[RealTimeCheckpointSegment, ...] = ()
            previous_steps = 0
        else:
            self._validate_checkpoint_start(
                previous_checkpoint,
                compatibility,
            )
            if continuation_mode == "exact":
                (
                    history,
                    sample_storage,
                    segment_initial_time,
                    segment_initial_norm,
                    segment_prefix,
                    previous_steps,
                    archive_metadata,
                ) = self._resume_segment(
                    previous_checkpoint,
                    sampler_functions,
                    sample_intervals,
                    integrator_metadata,
                    dynamics,
                    archive_metadata,
                )
            else:
                initial_norm = self._norm(state, inner_product)
                if initial_norm == 0.0:
                    raise ValueError("checkpoint state has zero norm")
                history = []
                sample_storage = {name: [] for name in sampler_functions}
                _sample(
                    state,
                    self.initial_time,
                    sampler_functions,
                    sample_storage,
                    sample_intervals,
                    step=0,
                )
                segment_initial_time = self.initial_time
                segment_initial_norm = initial_norm
                segment_prefix = previous_checkpoint.segments
                previous_steps = 0
                if checkpoint_metadata is None:
                    archive_metadata = previous_checkpoint.metadata
                else:
                    archive_metadata = {
                        **previous_checkpoint.metadata,
                        **archive_metadata,
                    }

        if previous_checkpoint is not None and continuation_mode == "exact":
            observed_step = previous_steps
            observed_time = history[-1].time if history else segment_initial_time
            observed_diagnostics = history[-1] if history else None
        else:
            observed_step = 0
            observed_time = self.initial_time
            observed_diagnostics = None
        _observe_state(
            state_observer,
            state,
            observed_step,
            observed_time,
            observed_diagnostics,
            final=False,
            checkpoint=False,
        )

        integrator = self._build_integrator(
            inner_product,
            inner_products,
            linear_combination_factory,
            preconditioner,
        )

        def schrodinger_rhs(values, time):
            action = _hamiltonian_action(hamiltonian, values, time, shape)
            return -1j * action

        total_segment_steps = previous_steps + self.n_steps
        progress_context = (
            tqdm(
                total=total_segment_steps,
                initial=previous_steps,
                desc="TDSE",
                unit="step",
                dynamic_ncols=True,
            )
            if self.progress_bar
            else nullcontext()
        )
        with progress_context as progress:
            for local_step, time in enumerate(
                self.propagation_times[:-1], start=1
            ):
                step_started = perf_counter()
                state = integrator(
                    state,
                    time,
                    self.time_step,
                    schrodinger_rhs,
                )
                accepted_time = float(self.propagation_times[local_step])
                if post_step is not None:
                    state = _post_step_state(
                        post_step, state, accepted_time, shape
                    )
                step = previous_steps + local_step
                record = RealTimePropagationStep(
                    step=step,
                    time=accepted_time,
                    norm=self._norm(state, inner_product),
                    step_wall_time=perf_counter() - step_started,
                    **self._step_diagnostics(integrator),
                )
                history.append(record)
                final = local_step == self.n_steps
                _sample(
                    state,
                    record.time,
                    sampler_functions,
                    sample_storage,
                    sample_intervals,
                    step=step,
                    final=final,
                )
                checkpoint = destination is not None and (
                    final or (interval is not None and step % interval == 0)
                )
                if checkpoint:
                    self._write_checkpoint(
                        destination,
                        state,
                        history,
                        sample_storage,
                        sample_intervals,
                        segment_initial_time,
                        segment_initial_norm,
                        segment_prefix,
                        compatibility,
                        dynamics,
                        integrator_metadata,
                        archive_metadata,
                        interval,
                    )
                _observe_state(
                    state_observer,
                    state,
                    step,
                    record.time,
                    record,
                    final=final,
                    checkpoint=checkpoint,
                )
                if progress is not None:
                    self._update_progress_bar(progress, record)
                elif self.progress_interval is not None and (
                    step % self.progress_interval == 0
                    or step == total_segment_steps
                ):
                    self._print_progress(record, total_segment_steps)

        result = RealTimePropagationResult(
            state=state.copy(),
            initial_time=segment_initial_time,
            final_time=self.final_time,
            requested_time_step=self.requested_time_step,
            time_step=self.time_step,
            initial_norm=segment_initial_norm,
            history=tuple(history),
            sample_intervals=sample_intervals,
            samples={
                name: np.asarray(values) for name, values in sample_storage.items()
            },
        )
        return result

    __call__ = propagate

    def _build_integrator(
        self,
        inner_product,
        inner_products,
        linear_combination_factory,
        preconditioner,
    ):
        if self._custom_integrator is not None:
            if preconditioner is not None:
                raise ValueError(
                    "preconditioner is not accepted by a custom integrator"
                )
            return self._custom_integrator
        if self.integrator == "crank-nicolson":
            if inner_products is not None:
                raise ValueError(
                    "inner_products is supported only by integrators SIL, SIA, "
                    "cf4-sil, and cf4-sia"
                )
            return CrankNicolson(
                solver=self.linear_solver,
                rtol=self.linear_rtol,
                atol=self.linear_atol,
                maxiter=self.linear_max_iterations,
                restart=self.gmres_restart,
                preconditioner=preconditioner,
            )
        if preconditioner is not None:
            raise ValueError(
                f"preconditioner is not supported by integrator {self.integrator!r}"
            )
        integrator_type = (
            ShortIterativeLanczos
            if self.integrator in {"sil", "cf4-sil"}
            else ArnoldiExponential
        )
        exponential = integrator_type(
            max_krylov_dimension=self.max_krylov_dimension,
            rtol=self.krylov_rtol,
            atol=self.krylov_atol,
            max_refinements=self.max_krylov_refinements,
            reorthogonalize=self.krylov_reorthogonalize,
            inner_product=inner_product,
            inner_products=inner_products,
            breakdown_tolerance=self.krylov_breakdown_tolerance,
        )
        if self.integrator in {"cf4-sil", "cf4-sia"}:
            return CommutatorFreeMagnus4(
                exponential,
                linear_combination_factory=linear_combination_factory,
            )
        return exponential

    def _step_diagnostics(self, integrator) -> dict[str, int | float]:
        if self._custom_integrator is not None:
            return {
                "linear_iterations": int(
                    getattr(integrator, "last_linear_iterations", 0)
                ),
                "linear_residual_norm": float(
                    getattr(integrator, "last_linear_residual_norm", 0.0)
                ),
                "krylov_operator_calls": int(
                    getattr(integrator, "last_operator_calls", 0)
                ),
                "krylov_accepted_substeps": int(
                    getattr(integrator, "last_accepted_substeps", 0)
                ),
                "krylov_rejected_substeps": int(
                    getattr(integrator, "last_rejected_substeps", 0)
                ),
                "krylov_refinement_depth": int(
                    getattr(integrator, "last_refinement_depth", 0)
                ),
                "krylov_dimension": int(
                    getattr(integrator, "last_krylov_dimension", 0)
                ),
                "krylov_error_estimate": float(
                    getattr(integrator, "last_error_estimate", 0.0)
                ),
            }
        if self.integrator == "crank-nicolson":
            return {
                "linear_iterations": int(integrator.last_iterations),
                "linear_residual_norm": float(integrator.last_residual_norm),
                "krylov_operator_calls": 0,
                "krylov_accepted_substeps": 0,
                "krylov_rejected_substeps": 0,
                "krylov_refinement_depth": 0,
                "krylov_dimension": 0,
                "krylov_error_estimate": 0.0,
            }
        return {
            "linear_iterations": 0,
            "linear_residual_norm": 0.0,
            "krylov_operator_calls": int(integrator.last_operator_calls),
            "krylov_accepted_substeps": int(integrator.last_accepted_substeps),
            "krylov_rejected_substeps": int(integrator.last_rejected_substeps),
            "krylov_refinement_depth": int(integrator.last_refinement_depth),
            "krylov_dimension": int(integrator.last_krylov_dimension),
            "krylov_error_estimate": float(integrator.last_error_estimate),
        }

    def _integrator_metadata(self) -> dict[str, Any]:
        if self._custom_integrator is not None:
            metadata = getattr(
                self._custom_integrator,
                "integrator_metadata",
                None,
            )
            if callable(metadata):
                metadata = metadata()
            if not isinstance(metadata, Mapping):
                raise TypeError(
                    "a custom integrator must provide mapping-valued "
                    "'integrator_metadata'"
                )
            result = dict(metadata)
            if result.get("method") != self.integrator:
                raise ValueError(
                    "custom integrator metadata method must match its "
                    f"method attribute {self.integrator!r}"
                )
            return result
        if self.integrator == "crank-nicolson":
            return {
                "method": "crank_nicolson",
                "linear_solver": self.linear_solver,
                "linear_rtol": self.linear_rtol,
                "linear_atol": self.linear_atol,
                "linear_max_iterations": self.linear_max_iterations,
                "gmres_restart": self.gmres_restart,
                "reality_tolerance": self.reality_tolerance,
            }
        methods = {
            "sil": "short_iterative_lanczos",
            "sia": "short_iterative_arnoldi",
            "cf4-sil": "commutator_free_magnus4_lanczos",
            "cf4-sia": "commutator_free_magnus4_arnoldi",
        }
        return {
            "method": methods[self.integrator],
            "max_krylov_dimension": self.max_krylov_dimension,
            "krylov_rtol": self.krylov_rtol,
            "krylov_atol": self.krylov_atol,
            "max_krylov_refinements": self.max_krylov_refinements,
            "krylov_reorthogonalize": self.krylov_reorthogonalize,
            "krylov_breakdown_tolerance": self.krylov_breakdown_tolerance,
            "reality_tolerance": self.reality_tolerance,
        }

    def _validate_checkpoint_start(
        self,
        checkpoint: RealTimeCheckpoint,
        compatibility: Mapping[str, Any],
    ) -> None:
        if not np.isclose(
            self.initial_time,
            checkpoint.current_time,
            rtol=0.0,
            atol=1.0e-13,
        ):
            raise ValueError(
                "propagator initial_time must equal the checkpoint current time"
            )
        checkpoint.validate_compatibility(compatibility)

    def _resume_segment(
        self,
        checkpoint,
        sampler_functions,
        sample_intervals,
        integrator_metadata,
        dynamics,
        archive_metadata,
    ):
        segment = checkpoint.latest_segment
        if segment.complete:
            raise ValueError(
                "the latest checkpoint segment is complete; use continue_from "
                "to start another propagation stage"
            )
        if not np.isclose(
            self.final_time,
            segment.target_final_time,
            rtol=0.0,
            atol=1.0e-13,
        ):
            raise ValueError("exact resume requires the original target final time")
        if not np.isclose(
            self.requested_time_step,
            segment.requested_time_step,
            rtol=0.0,
            atol=1.0e-15,
        ) or not np.isclose(
            self.time_step,
            segment.time_step,
            rtol=0.0,
            atol=1.0e-15,
        ):
            raise ValueError("exact resume requires the original time step")
        legacy_diagnostics = getattr(
            self._custom_integrator, "legacy_checkpoint_diagnostics", ()
        )
        stored_integrator_metadata = {
            key: value
            for key, value in segment.integrator.items()
            if key not in legacy_diagnostics
        }
        if integrator_metadata != stored_integrator_metadata:
            raise ValueError("exact resume requires the original integrator settings")
        if dynamics != segment.dynamics:
            raise ValueError("exact resume requires matching dynamics metadata")
        if set(sampler_functions) != set(segment.samples):
            raise ValueError("exact resume requires the original sampler names")
        if sample_intervals != segment.sample_intervals:
            raise ValueError("exact resume requires the original sample intervals")
        if archive_metadata and archive_metadata != checkpoint.metadata:
            raise ValueError("exact resume checkpoint metadata does not match")

        history = [
            RealTimePropagationStep(
                step=step,
                time=float(segment.times[step]),
                norm=float(segment.norms[step]),
                linear_iterations=int(segment.linear_iterations[step - 1]),
                linear_residual_norm=float(segment.linear_residual_norms[step - 1]),
                step_wall_time=float(segment.step_wall_times[step - 1]),
                krylov_operator_calls=int(segment.krylov_operator_calls[step - 1]),
                krylov_accepted_substeps=int(
                    segment.krylov_accepted_substeps[step - 1]
                ),
                krylov_rejected_substeps=int(
                    segment.krylov_rejected_substeps[step - 1]
                ),
                krylov_refinement_depth=int(segment.krylov_refinement_depths[step - 1]),
                krylov_dimension=int(segment.krylov_dimensions[step - 1]),
                krylov_error_estimate=float(segment.krylov_error_estimates[step - 1]),
            )
            for step in range(1, segment.times.size)
        ]
        sample_storage = {
            name: [value.copy() for value in values]
            for name, values in segment.samples.items()
        }
        return (
            history,
            sample_storage,
            segment.initial_time,
            segment.initial_norm,
            checkpoint.segments[:-1],
            segment.n_steps,
            checkpoint.metadata,
        )

    def _write_checkpoint(
        self,
        destination,
        state,
        history,
        sample_storage,
        sample_intervals,
        segment_initial_time,
        segment_initial_norm,
        segment_prefix,
        compatibility,
        dynamics,
        integrator_metadata,
        archive_metadata,
        checkpoint_interval,
    ) -> None:
        times = np.asarray([segment_initial_time, *(record.time for record in history)])
        segment = RealTimeCheckpointSegment(
            initial_time=segment_initial_time,
            target_final_time=self.final_time,
            requested_time_step=self.requested_time_step,
            time_step=self.time_step,
            checkpoint_interval=checkpoint_interval,
            initial_norm=segment_initial_norm,
            times=times,
            norms=np.asarray(
                [segment_initial_norm, *(record.norm for record in history)]
            ),
            linear_iterations=np.asarray(
                [record.linear_iterations for record in history],
                dtype=int,
            ),
            linear_residual_norms=np.asarray(
                [record.linear_residual_norm for record in history]
            ),
            step_wall_times=np.asarray([record.step_wall_time for record in history]),
            krylov_operator_calls=np.asarray(
                [record.krylov_operator_calls for record in history],
                dtype=int,
            ),
            krylov_accepted_substeps=np.asarray(
                [record.krylov_accepted_substeps for record in history],
                dtype=int,
            ),
            krylov_rejected_substeps=np.asarray(
                [record.krylov_rejected_substeps for record in history],
                dtype=int,
            ),
            krylov_refinement_depths=np.asarray(
                [record.krylov_refinement_depth for record in history],
                dtype=int,
            ),
            krylov_dimensions=np.asarray(
                [record.krylov_dimension for record in history],
                dtype=int,
            ),
            krylov_error_estimates=np.asarray(
                [record.krylov_error_estimate for record in history]
            ),
            samples={
                name: np.asarray(values) for name, values in sample_storage.items()
            },
            sample_intervals=sample_intervals,
            integrator=integrator_metadata,
            dynamics=dynamics,
        )
        checkpoint = RealTimeCheckpoint(
            state=state,
            segments=(*segment_prefix, segment),
            compatibility=compatibility,
            metadata=archive_metadata,
            source_path=destination,
        )
        save_real_time_checkpoint(destination, checkpoint, overwrite=True)

    def _norm(self, state, inner_product) -> float:
        norm_squared = _inner_product_value(inner_product, state, state)
        scale = max(1.0, abs(norm_squared.real))
        if abs(norm_squared.imag) > self.reality_tolerance * scale:
            raise ValueError(
                "squared norm has a significant imaginary part: " f"{norm_squared.imag}"
            )
        if norm_squared.real < 0.0:
            raise ValueError("inner product produced a negative squared norm")
        return float(norm_squared.real)

    def _print_progress(
        self,
        record: RealTimePropagationStep,
        n_steps: int,
    ) -> None:
        prefix = (
            f"TDSE {record.step:6d}/{n_steps}: "
            f"t={record.time:.8f}  "
            f"norm={record.norm:.12f}  "
        )
        if self.integrator == "crank-nicolson":
            print(
                prefix
                + f"linear_iterations={record.linear_iterations:d}  "
                + f"linear_residual={record.linear_residual_norm:.3e}"
            )
        else:
            print(
                prefix
                + f"operator_calls={record.krylov_operator_calls:d}  "
                + f"krylov_dimension={record.krylov_dimension:d}  "
                + f"krylov_error={record.krylov_error_estimate:.3e}"
            )

    def _update_progress_bar(
        self,
        progress,
        record: RealTimePropagationStep,
    ) -> None:
        diagnostics = {
            "t": f"{record.time:.6g}",
            "norm": f"{record.norm:.9f}",
        }
        if self.integrator == "crank-nicolson":
            diagnostics.update(
                iterations=record.linear_iterations,
                residual=f"{record.linear_residual_norm:.2e}",
            )
        else:
            diagnostics.update(
                calls=record.krylov_operator_calls,
                dimension=record.krylov_dimension,
                error=f"{record.krylov_error_estimate:.2e}",
            )
        progress.set_postfix(diagnostics, refresh=False)
        progress.update(1)


def _state_array(state) -> np.ndarray:
    values = np.asarray(state)
    if values.ndim == 0 or values.size == 0:
        raise ValueError("initial_state must be a nonempty array")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("initial_state must contain numeric values")
    if not np.isfinite(values).all():
        raise ValueError("initial_state must contain only finite values")
    return values.copy()


def _hamiltonian_action(hamiltonian, state, time, shape) -> np.ndarray:
    action = np.asarray(hamiltonian(state, time))
    if action.shape != shape:
        raise ValueError(f"hamiltonian returned shape {action.shape}; expected {shape}")
    if not np.issubdtype(action.dtype, np.number):
        raise TypeError("hamiltonian must return numeric values")
    if not np.isfinite(action).all():
        raise ValueError("hamiltonian returned non-finite values")
    return action


def _post_step_state(post_step, state, time, shape) -> np.ndarray:
    read_only_state = state.view()
    read_only_state.flags.writeable = False
    values = np.asarray(post_step(read_only_state, time))
    if values.shape != shape:
        raise ValueError(f"post_step returned shape {values.shape}; expected {shape}")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("post_step must return numeric values")
    if not np.isfinite(values).all():
        raise ValueError("post_step returned non-finite values")
    return values.copy()


def _observe_state(
    observer,
    state,
    accepted_step,
    time,
    diagnostics,
    *,
    final,
    checkpoint,
) -> None:
    if observer is None:
        return
    read_only_state = state.view()
    read_only_state.flags.writeable = False
    observer(
        read_only_state,
        int(accepted_step),
        float(time),
        diagnostics,
        bool(final),
        bool(checkpoint),
    )


def _inner_product_value(inner_product, left, right) -> complex:
    value = np.asarray(inner_product(left, right))
    if value.shape != ():
        raise ValueError("inner_product must return a scalar")
    result = complex(value)
    if not np.isfinite(result.real) or not np.isfinite(result.imag):
        raise ValueError("inner_product returned a non-finite value")
    return result


def _sampler_functions(samplers) -> dict[str, Callable]:
    if samplers is None:
        return {}
    if not isinstance(samplers, Mapping):
        raise TypeError("samplers must be a mapping from names to callables")
    result = {}
    for name, sampler in samplers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("sampler names must be nonempty strings")
        if not callable(sampler):
            raise TypeError(f"sampler {name!r} must be callable")
        result[name] = sampler
    return result


def _sample(state, time, samplers, storage, intervals, *, step, final=False) -> None:
    read_only_state = state.view()
    read_only_state.flags.writeable = False
    for name, sampler in samplers.items():
        if not final and step % intervals.get(name, 1):
            continue
        value = np.asarray(sampler(read_only_state, time))
        if not np.issubdtype(value.dtype, np.number):
            raise TypeError(f"sampler {name!r} must return numeric values")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"sampler {name!r} returned non-finite values")
        if storage[name] and value.shape != storage[name][0].shape:
            raise ValueError(f"sampler {name!r} changed its output shape")
        storage[name].append(value.copy())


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
    result = _nonnegative_real(value, name)
    if result == 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_real(value, name: str) -> float:
    result = _finite_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _optional_positive_integer(value, name: str) -> int | None:
    if value is None:
        return None
    return _positive_integer(value, name)


def _mapping_or_empty(values, name: str) -> dict[str, Any]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        return json.loads(json.dumps(dict(values), default=_metadata_json_value))
    except TypeError as exc:
        raise TypeError(f"{name} must contain only JSON-serializable values") from exc


def _metadata_json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _checkpoint_value(
    checkpoint: RealTimeCheckpoint | str | PathLike[str],
) -> RealTimeCheckpoint:
    if isinstance(checkpoint, RealTimeCheckpoint):
        return checkpoint
    if isinstance(checkpoint, (str, PathLike)):
        return load_real_time_checkpoint(checkpoint)
    raise TypeError("checkpoint must be a RealTimeCheckpoint or path")


def _checkpoint_destination(
    path,
    interval,
    *,
    overwrite: bool,
    previous_checkpoint: RealTimeCheckpoint | None,
) -> Path | None:
    if path is None:
        if interval is not None:
            raise ValueError("checkpoint_interval requires a checkpoint_path")
        return None
    if not isinstance(path, (str, PathLike)):
        raise TypeError("checkpoint_path must be a path-like value")
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"checkpoint directory does not exist: {destination.parent}"
        )
    same_as_source = (
        previous_checkpoint is not None
        and previous_checkpoint.source_path is not None
        and destination.absolute() == previous_checkpoint.source_path.absolute()
    )
    if destination.exists() and not overwrite and not same_as_source:
        raise FileExistsError(f"checkpoint already exists: {destination}")
    return destination
