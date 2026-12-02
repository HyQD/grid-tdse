"""Serial axial propagation for fixed-axis, vibrating diatomic ions."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np

from grid_tdse.real_time import (
    RealTimeCheckpoint,
    load_real_time_checkpoint,
    real_time_state_data_id,
)

from .absorbing_boundaries import TwoRadialAbsorbingBoundaries
from .coulomb import RadialCoulombMethod
from .dipole import AxialCoordinateDipole, DipoleGauge, _sum_axial_field_profiles
from .fixed_axis import FixedAxisDiatomicIonSpec
from .fixed_axis_diatomic import (
    FixedAxisDiatomicIonGroundStateResult,
    FixedAxisNonBornOppenheimerDiatomicIonGroundState,
)
from .fixed_axis_observables import (
    FixedAxisDiatomicIonDynamicsResult,
    FixedAxisDiatomicIonObservableEvaluator,
)
from .fixed_axis_state_archive import (
    FixedAxisDiatomicIonState,
    fixed_axis_compatibility_metadata,
    save_fixed_axis_diatomic_state,
)
from .grids import FEMDVRGridSpec
from .observables import validated_state
from .preconditioner import build_two_radial_real_time_preconditioner
from .system import RadialOperatorMode
from .tdse import (
    Sampler,
    _axial_fields,
    _build_two_radial_propagator,
    _field_gauge,
    _json_value,
    _real_time_integrator_options,
    _validate_velocity_gauge_initial_vector_potential,
)


class FixedAxisNonBornOppenheimerDiatomicIonTDSE:
    """Propagate a fixed-axis state with a lab-z electric field.

    Supply a wavefunction with the full propagation shape, a compatible
    fixed-axis Davidson result, or use ``initial_state_policy="compute"``.
    In velocity gauge, ground-state initialization requires zero vector
    potential at the initial time. An explicit array is taken in the selected
    gauge at that time. The scalar term quadratic in the vector potential is
    omitted. The wavefunction retains the supplied normalization and may
    lose norm through radial masks or CAPs.
    """

    nuclear_motion = "fixed_axis"

    def __init__(
        self,
        system: str,
        *,
        electronic_grid: FEMDVRGridSpec,
        internuclear_grid: FEMDVRGridSpec,
        initial_state: (
            np.ndarray | FixedAxisDiatomicIonGroundStateResult
            | FixedAxisDiatomicIonState | None
        ) = None,
        initial_state_policy: Literal["require", "compute"] = "require",
        ground_state_options: Mapping[str, Any] | None = None,
        fields=(),
        field_gauge: DipoleGauge = "length",
        l_max: int = 2,
        m: int = 0,
        lambda_max: int | None = None,
        codata_set: str = "2022",
        radial_coulomb_method: RadialCoulombMethod = "poisson",
        integrator: Literal["sil", "sia", "crank-nicolson"] = "sil",
        integrator_options: Mapping[str, Any] | None = None,
        initial_time: float = 0.0,
        final_time: float,
        time_step: float,
        mask_r=None,
        mask_R=None,
        cap_r=None,
        cap_R=None,
        radial_probability_interval: int | None = 1,
        dipole_reference: float | None = None,
        samplers: Mapping[str, Sampler] | None = None,
        checkpoint_path: str | PathLike[str] | None = None,
        checkpoint_interval: int | None = None,
        checkpoint_overwrite: bool = False,
        final_state_path: str | PathLike[str] | None = None,
        final_state_overwrite: bool = False,
        progress_interval: int | None = 10,
        radial_operator_mode: RadialOperatorMode = "global",
    ) -> None:
        if integrator not in ("sil", "sia", "crank-nicolson"):
            raise ValueError(
                "fixed-axis integrator must be 'sil', 'sia', or 'crank-nicolson'"
            )
        if initial_state_policy not in ("require", "compute"):
            raise ValueError("initial_state_policy must be 'require' or 'compute'")
        if initial_state_policy == "compute" and initial_state is not None:
            raise ValueError("omit initial_state when initial_state_policy='compute'")
        if initial_state_policy != "compute" and ground_state_options is not None:
            raise ValueError(
                "ground_state_options requires initial_state_policy='compute'"
            )

        self.field_gauge = _field_gauge(field_gauge)
        self.fields, self._field_metadata = _axial_fields(fields, self.field_gauge)
        options = _real_time_integrator_options(integrator, integrator_options)
        self.integrator_options = options
        self.propagator = _build_two_radial_propagator(
            integrator,
            options,
            initial_time=initial_time,
            final_time=final_time,
            time_step=time_step,
            progress_interval=progress_interval,
        )
        if initial_state_policy == "compute" or isinstance(
            initial_state, FixedAxisDiatomicIonGroundStateResult
        ):
            _validate_velocity_gauge_initial_vector_potential(
                self.fields,
                gauge=self.field_gauge,
                initial_time=self.propagator.initial_time,
            )
        self.samplers = {} if samplers is None else dict(samplers)
        reserved = self.samplers.keys() & {
            "energy_numerator", "dipole_numerators", "radial_marginals"
        }
        if reserved:
            names = ", ".join(sorted(reserved))
            raise ValueError(f"fixed-axis sampler names are reserved: {names}")
        if radial_probability_interval is not None and (
            isinstance(radial_probability_interval, (bool, np.bool_))
            or not isinstance(radial_probability_interval, (int, np.integer))
            or radial_probability_interval < 1
        ):
            raise ValueError(
                "radial_probability_interval must be a positive integer or None"
            )
        self.radial_probability_interval = (
            None if radial_probability_interval is None
            else int(radial_probability_interval)
        )
        self.dipole_reference = (
            None if dipole_reference is None else float(dipole_reference)
        )
        if self.dipole_reference is not None and not np.isfinite(self.dipole_reference):
            raise ValueError("dipole_reference must be finite")
        self.checkpoint_path = (
            None if checkpoint_path is None else Path(checkpoint_path)
        )
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_overwrite = checkpoint_overwrite
        self.final_state_path = (
            None if final_state_path is None else Path(final_state_path)
        )
        self.final_state_overwrite = final_state_overwrite
        specification = FixedAxisDiatomicIonSpec(
            system,
            electronic_grid,
            internuclear_grid,
            l_max=l_max,
            m=m,
            lambda_max=lambda_max,
            codata_set=codata_set,
            radial_coulomb_method=radial_coulomb_method,
        )
        self.parameters = specification.parameters
        preconditioner = options.get("preconditioner", True)
        needs_global_operators = radial_operator_mode == "global" or (
            integrator == "crank-nicolson"
            and preconditioner is not False
            and preconditioner is not None
        )
        self.representation = specification.build(
            radial_operator_mode="global" if needs_global_operators else "element-local"
        )
        self.absorbing_boundaries = TwoRadialAbsorbingBoundaries(
            self.representation,
            mask1=mask_r,
            mask2=mask_R,
            cap1=cap_r,
            cap2=cap_R,
        )
        if integrator == "sil" and self.absorbing_boundaries.has_cap:
            raise ValueError("a CAP requires 'sia' or 'crank-nicolson'")
        compact = self.representation._system
        self.field_free_hamiltonian = self.representation.hamiltonian(
            radial_operator_mode=radial_operator_mode
        )
        # AxialCoordinateDipole applies minus its coupling times the position.
        self._electronic_dipole = AxialCoordinateDipole(
            compact,
            1,
            gauge="length",
            coupling=-self.parameters.electronic_reduced_charge,
            radial_operator_mode=radial_operator_mode,
        )
        self._stretch_dipole = (
            self.parameters.internuclear_reduced_charge * self.representation.grid2.r
        )
        self.observable_evaluator = FixedAxisDiatomicIonObservableEvaluator(
            self.representation, self.field_free_hamiltonian, self._electronic_dipole
        )
        self.radial_operator_mode = radial_operator_mode
        if self.field_gauge == "velocity":
            self._electronic_velocity_coupling = AxialCoordinateDipole(
                compact,
                1,
                gauge="velocity",
                coupling=-self.parameters.electronic_velocity_coupling,
                radial_operator_mode=radial_operator_mode,
            )
            self._field_action = self._velocity_coupling
        else:
            self._field_action = self.dipole
        self.preconditioner = None
        if integrator == "crank-nicolson":
            self.preconditioner = build_two_radial_real_time_preconditioner(
                compact,
                self.propagator.time_step,
                preconditioner,
                options=options.get("preconditioner_options"),
            )
        if initial_state_policy == "compute":
            ground_state_options = {
                "progress_interval": progress_interval,
                **(ground_state_options or {}),
            }
            initial_state = FixedAxisNonBornOppenheimerDiatomicIonGroundState(
                specification.system,
                electronic_grid=specification.electronic_grid,
                internuclear_grid=specification.internuclear_grid,
                l_max=specification.l_max,
                m=specification.m,
                lambda_max=specification.lambda_max,
                codata_set=specification.codata_set,
                radial_coulomb_method=specification.radial_coulomb_method,
                radial_operator_mode=radial_operator_mode,
                **ground_state_options,
            ).solve()
        self.ground_state = None
        if isinstance(initial_state, FixedAxisDiatomicIonGroundStateResult):
            if not initial_state.converged:
                raise ValueError("fixed-axis Davidson ground state did not converge")
            self.ground_state = initial_state
            initial_state = initial_state.embed_into(self.representation)
        if isinstance(initial_state, FixedAxisDiatomicIonState):
            stored_potential = initial_state.snapshot.dynamics.get(
                "state_vector_potential"
            )
            if stored_potential is not None and not np.isclose(
                stored_potential,
                self._state_vector_potential(self.propagator.initial_time),
                atol=1.0e-14,
                rtol=0.0,
            ):
                raise ValueError(
                    "archived state's vector potential differs from the initial "
                    "vector potential"
                )
            initial_state = initial_state.state_for(self.representation)

        self.initial_state = None
        if initial_state is not None:
            values = validated_state(compact, initial_state)
            norm = self.representation.inner_product(values, values).real
            if not np.isfinite(norm) or norm <= 0.0:
                raise ValueError("initial_state must have finite positive norm")
            self.initial_state = values.astype(np.result_type(values.dtype, complex))

        self.compatibility_metadata = fixed_axis_compatibility_metadata(
            self.representation
        )

    def dipole(self, state: np.ndarray) -> np.ndarray:
        """Apply the physical internal dipole D_z in the Jacobi coordinates."""

        result = self._electronic_dipole.apply(state)
        if self.parameters.internuclear_reduced_charge != 0.0:
            result += self._stretch_dipole * state
        return result

    def _velocity_coupling(self, state: np.ndarray) -> np.ndarray:
        """Apply the charge-to-mass weighted sum of canonical momenta."""

        result = self._electronic_velocity_coupling.apply(state)
        coefficient = self.parameters.internuclear_velocity_coupling
        if coefficient != 0.0:
            grid = self.representation.grid2
            if self.radial_operator_mode == "element-local":
                derivative = grid.apply_local_first_derivative(state, axis=-1)
            else:
                derivative = state @ grid.first_derivative(0).T
            result -= 1j * coefficient * derivative
        return result

    def hamiltonian(self, state: np.ndarray, time: float) -> np.ndarray:
        """Apply the field-free and selected gauge interaction terms."""

        result = self.field_free_hamiltonian(state)
        if self.absorbing_boundaries.has_cap:
            result = result + self.absorbing_boundaries.cap_action(state)
        amplitude = _sum_axial_field_profiles(self.fields, time)
        if amplitude == 0.0:
            return result
        interaction = self._field_action(state)
        interaction *= -amplitude
        interaction += result
        return interaction

    def run(self, *, progress: bool = True) -> FixedAxisDiatomicIonDynamicsResult:
        """Propagate a copy of the prepared state and return the trajectory."""

        if self.initial_state is None:
            raise ValueError(
                "provide initial_state or use initial_state_policy='compute'"
            )
        reference = self.dipole_reference
        if reference is None:
            reference = self.observable_evaluator.reference_dipole(self.initial_state)
        return self._propagate(self.initial_state, None, reference, progress)

    __call__ = run

    def resume(
        self,
        checkpoint: RealTimeCheckpoint | str | PathLike[str],
        *,
        progress: bool = True,
    ) -> FixedAxisDiatomicIonDynamicsResult:
        """Resume an incomplete stage, starting at the checkpoint current time."""

        stored = (
            checkpoint if isinstance(checkpoint, RealTimeCheckpoint)
            else load_real_time_checkpoint(checkpoint)
        )
        stored.validate_compatibility(self.compatibility_metadata)
        reference = self.dipole_reference
        if reference is None:
            reference = stored.latest_segment.dynamics["dipole_reference"]
        return self._propagate(stored.state, stored, reference, progress)

    def _propagate(self, initial_state, checkpoint, reference, progress):
        if not isinstance(progress, (bool, np.bool_)):
            raise TypeError("progress must be boolean")
        checkpoint_path = self.checkpoint_path
        checkpoint_interval = self.checkpoint_interval
        if checkpoint is not None:
            if checkpoint_path is None:
                checkpoint_path = checkpoint.source_path
            if checkpoint_interval is None:
                checkpoint_interval = checkpoint.latest_segment.checkpoint_interval

        if self.final_state_path is not None:
            if checkpoint_path is not None and (
                self.final_state_path.resolve() == checkpoint_path.resolve()
            ):
                raise ValueError(
                    "final_state_path and checkpoint_path must be distinct"
                )
            if not self.final_state_path.parent.is_dir():
                raise FileNotFoundError(
                    "final state directory does not exist: "
                    f"{self.final_state_path.parent}"
                )
            if self.final_state_path.exists() and not self.final_state_overwrite:
                raise FileExistsError(
                    f"final state already exists: {self.final_state_path}"
                )

        evaluator = self.observable_evaluator

        def dipole_sample(state, time):
            electronic, total = evaluator.dipoles(state)
            norm = self.representation.inner_product(state, state).real
            return electronic, total, total - reference * norm

        samplers = {
            **self.samplers,
            "energy_numerator": evaluator.energy,
            "dipole_numerators": dipole_sample,
        }
        intervals = {}
        if self.radial_probability_interval is not None:
            samplers["radial_marginals"] = evaluator.marginal_sample
            intervals["radial_marginals"] = self.radial_probability_interval

        dynamics = {
            "field_gauge": self.field_gauge,
            "fields": self._field_metadata,
            "absorbing_boundaries": self.absorbing_boundaries.metadata,
            "integrator_options": _json_value(self.integrator_options),
            "radial_operator_mode": self.radial_operator_mode,
            "dipole_reference": reference,
        }
        if checkpoint_path is not None or checkpoint is not None:
            dynamics["field_samples_id"] = self._field_samples_id(checkpoint)

        propagate = self.propagator.propagate
        source = initial_state
        if checkpoint is not None:
            propagate = self.propagator.resume
            source = checkpoint
        configured_interval = self.propagator.progress_interval
        if not progress:
            self.propagator.progress_interval = None
        try:
            result = propagate(
                source,
                self.hamiltonian,
                self.representation.inner_product,
                preconditioner=self.preconditioner,
                samplers=samplers,
                sample_intervals=intervals,
                post_step=(
                    self.absorbing_boundaries.apply_mask
                    if self.absorbing_boundaries.has_mask else None
                ),
                checkpoint_path=checkpoint_path,
                checkpoint_interval=checkpoint_interval,
                checkpoint_overwrite=self.checkpoint_overwrite,
                compatibility_metadata=self.compatibility_metadata,
                dynamics_metadata=dynamics,
            )
        finally:
            self.propagator.progress_interval = configured_interval

        if self.final_state_path is not None:
            save_fixed_axis_diatomic_state(
                self.final_state_path,
                self.representation,
                result.state,
                time=result.final_time,
                accepted_step=result.n_steps,
                dynamics={
                    **dynamics,
                    "state_vector_potential": self._state_vector_potential(
                        result.final_time
                    ),
                },
                integrator=self.propagator.integrator_metadata,
                parent_state_data_id=real_time_state_data_id(initial_state),
                overwrite=self.final_state_overwrite,
            )
        return FixedAxisDiatomicIonDynamicsResult(
            **vars(result), electronic_grid_size=self.representation.grid1.n_points
        )

    def _state_vector_potential(self, time: float) -> float:
        if self.field_gauge == "velocity":
            return _sum_axial_field_profiles(self.fields, time)
        return 0.0

    def _field_samples_id(self, checkpoint) -> str:
        """Identify values at the original stage's integrator evaluation nodes."""

        digest = hashlib.sha256()
        if not self.fields:
            return digest.hexdigest()
        times = self.propagator.propagation_times
        dt = self.propagator.time_step
        if checkpoint is not None:
            segment = checkpoint.latest_segment
            dt = segment.time_step
            steps = round((segment.target_final_time - segment.initial_time) / dt)
            times = np.linspace(
                segment.initial_time, segment.target_final_time, steps + 1
            )
        refinements = (
            0 if self.propagator.integrator == "crank-nicolson"
            else self.propagator.max_krylov_refinements
        )
        # SIL and SIA can bisect rejected steps and reevaluate the field.
        chunk_size = 128
        for begin in range(0, times.size - 1, chunk_size):
            starts = times[begin : min(begin + chunk_size, times.size - 1)]
            step_size = dt
            for level in range(refinements + 1):
                midpoint = starts + 0.5 * step_size
                amplitudes = np.fromiter(
                    (_sum_axial_field_profiles(self.fields, time) for time in midpoint),
                    dtype="<f8",
                    count=midpoint.size,
                )
                digest.update(amplitudes.tobytes())
                if level < refinements:
                    starts = np.column_stack((starts, midpoint)).ravel()
                    step_size *= 0.5
        return digest.hexdigest()
