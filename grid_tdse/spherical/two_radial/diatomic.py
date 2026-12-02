"""High-level ground states for non-Born--Oppenheimer diatomic ions."""

import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from matter_field_params import (
    get_reduced_masses_and_charges_3body,
    predefined_3body_systems,
)

from grid_tdse.ground_state import (
    DavidsonGroundStateSolver,
    GroundStateEigenResult,
    GroundStateResult,
    ImaginaryTimeGroundStateSolver,
    LanczosGroundStateSolver,
)

from .angular import AngularBasisSpec, CoulombMultipoleSpec, Parity
from .coulomb import CoulombTerm, RadialCoulombMethod
from .grids import FEMDVRGridSpec
from .ground_state_sampling import (
    DiatomicIonGroundStateReporter,
    DiatomicIonGroundStateSample,
    ground_state_sample_metadata,
)
from .observables import (
    AngularMomentumExpectations,
    DiatomicIonObservableEvaluator,
    DiatomicIonObservables,
    angular_momentum_expectations,
    diagonal_angular_expectation,
    validated_state,
)
from .preconditioner import (
    TwoRadialDiagonalDavidsonPreconditioner,
    TwoRadialOneBodyDavidsonPreconditioner,
    TwoRadialOneBodyPreconditioner,
    lowest_weighted_eigenstate,
)
from .state_archive import TwoRadialState, load_two_radial_state
from .system import (
    CoordinateSpec,
    CoulombKernelMode,
    RadialKernelMode,
    RadialOperatorMode,
    TwoRadialSystem,
    TwoRadialSystemSpec,
    radial_potential,
)

InitialState = (
    Literal["product"]
    | str
    | PathLike[str]
    | np.ndarray
    | TwoRadialState
)
SerialGroundStateResult = GroundStateResult | GroundStateEigenResult
SerialGroundStateSolverName = Literal["itp", "lanczos", "davidson"]
DavidsonPreconditionerName = Literal[
    "identity",
    "diagonal",
    "one-body-spectral",
]


@dataclass(frozen=True)
class DiatomicIonParameters:
    """Masses, charges, and nuclear-center coordinate factors in atomic units."""

    name: str
    particles: tuple[str, str, str]
    codata_set: str
    internuclear_reduced_mass: float
    electronic_reduced_mass: float
    internuclear_reduced_charge: float
    electronic_reduced_charge: float
    reference_mass: float
    partner_mass: float
    electron_mass: float
    reference_charge: float
    partner_charge: float
    electron_charge: float
    reference_center_scale: float
    partner_center_scale: float

    @property
    def has_identical_pair(self) -> bool:
        """Whether the two particles defining the internuclear coordinate match."""

        return self.particles[0] == self.particles[1]

    @property
    def internuclear_velocity_coupling(self) -> float:
        r"""Return the velocity-gauge coefficient ``nu_R = xi_R / mu_R``."""

        return self.internuclear_reduced_charge / self.internuclear_reduced_mass

    @property
    def electronic_velocity_coupling(self) -> float:
        r"""Return the velocity-gauge coefficient ``nu_e = xi_e / mu_e``."""

        return self.electronic_reduced_charge / self.electronic_reduced_mass


@dataclass(frozen=True)
class DiatomicIonGroundStateResult:
    """Physical setup and iteration result for a diatomic-ion ground state."""

    parameters: DiatomicIonParameters
    inversion_parity: Parity
    pair_exchange_parity: Parity | None
    symmetry_adapted_basis: bool
    representation: TwoRadialSystem
    initial_state: np.ndarray
    ground_state: SerialGroundStateResult
    solver_name: SerialGroundStateSolverName
    solver_options: Mapping[str, object]
    initial_state_provenance: Mapping[str, object] | None
    initial_angular_momentum: AngularMomentumExpectations
    angular_momentum: AngularMomentumExpectations
    inversion_expectation: float
    pair_exchange_expectation: float | None
    initial_observables: DiatomicIonObservables
    observables: DiatomicIonObservables
    samples: tuple[DiatomicIonGroundStateSample, ...]
    sample_interval: int | None
    radial_operator_mode: RadialOperatorMode = "global"

    @property
    def state(self) -> np.ndarray:
        return self.ground_state.state

    @property
    def energy(self) -> float:
        return self.ground_state.energy

    @property
    def converged(self) -> bool:
        return self.ground_state.converged

    @property
    def iterations(self) -> int:
        return self.ground_state.iterations

    @property
    def integrator(self) -> str | None:
        if isinstance(self.ground_state, GroundStateResult):
            return self.ground_state.integrator
        return None

    @property
    def norm(self) -> float:
        return self.ground_state.norm

    @property
    def imaginary_time(self) -> float | None:
        if isinstance(self.ground_state, GroundStateResult):
            return self.ground_state.imaginary_time
        return None

    @property
    def history(self):
        return self.ground_state.history

    @property
    def state_change(self) -> float:
        return self.ground_state.state_change

    @property
    def residual_norm(self) -> float:
        return self.ground_state.residual_norm

    @property
    def termination_reason(self) -> str:
        return self.ground_state.termination_reason

    def save(
        self, path: str | PathLike[str], *, overwrite: bool = False
    ) -> Path:
        """Save the returned state and its complete representation metadata."""

        from .state_archive import save_two_radial_state

        symmetry = {
            "inversion_parity": self.inversion_parity,
            "pair_exchange_parity": self.pair_exchange_parity,
            "symmetry_adapted_basis": self.symmetry_adapted_basis,
            "M_tot": self.representation.M_tot,
        }
        calculation = {
            "method": (
                "imaginary_time_propagation"
                if self.solver_name == "itp"
                else "direct_eigensolver"
            ),
            "solver": self.solver_name,
            "solver_options": dict(self.solver_options),
            "integrator": self.integrator,
            "radial_operator_mode": self.radial_operator_mode,
            "energy": self.energy,
            "norm": self.norm,
            "converged": self.converged,
            "iterations": self.iterations,
            "imaginary_time": self.imaginary_time,
            "state_change": self.state_change,
            "residual_norm": self.residual_norm,
            "termination_reason": self.termination_reason,
            "total_l_squared": self.angular_momentum.total_l_squared,
            "total_l_z": self.angular_momentum.total_l_z,
            "inversion_expectation": self.inversion_expectation,
            "pair_exchange_expectation": self.pair_exchange_expectation,
            "observables": asdict(self.observables),
            "sample_interval": self.sample_interval,
            "samples": ground_state_sample_metadata(self.samples),
            "initial_state": (
                None
                if self.initial_state_provenance is None
                else dict(self.initial_state_provenance)
            ),
        }
        if isinstance(self.ground_state, GroundStateEigenResult):
            calculation.update(
                {
                    "restarts": self.ground_state.restarts,
                    "hamiltonian_actions": (
                        self.ground_state.hamiltonian_actions
                    ),
                    "preconditioner_applications": (
                        self.ground_state.preconditioner_applications
                    ),
                    "maximum_subspace_dimension": (
                        self.ground_state.maximum_subspace_dimension
                    ),
                    "final_subspace_dimension": (
                        self.ground_state.final_subspace_dimension
                    ),
                }
            )
        return save_two_radial_state(
            path,
            self.state,
            self.representation,
            physical_state={
                "system_family": "non_bo_diatomic_ion",
                "system": self.parameters.name,
                "state_index": 0,
                "parameters": asdict(self.parameters),
                "symmetry": symmetry,
            },
            calculation=calculation,
            overwrite=overwrite,
        )


class NonBornOppenheimerDiatomicIonGroundState:
    r"""Configure and solve a field-free three-body diatomic ion.

    The electronic coordinate ``r`` is measured from the center of mass of
    the two positive particles, and ``R`` joins those particles.  The native
    symmetry inputs are total inversion parity and, when the positive pair is
    identical, pair-exchange parity.  Compact molecular labels such as
    ``"sp"`` are deliberately not part of this interface.

    Only FEM-DVR is supported at this stage.  ``l_max`` and ``m_max`` apply to
    both coordinates; the complete magnetic range is required so that total
    orbital angular momentum is represented without an axial truncation. Set
    ``M_tot`` to a conserved total magnetic quantum number for compact
    angular-pair storage, or leave it as ``None`` for the full legacy
    representation. ``radial_coulomb_method`` selects either the FEM-DVR
    Poisson construction or direct evaluation of the analytic radial
    multipole expression. ``solver`` selects the established ITP path, a
    thick-restarted Hermitian Lanczos solve, or Davidson with a selectable
    physical preconditioner. A compatible lower-``l_max`` state archive may
    be passed directly as ``initial_state`` and is embedded into the target
    angular representation. ``wf_representation="uncoupled"`` preserves this
    default interface. ``wf_representation="coupled"`` dispatches once to the
    coupled Davidson path, which instead accepts ``l1_max``, ``l2_max``, and
    ``L_max``. Use ``nuclear_motion="fixed_axis"`` for a Davidson solve with
    vibrational motion along a fixed molecular axis.
    """

    _CANONICAL_NAMES = {
        ("proton", "proton", "electron"): "H2+",
        ("deuteron", "proton", "electron"): "HD+",
        ("deuteron", "deuteron", "electron"): "D2+",
    }

    def __new__(
        cls,
        *args,
        wf_representation: Literal["uncoupled", "coupled"] = "uncoupled",
        nuclear_motion: Literal["rotating", "fixed_axis"] = "rotating",
        **kwargs,
    ):
        if cls is NonBornOppenheimerDiatomicIonGroundState:
            if nuclear_motion == "fixed_axis":
                if wf_representation != "uncoupled":
                    raise ValueError(
                        "fixed-axis ground states require wf_representation='uncoupled'"
                    )
                from .fixed_axis_diatomic import (
                    FixedAxisNonBornOppenheimerDiatomicIonGroundState,
                )

                return FixedAxisNonBornOppenheimerDiatomicIonGroundState(
                    *args, **kwargs
                )
            if nuclear_motion != "rotating":
                raise ValueError(
                    "nuclear_motion must be 'rotating' or 'fixed_axis'"
                )
            if wf_representation == "coupled":
                from .coupled_diatomic import (
                    CoupledNonBornOppenheimerDiatomicIonGroundState,
                )

                return object.__new__(
                    CoupledNonBornOppenheimerDiatomicIonGroundState
                )
            if wf_representation != "uncoupled":
                raise ValueError(
                    "wf_representation must be 'uncoupled' or 'coupled'"
                )
        return super().__new__(cls)

    def __init__(
        self,
        system: str,
        *,
        wf_representation: Literal["uncoupled", "coupled"] = "uncoupled",
        nuclear_motion: Literal["rotating"] = "rotating",
        electronic_grid: FEMDVRGridSpec,
        internuclear_grid: FEMDVRGridSpec,
        inversion_parity: Parity,
        pair_exchange_parity: Parity | None,
        symmetry_adapted_basis: bool = True,
        l_max: int = 2,
        m_max: int | None = None,
        lambda_max: int | None = None,
        mu_max: int | None = None,
        M_tot: int | None = None,
        radial_coulomb_method: RadialCoulombMethod = "poisson",
        codata_set: str = "2022",
        initial_state: InitialState = "product",
        solver: SerialGroundStateSolverName = "itp",
        time_step: float = 0.25,
        max_iterations: int = 1_000,
        energy_tolerance: float = 1.0e-10,
        state_tolerance: float = 1.0e-8,
        residual_tolerance: float = 1.0e-8,
        integrator: Literal[
            "crank-nicolson",
            "sil",
            "sia",
            "exponential-euler",
        ] = "crank-nicolson",
        linear_solver: str = "bicgstab",
        linear_rtol: float = 0.0,
        linear_atol: float = 1.0e-12,
        linear_max_iterations: int | None = None,
        gmres_restart: int | None = None,
        max_krylov_dimension: int = 20,
        krylov_rtol: float = 1.0e-10,
        krylov_atol: float = 0.0,
        max_krylov_refinements: int = 8,
        krylov_reorthogonalize: bool = True,
        krylov_breakdown_tolerance: float = 1.0e-14,
        maximum_subspace_dimension: int | None = 30,
        retained_ritz_vectors: int = 4,
        eigensolver_breakdown_tolerance: float = 1.0e-14,
        eigensolver_reorthogonalization: Literal[
            "if-needed", "always"
        ] = "always",
        eigensolver_reorthogonalization_threshold: float = 0.5,
        eigensolver_hermiticity_tolerance: float = 1.0e-10,
        eigensolver_reality_tolerance: float = 1.0e-12,
        track_subspace_orthogonality: bool = True,
        davidson_preconditioner: DavidsonPreconditionerName = (
            "one-body-spectral"
        ),
        davidson_relative_floor: float = 1.0e-8,
        davidson_absolute_floor: float = 1.0e-12,
        davidson_level_shift: float = 0.0,
        progress_interval: int | None = 10,
        sample_interval: int | None = 10,
        log_path: str | PathLike[str] | None = None,
        log_overwrite: bool = False,
        use_preconditioner: bool = True,
        radial_operator_mode: RadialOperatorMode = "global",
        tile_size: int = 2048,
        coulomb_kernel: CoulombKernelMode = "reference",
        radial_kernel: RadialKernelMode = "reference",
    ) -> None:
        if wf_representation != "uncoupled":
            raise ValueError(
                "the uncoupled constructor requires "
                "wf_representation='uncoupled'"
            )
        self.wf_representation = "uncoupled"
        self.parameters = _diatomic_parameters(system, codata_set)
        self.inversion_parity = _parity(inversion_parity, "inversion_parity")
        self.pair_exchange_parity = _pair_exchange_parity(
            pair_exchange_parity, self.parameters
        )
        if not isinstance(symmetry_adapted_basis, (bool, np.bool_)):
            raise TypeError("symmetry_adapted_basis must be boolean")
        self.symmetry_adapted_basis = bool(symmetry_adapted_basis)
        if self.symmetry_adapted_basis and not self.parameters.has_identical_pair:
            warnings.warn(
                f"symmetry_adapted_basis=True has no effect for "
                f"{self.parameters.name}: the particles defining the "
                "internuclear coordinate are distinguishable, so "
                "pair-exchange symmetry cannot reduce the angular bases",
                UserWarning,
                stacklevel=2,
            )
        if solver not in {"itp", "lanczos", "davidson"}:
            raise ValueError(
                "solver must be 'itp', 'lanczos', or 'davidson'"
            )
        self.solver_name: SerialGroundStateSolverName = solver
        if not isinstance(use_preconditioner, (bool, np.bool_)):
            raise TypeError("use_preconditioner must be boolean")
        self.use_preconditioner = bool(use_preconditioner)
        if self.solver_name == "itp" and integrator in (
            "sil",
            "sia",
            "exponential-euler",
        ) and self.use_preconditioner:
            raise ValueError(
                f"use_preconditioner=True is not supported by integrator "
                f"{integrator!r}"
            )

        if not isinstance(electronic_grid, FEMDVRGridSpec):
            raise TypeError("electronic_grid must be a FEMDVRGridSpec")
        if not isinstance(internuclear_grid, FEMDVRGridSpec):
            raise TypeError("internuclear_grid must be a FEMDVRGridSpec")
        self.electronic_grid_spec = electronic_grid
        self.internuclear_grid_spec = internuclear_grid

        self.l_max = _nonnegative_integer(l_max, "l_max")
        self.m_max = (
            self.l_max if m_max is None else _nonnegative_integer(m_max, "m_max")
        )
        if self.m_max != self.l_max:
            raise ValueError(
                "m_max must equal l_max in the rotationally invariant "
                "diatomic-ion interface"
            )
        self.lambda_max = (
            2 * self.l_max
            if lambda_max is None
            else _nonnegative_integer(lambda_max, "lambda_max")
        )
        if self.lambda_max > 2 * self.l_max:
            raise ValueError("lambda_max must not exceed 2*l_max")
        self.mu_max = (
            self.lambda_max
            if mu_max is None
            else _nonnegative_integer(mu_max, "mu_max")
        )
        if self.mu_max > self.lambda_max:
            raise ValueError("mu_max must not exceed lambda_max")
        if self.mu_max > 2 * self.m_max:
            raise ValueError("mu_max must not exceed 2*m_max")
        self.M_tot = M_tot
        self.radial_coulomb_method = radial_coulomb_method
        self.radial_operator_mode = radial_operator_mode
        self.sample_interval = _optional_positive_integer(
            sample_interval, "sample_interval"
        )
        self.log_path = None if log_path is None else Path(log_path)
        if not isinstance(log_overwrite, (bool, np.bool_)):
            raise TypeError("log_overwrite must be boolean")
        self.log_overwrite = bool(log_overwrite)

        electron_parity, pair_parity = self._coordinate_parities()
        electron_basis = AngularBasisSpec(
            self.l_max,
            self.m_max,
            coordinate_parity=electron_parity,
        )
        pair_basis = AngularBasisSpec(
            self.l_max,
            self.m_max,
            coordinate_parity=pair_parity,
        )
        multipoles = CoulombMultipoleSpec(
            self.lambda_max,
            self.mu_max,
            lambda_parity=(1 if self.parameters.has_identical_pair else None),
        )

        p = self.parameters
        specification = TwoRadialSystemSpec(
            coordinate1=CoordinateSpec(
                grid=electronic_grid,
                basis=electron_basis,
                kinetic_prefactor=-0.5 / p.electronic_reduced_mass,
            ),
            coordinate2=CoordinateSpec(
                grid=internuclear_grid,
                basis=pair_basis,
                kinetic_prefactor=-0.5 / p.internuclear_reduced_mass,
                one_body_terms=(
                    radial_potential(
                        lambda radius: p.reference_charge * p.partner_charge / radius
                    ),
                ),
            ),
            multipoles=multipoles,
            coulomb_terms=(
                CoulombTerm(
                    p.reference_center_scale,
                    p.electron_charge * p.reference_charge,
                ),
                CoulombTerm(
                    p.partner_center_scale,
                    p.electron_charge * p.partner_charge,
                ),
            ),
            M_tot=M_tot,
            radial_coulomb_method=radial_coulomb_method,
        )
        self.specification = specification
        needs_global_operators = radial_operator_mode == "global" or (
            self.solver_name == "itp"
            and integrator == "crank-nicolson"
            and self.use_preconditioner
        ) or (
            self.solver_name == "davidson"
            and davidson_preconditioner != "identity"
        )
        self.representation = specification.build(
            radial_operator_mode=(
                "global" if needs_global_operators else "element-local"
            )
        )
        self.hamiltonian = self.representation.hamiltonian(
            tile_size=tile_size,
            radial_operator_mode=radial_operator_mode,
            coulomb_kernel=coulomb_kernel,
            radial_kernel=radial_kernel,
        )

        common_eigensolver_options = {
            "max_iterations": max_iterations,
            "maximum_subspace_dimension": maximum_subspace_dimension,
            "retained_ritz_vectors": retained_ritz_vectors,
            "residual_tolerance": residual_tolerance,
            "breakdown_tolerance": eigensolver_breakdown_tolerance,
            "reorthogonalization": eigensolver_reorthogonalization,
            "reorthogonalization_threshold": (
                eigensolver_reorthogonalization_threshold
            ),
            "hermiticity_tolerance": eigensolver_hermiticity_tolerance,
            "reality_tolerance": eigensolver_reality_tolerance,
            "track_orthogonality": track_subspace_orthogonality,
            "progress_interval": progress_interval,
        }
        if self.solver_name == "itp":
            self.solver = ImaginaryTimeGroundStateSolver(
                time_step=time_step,
                max_iterations=max_iterations,
                energy_tolerance=energy_tolerance,
                state_tolerance=state_tolerance,
                residual_tolerance=residual_tolerance,
                integrator=integrator,
                linear_solver=linear_solver,
                linear_rtol=linear_rtol,
                linear_atol=linear_atol,
                linear_max_iterations=linear_max_iterations,
                gmres_restart=gmres_restart,
                max_krylov_dimension=max_krylov_dimension,
                krylov_rtol=krylov_rtol,
                krylov_atol=krylov_atol,
                max_krylov_refinements=max_krylov_refinements,
                krylov_reorthogonalize=krylov_reorthogonalize,
                krylov_breakdown_tolerance=krylov_breakdown_tolerance,
                progress_interval=progress_interval,
            )
            self.integrator = self.solver.integrator
            self.preconditioner = (
                TwoRadialOneBodyPreconditioner(
                    self.representation,
                    time_step,
                )
                if self.use_preconditioner
                else None
            )
            self.solver_options = {
                "time_step": time_step,
                "max_iterations": max_iterations,
                "energy_tolerance": energy_tolerance,
                "state_tolerance": state_tolerance,
                "residual_tolerance": residual_tolerance,
                "integrator": integrator,
                "linear_solver": linear_solver,
                "linear_rtol": linear_rtol,
                "linear_atol": linear_atol,
                "linear_max_iterations": linear_max_iterations,
                "gmres_restart": gmres_restart,
                "max_krylov_dimension": max_krylov_dimension,
                "krylov_rtol": krylov_rtol,
                "krylov_atol": krylov_atol,
                "max_krylov_refinements": max_krylov_refinements,
                "krylov_reorthogonalize": krylov_reorthogonalize,
                "krylov_breakdown_tolerance": (
                    krylov_breakdown_tolerance
                ),
                "use_preconditioner": self.use_preconditioner,
                "progress_interval": progress_interval,
            }
        else:
            solver_class = (
                LanczosGroundStateSolver
                if self.solver_name == "lanczos"
                else DavidsonGroundStateSolver
            )
            self.solver = solver_class(**common_eigensolver_options)
            self.integrator = None
            self.preconditioner = None
            self.solver_options = dict(common_eigensolver_options)
            if self.solver_name == "davidson":
                self.preconditioner = self._davidson_preconditioner(
                    davidson_preconditioner,
                    relative_floor=davidson_relative_floor,
                    absolute_floor=davidson_absolute_floor,
                    level_shift=davidson_level_shift,
                )
                self.solver_options.update(
                    {
                        "preconditioner": davidson_preconditioner,
                        "preconditioner_relative_floor": (
                            davidson_relative_floor
                        ),
                        "preconditioner_absolute_floor": (
                            davidson_absolute_floor
                        ),
                        "preconditioner_level_shift": (
                            davidson_level_shift
                        ),
                    }
                )
        self.initial_state_kind = "array"
        self.initial_state_provenance = None
        self.initial_state = self._prepare_initial_state(initial_state)
        self.observable_evaluator = DiatomicIonObservableEvaluator(
            self.representation,
            self.parameters,
        )

    @property
    def system_name(self) -> str:
        return self.parameters.name

    @property
    def basis_is_reduced(self) -> bool:
        """Whether pair exchange made coordinate-parity reduction possible."""

        return self.symmetry_adapted_basis and self.parameters.has_identical_pair

    def solve(self) -> DiatomicIonGroundStateResult:
        """Solve for the lowest state in the selected symmetry sector."""

        initial = self.initial_state.copy()
        with DiatomicIonGroundStateReporter(
            self.observable_evaluator,
            log_path=self.log_path,
            log_overwrite=self.log_overwrite,
        ) as reporter:
            solve_options = {
                "iteration_observer": reporter.observe,
                "observer_interval": self.sample_interval,
                "print_progress": False,
            }
            if self.solver_name in {"itp", "davidson"}:
                solve_options["preconditioner"] = self.preconditioner
            ground_state = self.solver.solve(
                initial,
                self.hamiltonian,
                self.representation.inner_product,
                **solve_options,
            )
        samples = tuple(reporter.samples)
        initial_observables = samples[0].observables
        final_observables = samples[-1].observables
        return DiatomicIonGroundStateResult(
            parameters=self.parameters,
            inversion_parity=self.inversion_parity,
            pair_exchange_parity=self.pair_exchange_parity,
            symmetry_adapted_basis=self.symmetry_adapted_basis,
            representation=self.representation,
            initial_state=initial,
            ground_state=ground_state,
            solver_name=self.solver_name,
            solver_options=self.solver_options,
            initial_state_provenance=self.initial_state_provenance,
            initial_angular_momentum=AngularMomentumExpectations(
                initial_observables.total_l_squared,
                initial_observables.total_l_z,
            ),
            angular_momentum=AngularMomentumExpectations(
                final_observables.total_l_squared,
                final_observables.total_l_z,
            ),
            inversion_expectation=final_observables.inversion,
            pair_exchange_expectation=final_observables.pair_exchange,
            initial_observables=initial_observables,
            observables=final_observables,
            samples=samples,
            sample_interval=self.sample_interval,
            radial_operator_mode=self.radial_operator_mode,
        )

    __call__ = solve

    def project_symmetry(self, state: np.ndarray) -> np.ndarray:
        """Project an array onto the requested inversion and pair symmetry."""

        state = np.asarray(state)
        if state.shape != self.representation.psi_shape:
            raise ValueError(
                f"state has shape {state.shape}; "
                f"expected {self.representation.psi_shape}"
            )
        projected = state.copy()
        for pair, (i, j) in enumerate(self.representation.angular_pairs.pairs):
            l_e = self.representation.basis1.states[i][0]
            l_R = self.representation.basis2.states[j][0]
            inversion = _l_parity(l_e + l_R)
            pair_exchange = _l_parity(l_R)
            if inversion != self.inversion_parity or (
                self.pair_exchange_parity is not None
                and pair_exchange != self.pair_exchange_parity
            ):
                if self.representation.uses_compact_angular_storage:
                    projected[pair] = 0
                else:
                    projected[i, j] = 0
        return projected

    def inversion_expectation(self, state: np.ndarray) -> float:
        return self._diagonal_angular_expectation(
            state,
            lambda l_e, l_R, m_e, m_R: _l_parity(l_e + l_R),
        )

    def pair_exchange_expectation(self, state: np.ndarray) -> float:
        if not self.parameters.has_identical_pair:
            raise ValueError(
                f"pair exchange parity is not defined for {self.system_name}"
            )
        return self._diagonal_angular_expectation(
            state,
            lambda l_e, l_R, m_e, m_R: _l_parity(l_R),
        )

    def angular_momentum_expectations(
        self, state: np.ndarray
    ) -> AngularMomentumExpectations:
        """Return ``<L_total**2>`` and ``<L_total,z>`` for a state."""
        return angular_momentum_expectations(self.representation, state)

    def _coordinate_parities(self):
        if not self.basis_is_reduced:
            return None, None
        pair_parity = self.pair_exchange_parity
        electron_parity = self.inversion_parity * pair_parity
        return electron_parity, pair_parity

    def _prepare_initial_state(self, initial_state: InitialState) -> np.ndarray:
        if isinstance(initial_state, str) and initial_state == "product":
            self.initial_state_kind = "product"
            self.initial_state_provenance = {"kind": "product"}
            state = self._product_initial_state()
        elif isinstance(initial_state, (str, PathLike, TwoRadialState)):
            archived = (
                load_two_radial_state(initial_state)
                if isinstance(initial_state, (str, PathLike))
                else initial_state
            )
            self._validate_initial_archive(archived)
            state = archived.embed_into(self.representation)
            self.initial_state_kind = "archive"
            self.initial_state_provenance = {
                "kind": "archive",
                "path": (
                    str(initial_state)
                    if isinstance(initial_state, (str, PathLike))
                    else None
                ),
                "state_data_id": archived.state_data_id,
                "representation_id": archived.representation_id,
            }
        else:
            self.initial_state_kind = "array"
            self.initial_state_provenance = {"kind": "array"}
            state = self.representation.pack_state(initial_state)
            state = self._validated_state(state)

        state = self.project_symmetry(state)
        norm_squared = self.representation.inner_product(state, state).real
        if norm_squared <= 0.0:
            raise ValueError(
                "initial_state has zero norm after projection onto the requested "
                "symmetry sector"
            )
        return state / np.sqrt(norm_squared)

    def _validate_initial_archive(self, archived) -> None:
        physical = archived.physical_state
        if physical.get("system_family") != "non_bo_diatomic_ion":
            raise ValueError(
                "initial-state archive is not a non-BO diatomic-ion state"
            )
        if physical.get("system") != self.system_name:
            raise ValueError(
                f"initial-state archive contains {physical.get('system')!r}; "
                f"expected {self.system_name!r}"
            )
        symmetry = physical.get("symmetry", {})
        expected = {
            "inversion_parity": self.inversion_parity,
            "pair_exchange_parity": self.pair_exchange_parity,
            "symmetry_adapted_basis": self.symmetry_adapted_basis,
            "M_tot": self.M_tot,
        }
        for name, value in expected.items():
            if symmetry.get(name) != value:
                raise ValueError(
                    f"initial-state archive symmetry {name!r} is "
                    f"{symmetry.get(name)!r}; expected {value!r}"
                )

    def _davidson_preconditioner(
        self,
        name: DavidsonPreconditionerName,
        *,
        relative_floor: float,
        absolute_floor: float,
        level_shift: float,
    ):
        options = {
            "relative_floor": relative_floor,
            "absolute_floor": absolute_floor,
            "level_shift": level_shift,
        }
        if name == "identity":
            return None
        if name == "diagonal":
            return TwoRadialDiagonalDavidsonPreconditioner(
                self.representation,
                **options,
            )
        if name == "one-body-spectral":
            return TwoRadialOneBodyDavidsonPreconditioner(
                self.representation,
                **options,
            )
        raise ValueError(
            "davidson_preconditioner must be 'identity', 'diagonal', or "
            "'one-body-spectral'"
        )

    def _product_initial_state(self) -> np.ndarray:
        if self.M_tot not in (None, 0):
            raise ValueError(
                "the product initial state has M_tot=0; provide a custom state "
                "for another conserved sector"
            )
        if self.pair_exchange_parity is None:
            l_R = 0
            l_e = 0 if self.inversion_parity == 1 else 1
        else:
            l_R = 0 if self.pair_exchange_parity == 1 else 1
            electron_parity = self.inversion_parity * self.pair_exchange_parity
            l_e = 0 if electron_parity == 1 else 1
        if max(l_e, l_R) > self.l_max:
            raise ValueError(
                "l_max is too small for the requested inversion and pair symmetry"
            )

        electron_channel = self.representation.basis1.index(l_e, 0)
        pair_channel = self.representation.basis2.index(l_R, 0)
        electron_operator = (
            self.representation.h1[electron_channel]
            if self.representation.h1 is not None
            else self.specification.coordinate1.build_one_body_channel(
                l_e,
                0,
                self.representation.grid1,
                self.representation.h1_diagonal,
            )
        )
        pair_operator = (
            self.representation.h2[pair_channel]
            if self.representation.h2 is not None
            else self.specification.coordinate2.build_one_body_channel(
                l_R,
                0,
                self.representation.grid2,
                self.representation.h2_diagonal,
            )
        )
        _, electron_radial = lowest_weighted_eigenstate(
            electron_operator,
            self.representation.grid1.weights,
        )
        _, pair_radial = lowest_weighted_eigenstate(
            pair_operator,
            self.representation.grid2.weights,
        )
        radial_product = electron_radial[:, None] * pair_radial[None, :]
        state = np.zeros(self.representation.psi_shape, dtype=radial_product.dtype)

        if l_e == l_R == 1 and self.inversion_parity == 1:
            # Pure L_tot=0, M_tot=0 coupling of two l=1 coordinates.
            for m_e in range(-1, 2):
                m_R = -m_e
                coefficient = (-1.0) ** (1 - m_e) / np.sqrt(3.0)
                i = self.representation.basis1.index(1, m_e)
                j = self.representation.basis2.index(1, m_R)
                self.representation.set_angular_block(
                    state, i, j, coefficient * radial_product
                )
        else:
            self.representation.set_angular_block(
                state, electron_channel, pair_channel, radial_product
            )
        return state

    def _validated_state(self, state: np.ndarray) -> np.ndarray:
        return validated_state(self.representation, state)

    def _diagonal_angular_expectation(self, state, value):
        return diagonal_angular_expectation(self.representation, state, value)


def _diatomic_parameters(system: str, codata_set: str) -> DiatomicIonParameters:
    if not isinstance(system, str):
        raise TypeError("system must be a string")
    particles = predefined_3body_systems(system)
    try:
        name = NonBornOppenheimerDiatomicIonGroundState._CANONICAL_NAMES[particles]
    except KeyError as exc:
        supported = ", ".join(
            NonBornOppenheimerDiatomicIonGroundState._CANONICAL_NAMES.values()
        )
        raise ValueError(
            f"system must be a supported diatomic ion: {supported}"
        ) from exc
    values = get_reduced_masses_and_charges_3body(
        particles=particles,
        codata_set=codata_set,
        frame="nuclear_center",
    )
    (
        mu_R,
        mu_e,
        xi_R,
        xi_e,
        mass_ref,
        mass_partner,
        mass_electron,
        charge_ref,
        charge_partner,
        charge_electron,
    ) = values
    pair_mass = mass_ref + mass_partner
    return DiatomicIonParameters(
        name=name,
        particles=particles,
        codata_set=codata_set,
        internuclear_reduced_mass=mu_R,
        electronic_reduced_mass=mu_e,
        internuclear_reduced_charge=xi_R,
        electronic_reduced_charge=xi_e,
        reference_mass=mass_ref,
        partner_mass=mass_partner,
        electron_mass=mass_electron,
        reference_charge=charge_ref,
        partner_charge=charge_partner,
        electron_charge=charge_electron,
        reference_center_scale=-mass_partner / pair_mass,
        partner_center_scale=mass_ref / pair_mass,
    )


def _pair_exchange_parity(value, parameters: DiatomicIonParameters):
    if not parameters.has_identical_pair:
        if value is not None:
            raise ValueError(
                f"pair_exchange_parity is not defined for {parameters.name}: "
                "the particles defining R are distinguishable; use None"
            )
        return None
    if value is None:
        raise ValueError(f"pair_exchange_parity must be +1 or -1 for {parameters.name}")
    return _parity(value, "pair_exchange_parity")


def _parity(value, name: str) -> Parity:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) not in (-1, 1)
    ):
        raise ValueError(f"{name} must be +1 or -1")
    return int(value)


def _l_parity(l: int) -> int:
    return -1 if l % 2 else 1


def _nonnegative_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _optional_positive_integer(value, name: str) -> int | None:
    if value is None:
        return None
    result = _nonnegative_integer(value, name)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result
