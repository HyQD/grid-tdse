"""Davidson ground states of fixed-axis, vibrating diatomic ions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from grid_tdse.ground_state import DavidsonGroundStateSolver, GroundStateEigenResult

from .coulomb import RadialCoulombMethod
from .diatomic import DavidsonPreconditionerName, DiatomicIonParameters
from .fixed_axis import FixedAxisDiatomicIonSpec, FixedAxisDiatomicIonSystem
from .grids import FEMDVRGridSpec
from .preconditioner import (
    TwoRadialDiagonalDavidsonPreconditioner,
    TwoRadialOneBodyDavidsonPreconditioner,
    lowest_weighted_eigenstate,
)
from .system import RadialOperatorMode


@dataclass(frozen=True)
class FixedAxisDiatomicIonGroundStateResult:
    """Fixed-axis eigenstate and its two radial probability densities."""

    representation: FixedAxisDiatomicIonSystem
    ground_state: GroundStateEigenResult
    radial_density_r: np.ndarray
    radial_density_R: np.ndarray

    @property
    def parameters(self) -> DiatomicIonParameters:
        return self.representation.specification.parameters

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
    def residual_norm(self) -> float:
        return self.ground_state.residual_norm

    @property
    def norm(self) -> float:
        norm_squared = self.representation.inner_product(self.state, self.state).real
        return float(np.sqrt(norm_squared))

    @property
    def termination_reason(self) -> str:
        return self.ground_state.termination_reason

    def embed_into(self, target: FixedAxisDiatomicIonSystem) -> np.ndarray:
        """Copy by electronic channel label into a compatible representation."""

        if not isinstance(target, FixedAxisDiatomicIonSystem):
            raise TypeError("target must be a fixed-axis representation")
        source_spec = self.representation.specification
        target_spec = target.specification
        if source_spec.parameters != target_spec.parameters:
            raise ValueError("target uses different physical parameters")
        if (
            source_spec.electronic_grid != target_spec.electronic_grid
            or source_spec.internuclear_grid != target_spec.internuclear_grid
        ):
            raise ValueError("target uses different radial grids")

        channels = self.representation.electronic_basis.states
        if not set(channels).issubset(target.electronic_basis.states):
            raise ValueError("target does not retain all source electronic channels")
        indices = [target.electronic_basis.index(*channel) for channel in channels]
        embedded = np.zeros(target.psi_shape, dtype=self.state.dtype)
        embedded[indices] = self.state
        return embedded


class FixedAxisNonBornOppenheimerDiatomicIonGroundState:
    """Prepare a serial fixed-axis ground state in the electronic m=0 sector."""

    nuclear_motion = "fixed_axis"
    solver_name = "davidson"

    def __init__(
        self,
        system: str,
        *,
        electronic_grid: FEMDVRGridSpec,
        internuclear_grid: FEMDVRGridSpec,
        l_max: int = 2,
        m: int = 0,
        lambda_max: int | None = None,
        radial_coulomb_method: RadialCoulombMethod = "poisson",
        codata_set: str = "2022",
        initial_state: (
            Literal["product"] | np.ndarray | FixedAxisDiatomicIonGroundStateResult
        ) = "product",
        solver: Literal["davidson"] = "davidson",
        max_iterations: int = 300,
        residual_tolerance: float = 1.0e-8,
        maximum_subspace_dimension: int | None = 30,
        retained_ritz_vectors: int = 4,
        davidson_preconditioner: DavidsonPreconditionerName = "one-body-spectral",
        progress_interval: int | None = 10,
        radial_operator_mode: RadialOperatorMode = "global",
    ) -> None:
        if solver != self.solver_name:
            raise ValueError(
                "the fixed-axis ground-state solver requires solver='davidson'"
            )
        self.solver = DavidsonGroundStateSolver(
            max_iterations=max_iterations,
            residual_tolerance=residual_tolerance,
            maximum_subspace_dimension=maximum_subspace_dimension,
            retained_ritz_vectors=retained_ritz_vectors,
            progress_interval=progress_interval,
        )
        self.specification = FixedAxisDiatomicIonSpec(
            system,
            electronic_grid,
            internuclear_grid,
            l_max=l_max,
            m=m,
            lambda_max=lambda_max,
            radial_coulomb_method=radial_coulomb_method,
            codata_set=codata_set,
        )
        self.parameters = self.specification.parameters
        # The product seed and spectral preconditioner use the global radial blocks.
        self.representation = self.specification.build(
            electronic_parity=1 if self.parameters.has_identical_pair else None,
        )
        self.hamiltonian = self.representation.hamiltonian(
            radial_operator_mode=radial_operator_mode,
        )
        self._preconditioner = self._build_preconditioner(davidson_preconditioner)
        self.initial_state = self._prepare_initial_state(initial_state)

    @property
    def system_name(self) -> str:
        return self.parameters.name

    def solve(self) -> FixedAxisDiatomicIonGroundStateResult:
        """Solve for the lowest field-free state and sample its marginals."""

        ground_state = self.solver.solve(
            self.initial_state,
            self.hamiltonian,
            self.representation.inner_product,
            preconditioner=self._preconditioner,
        )
        density_r, density_R = self.representation.radial_marginals(ground_state.state)
        return FixedAxisDiatomicIonGroundStateResult(
            self.representation, ground_state, density_r, density_R
        )

    __call__ = solve

    def _build_preconditioner(self, name: DavidsonPreconditionerName):
        if name == "identity":
            return None
        if name == "diagonal":
            return TwoRadialDiagonalDavidsonPreconditioner(self.representation._system)
        if name == "one-body-spectral":
            return TwoRadialOneBodyDavidsonPreconditioner(self.representation._system)
        raise ValueError(
            "davidson_preconditioner must be 'identity', 'diagonal', "
            "or 'one-body-spectral'"
        )

    def _prepare_initial_state(self, initial_state) -> np.ndarray:
        if isinstance(initial_state, FixedAxisDiatomicIonGroundStateResult):
            state = initial_state.embed_into(self.representation)
        elif isinstance(initial_state, str):
            if initial_state != "product":
                raise ValueError(
                    "initial_state must be 'product', an array, or a fixed-axis result"
                )
            state = self._product_state()
        else:
            state = np.asarray(initial_state)
        if not np.issubdtype(state.dtype, np.number):
            raise TypeError("initial_state must have a numeric dtype")
        norm_squared = self.representation.inner_product(state, state).real
        if not np.isfinite(norm_squared) or norm_squared <= 0.0:
            raise ValueError("initial_state must have finite positive norm")
        return state / np.sqrt(norm_squared)

    def _product_state(self) -> np.ndarray:
        system = self.representation._system
        _, electronic = lowest_weighted_eigenstate(system.h1[0], system.grid1.weights)
        _, internuclear = lowest_weighted_eigenstate(system.h2[0], system.grid2.weights)
        state = np.zeros(
            system.psi_shape, dtype=np.result_type(electronic, internuclear)
        )
        state[0] = electronic[:, None] * internuclear[None, :]
        return state
