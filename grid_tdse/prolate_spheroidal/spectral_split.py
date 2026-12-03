"""Spectral Strang splitting for axial prolate one-electron dynamics."""

from __future__ import annotations

from numbers import Real
from types import MethodType

import numpy as np
from integrator_lib import Strang2
from scipy.linalg import eigh

from .dynamics import ProlateSpheroidalFixedMTimeDependentHamiltonian


class ProlateSpheroidalFixedMSpectralSplitOperator:
    r"""Second-order field-free/local-potential split propagator.

    The field-free fixed-``m`` Hamiltonian is diagonalized once in the
    Euclidean symmetric representation. One step then applies

    ``exp(-i dt H0/2) exp(-i dt V(t+dt/2)) exp(-i dt H0/2)``.

    The middle exponential supports an axial length-gauge interaction and a
    diagonal prolate CAP. A configured mask remains a post-step operation in
    :class:`grid_tdse.real_time.RealTimePropagator`.

    Parameters
    ----------
    time_dependent_hamiltonian
        Prepared axial prolate Hamiltonian. Velocity gauge is not supported
        because its momentum interaction is not diagonal on the nodal grid.
    energy_cutoff
        Optional upper electronic-energy cutoff for the field-free spectral
        expansion. The default retains the complete finite-grid eigensystem
        and is unitary when no absorber is active. A finite cutoff deliberately
        projects away the omitted eigenspace at every field-free half-step.
    """

    method = "prolate_spectral_strang2"
    legacy_checkpoint_diagnostics = ("maximum_eigenpair_residual",)

    def __init__(
        self,
        time_dependent_hamiltonian: (
            ProlateSpheroidalFixedMTimeDependentHamiltonian
        ),
        *,
        energy_cutoff: Real | None = None,
    ) -> None:
        if not isinstance(
            time_dependent_hamiltonian,
            ProlateSpheroidalFixedMTimeDependentHamiltonian,
        ):
            raise TypeError(
                "time_dependent_hamiltonian must be a "
                "ProlateSpheroidalFixedMTimeDependentHamiltonian"
            )
        if time_dependent_hamiltonian.field_gauge != "length":
            raise ValueError(
                "the spectral split operator requires length gauge"
            )
        self.time_dependent_hamiltonian = time_dependent_hamiltonian
        self.field_free_hamiltonian = (
            time_dependent_hamiltonian.field_free_hamiltonian
        )
        self.representation = time_dependent_hamiltonian.representation
        self.m = time_dependent_hamiltonian.m
        self.state_shape = self.field_free_hamiltonian.fixed_m_shape(self.m)
        self.dimension = int(np.prod(self.state_shape))
        self.energy_cutoff = _optional_finite_real(
            energy_cutoff,
            "energy_cutoff",
        )

        matrix = self.field_free_hamiltonian.fixed_m_matrix(
            self.m,
            representation="symmetric",
        ).toarray()
        if self.energy_cutoff is None:
            energies, eigenvectors = eigh(
                matrix,
                check_finite=False,
                overwrite_a=False,
            )
        else:
            energies, eigenvectors = eigh(
                matrix,
                subset_by_value=(-np.inf, self.energy_cutoff),
                check_finite=False,
                overwrite_a=False,
                driver="evr",
            )
        if energies.size == 0:
            raise ValueError(
                "energy_cutoff excludes every field-free eigenstate"
            )
        residual = matrix @ eigenvectors - eigenvectors * energies[None, :]
        self.maximum_eigenpair_residual = float(
            np.max(np.linalg.norm(residual, axis=0))
        )
        self.electronic_energies = np.asarray(energies)
        self.symmetric_eigenvectors = np.asarray(eigenvectors)
        self.electronic_energies.setflags(write=False)
        self.symmetric_eigenvectors.setflags(write=False)

        self._length_spatial_diagonal = self._build_length_diagonal()
        self._cap_diagonal = self._build_cap_diagonal()
        self._field_free_phases: dict[float, np.ndarray] = {}
        self._composition = Strang2(
            self._field_free_step,
            self._local_potential_step,
        )

    @property
    def retained_dimension(self) -> int:
        """Return the number of retained field-free eigenvectors."""

        return int(self.electronic_energies.size)

    @property
    def complete_eigensystem(self) -> bool:
        """Return whether the complete finite-grid eigensystem is retained."""

        return self.retained_dimension == self.dimension

    @property
    def integrator_metadata(self) -> dict:
        """Return checkpoint-compatible split-operator metadata."""

        field_free_exponential = (
            "complete spectral eigendecomposition"
            if self.complete_eigensystem
            else "energy-truncated spectral eigendecomposition"
        )
        return {
            "method": self.method,
            "order": 2,
            "composition": "H0/2 - V(t+dt/2) - H0/2",
            "field_free_exponential": field_free_exponential,
            "field_free_basis_dimension": self.retained_dimension,
            "finite_grid_dimension": self.dimension,
            "complete_eigensystem": self.complete_eigensystem,
            "energy_cutoff": self.energy_cutoff,
            "state_representation": "physical_nodal",
            "spectral_representation": "euclidean_symmetric",
            "local_exponential": "axial length-gauge field plus diagonal CAP",
            "composition_backend": "integrator_lib.Strang2",
        }

    def validate_hamiltonian(self, hamiltonian) -> None:
        """Require the action used to prepare the field-free and local steps."""

        action = self.time_dependent_hamiltonian
        if hamiltonian is action or (
            isinstance(hamiltonian, MethodType) and hamiltonian == action.apply
        ):
            return
        raise ValueError(
            "the custom integrator was prepared for a different "
            "time-dependent Hamiltonian"
        )

    def __call__(self, state, time, step_size, linear_rhs):
        """Advance one spectral Strang step without modifying ``state``."""

        if not callable(linear_rhs):
            raise TypeError("linear_rhs must be callable")
        values = self.representation.validate_fixed_m_state(state, self.m)
        if values.shape != self.state_shape:
            raise ValueError(
                f"state must have the unbatched shape {self.state_shape}"
            )
        return self._composition(
            values,
            time,
            step_size,
            linear_rhs,
            linear_rhs,
        )

    def _field_free_step(self, state, time, step_size, linear_rhs):
        del time, linear_rhs
        symmetric = self.field_free_hamiltonian.to_symmetric_fixed_m(
            state,
            self.m,
        ).reshape(-1)
        coefficients = self.symmetric_eigenvectors.conj().T @ symmetric
        phases = self._field_free_phases.get(float(step_size))
        if phases is None:
            phases = np.exp(-1j * step_size * self.electronic_energies)
            phases.setflags(write=False)
            self._field_free_phases[float(step_size)] = phases
        propagated = self.symmetric_eigenvectors @ (phases * coefficients)
        symmetric_state = propagated.reshape(self.state_shape)
        return self.field_free_hamiltonian.from_symmetric_fixed_m(
            symmetric_state,
            self.m,
        )

    def _local_potential_step(self, state, time, step_size, linear_rhs):
        del linear_rhs
        midpoint = float(time) + 0.5 * float(step_size)
        potential = self._cap_diagonal
        interaction = self.time_dependent_hamiltonian.dipole_interaction
        if interaction is not None:
            potential = potential + (
                interaction.field_amplitude(midpoint)
                * self._length_spatial_diagonal
            )
        return np.asarray(state) * np.exp(-1j * step_size * potential)

    def _build_length_diagonal(self) -> np.ndarray:
        interaction = self.time_dependent_hamiltonian.dipole_interaction
        if interaction is None:
            diagonal = np.zeros(self.state_shape)
        else:
            ones = np.ones(self.state_shape)
            diagonal = interaction.spatial_action(ones, self.m)
        result = np.asarray(diagonal, dtype=float)
        result.setflags(write=False)
        return result

    def _build_cap_diagonal(self) -> np.ndarray:
        boundaries = self.time_dependent_hamiltonian.absorbing_boundaries
        diagonal = None if boundaries is None else boundaries.cap_values(self.m)
        if diagonal is None:
            result = np.zeros(self.state_shape, dtype=complex)
        else:
            result = np.asarray(diagonal, dtype=complex)
        result.setflags(write=False)
        return result


def _optional_finite_real(value, name):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar or None")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


__all__ = ["ProlateSpheroidalFixedMSpectralSplitOperator"]
