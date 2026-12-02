"""Raw observable numerators for fixed-axis two-radial propagation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grid_tdse.real_time import RealTimePropagationResult


@dataclass(frozen=True, kw_only=True)
class FixedAxisDiatomicIonDynamicsResult(RealTimePropagationResult):
    """Propagation result with raw dipoles and optionally sampled marginals."""

    electronic_grid_size: int

    @property
    def energy_numerator(self) -> np.ndarray:
        """Field-free energy numerator at each propagation time."""

        return self.samples["energy_numerator"]

    @property
    def electronic_dipole_numerator(self) -> np.ndarray:
        return self.samples["dipole_numerators"][:, 0]

    @property
    def total_dipole_numerator(self) -> np.ndarray:
        return self.samples["dipole_numerators"][:, 1]

    @property
    def induced_dipole_numerator(self) -> np.ndarray:
        return self.samples["dipole_numerators"][:, 2]

    @property
    def radial_density_times(self) -> np.ndarray | None:
        if "radial_marginals" in self.samples:
            return self.sample_times("radial_marginals")
        return None

    @property
    def radial_density_r(self) -> np.ndarray | None:
        values = self.samples.get("radial_marginals")
        return None if values is None else values[:, : self.electronic_grid_size]

    @property
    def radial_density_R(self) -> np.ndarray | None:
        values = self.samples.get("radial_marginals")
        return None if values is None else values[:, self.electronic_grid_size:]


class FixedAxisDiatomicIonObservableEvaluator:
    """Evaluate weighted expectations without conditionally normalizing the state."""

    def __init__(self, representation, field_free_action, electronic_dipole):
        self.representation = representation
        self.field_free_action = field_free_action
        self.electronic_dipole = electronic_dipole
        self.inner_product = representation.inner_product
        charge = representation.specification.parameters.internuclear_reduced_charge
        self.stretch = charge * representation.grid2.r if charge != 0.0 else None

    def energy(self, state, time) -> float:
        return float(self.inner_product(state, self.field_free_action(state)).real)

    def dipoles(self, state) -> tuple[float, float]:
        electronic_action = self.electronic_dipole(state)
        electronic = float(self.inner_product(state, electronic_action).real)
        total = electronic
        if self.stretch is not None:
            total += float(self.inner_product(state, self.stretch * state).real)
        return electronic, total

    def reference_dipole(self, state) -> float:
        _, total = self.dipoles(state)
        return total / float(self.inner_product(state, state).real)

    def marginal_sample(self, state, time) -> np.ndarray:
        return np.concatenate(self.representation.radial_marginals(state))
