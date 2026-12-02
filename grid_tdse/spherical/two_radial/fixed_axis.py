"""Field-free two-radial diatomic ions with a fixed molecular axis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import pi, sqrt
from typing import ClassVar

import numpy as np
from grid_lib.spherical_coordinates.angular_momentum import get_ybar_value

from .angular import AngularBasisSpec, CoulombMultipoleSpec, Parity
from .coulomb import CoulombTerm, RadialCoulombMethod, RadialCoulombMultipoles
from .couplings import CoulombCouplings, _pack_coulomb_couplings
from .diatomic import (
    DiatomicIonParameters,
    _diatomic_parameters,
    _nonnegative_integer,
    _parity,
)
from .grids import FEMDVRGridSpec, RadialGrid
from .hamiltonian import TwoRadialHamiltonian
from .system import (
    CoordinateSpec,
    CoulombKernelMode,
    RadialKernelMode,
    RadialOperatorMode,
    TwoRadialSystem,
    TwoRadialSystemSpec,
    radial_potential,
)


@dataclass(frozen=True)
class FixedAxisDiatomicIonSpec:
    """Specify an axial electronic channel block and a vibrating bond.

    The internuclear grid uses the physical distance R between the ordered
    nuclei, and R points from the first nucleus toward the second along +z.
    The electronic coordinate is relative to their center of mass.
    """

    system: str
    electronic_grid: FEMDVRGridSpec
    internuclear_grid: FEMDVRGridSpec
    l_max: int = 2
    m: int = 0
    lambda_max: int | None = None
    codata_set: str = "2022"
    radial_coulomb_method: RadialCoulombMethod = "poisson"
    parameters: DiatomicIonParameters = field(init=False)
    electronic_basis: AngularBasisSpec = field(init=False)
    multipoles: CoulombMultipoleSpec = field(init=False)

    nuclear_motion: ClassVar[str] = "fixed_axis"
    axis: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.electronic_grid, FEMDVRGridSpec):
            raise TypeError("electronic_grid must be a FEMDVRGridSpec")
        if not isinstance(self.internuclear_grid, FEMDVRGridSpec):
            raise TypeError("internuclear_grid must be a FEMDVRGridSpec")
        if self.radial_coulomb_method not in ("poisson", "analytic"):
            raise ValueError("radial_coulomb_method must be 'poisson' or 'analytic'")

        l_max = _nonnegative_integer(self.l_max, "l_max")
        m = _nonnegative_integer(self.m, "m")
        if m != 0:
            raise ValueError("the fixed-axis model requires m=0")
        lambda_max = (
            2 * l_max
            if self.lambda_max is None
            else _nonnegative_integer(self.lambda_max, "lambda_max")
        )
        if lambda_max > 2 * l_max:
            raise ValueError("lambda_max must not exceed 2*l_max")

        parameters = _diatomic_parameters(self.system, self.codata_set)
        object.__setattr__(self, "system", parameters.name)
        object.__setattr__(self, "l_max", l_max)
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "lambda_max", lambda_max)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "electronic_basis", AngularBasisSpec(l_max, m_max=0))
        object.__setattr__(
            self,
            "multipoles",
            CoulombMultipoleSpec(
                lambda_max,
                mu_max=0,
                lambda_parity=1 if parameters.has_identical_pair else None,
            ),
        )

    def build(
        self,
        *,
        radial_operator_mode: RadialOperatorMode = "global",
        electronic_parity: Parity | None = None,
    ) -> FixedAxisDiatomicIonSystem:
        """Prepare the radial grids and operators for the fixed-axis model."""

        parameters = self.parameters
        electronic_basis = self.electronic_basis
        if electronic_parity is not None:
            if not parameters.has_identical_pair:
                raise ValueError("electronic parity requires identical nuclei")
            electronic_basis = AngularBasisSpec(
                self.l_max,
                m_max=0,
                coordinate_parity=_parity(electronic_parity, "electronic_parity"),
            )
        nuclear_charge_product = parameters.reference_charge * parameters.partner_charge
        # The compact kernel uses a singleton second angular index for scalar R.
        system_specification = TwoRadialSystemSpec(
            coordinate1=CoordinateSpec(
                self.electronic_grid,
                electronic_basis,
                kinetic_prefactor=-0.5 / parameters.electronic_reduced_mass,
            ),
            coordinate2=CoordinateSpec(
                self.internuclear_grid,
                AngularBasisSpec(l_max=0),
                kinetic_prefactor=-0.5 / parameters.internuclear_reduced_mass,
                one_body_terms=(
                    radial_potential(lambda R: nuclear_charge_product / R),
                ),
            ),
            multipoles=self.multipoles,
            coulomb_terms=(
                CoulombTerm(
                    parameters.reference_center_scale,
                    parameters.electron_charge * parameters.reference_charge,
                ),
                CoulombTerm(
                    parameters.partner_center_scale,
                    parameters.electron_charge * parameters.partner_charge,
                ),
            ),
            M_tot=self.m,
            radial_coulomb_method=self.radial_coulomb_method,
        )
        system = system_specification._build(
            radial_operator_mode=radial_operator_mode,
            couplings=_build_fixed_axis_couplings(
                electronic_basis, self.multipoles
            ),
        )
        return FixedAxisDiatomicIonSystem(self, system)

    def to_metadata(self) -> dict[str, object]:
        """Return the resolved model configuration as JSON-compatible data."""

        parameters = asdict(self.parameters)
        parameters["particles"] = list(self.parameters.particles)
        return {
            "nuclear_motion": self.nuclear_motion,
            "axis": list(self.axis),
            "electronic_origin": "nuclear_center_of_mass",
            "internuclear_coordinate": "physical_separation",
            "radial_measure": "dr_dR",
            "parameters": parameters,
            "electronic_grid": _femdvr_metadata(self.electronic_grid),
            "internuclear_grid": _femdvr_metadata(self.internuclear_grid),
            "l_max": self.l_max,
            "m": self.m,
            "electronic_channels": [
                list(state) for state in self.electronic_basis.states
            ],
            "lambda_max": self.multipoles.lambda_max,
            "mu_max": self.multipoles.mu_max,
            "lambdas": list(self.multipoles.lambdas),
            "radial_coulomb_method": self.radial_coulomb_method,
        }


@dataclass(frozen=True)
class FixedAxisDiatomicIonSystem:
    """Prepared fixed-axis representation with state order (l, r, R)."""

    specification: FixedAxisDiatomicIonSpec
    _system: TwoRadialSystem = field(repr=False)

    @property
    def grid1(self) -> RadialGrid:
        """Return the electronic radial grid."""

        return self._system.grid1

    @property
    def grid2(self) -> RadialGrid:
        """Return the internuclear radial grid in the physical separation R."""

        return self._system.grid2

    @property
    def psi_shape(self) -> tuple[int, ...]:
        return self._system.psi_shape

    @property
    def electronic_basis(self) -> AngularBasisSpec:
        """Return the ordered electronic channels in this representation."""

        return self._system.basis1

    @property
    def radial_multipoles(self) -> RadialCoulombMultipoles:
        return self._system.radial_multipoles

    def inner_product(self, left: np.ndarray, right: np.ndarray) -> complex:
        """Return the quadrature-weighted inner product of reduced states."""

        return self._system.inner_product(left, right)

    def radial_marginals(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the electronic and internuclear probability densities."""

        values = np.asarray(state)
        if values.shape != self.psi_shape:
            raise ValueError(
                f"state has shape {values.shape}; expected {self.psi_shape}"
            )
        population = np.einsum("cab,cab->ab", values.conj(), values).real
        return population @ self.grid2.weights, self.grid1.weights @ population

    def hamiltonian(
        self,
        *,
        tile_size: int = 2048,
        radial_operator_mode: RadialOperatorMode | None = None,
        coulomb_kernel: CoulombKernelMode = "reference",
        radial_kernel: RadialKernelMode = "reference",
    ) -> TwoRadialHamiltonian:
        """Return the matrix-free field-free Hamiltonian action."""

        return self._system.hamiltonian(
            tile_size=tile_size,
            radial_operator_mode=radial_operator_mode,
            coulomb_kernel=coulomb_kernel,
            radial_kernel=radial_kernel,
        )


def _build_fixed_axis_couplings(
    electronic_basis: AngularBasisSpec, multipoles: CoulombMultipoleSpec
) -> CoulombCouplings:
    """Evaluate the nuclear harmonic at +z and keep the electronic Gaunt factor."""

    rows = []
    for radial_index, lambda_ in enumerate(multipoles.lambdas):
        pole_factor = sqrt((2 * lambda_ + 1) / (4 * pi))
        for output, (l_out, m_out) in enumerate(electronic_basis.states):
            for input_, (l_in, m_in) in enumerate(electronic_basis.states):
                coefficient = pole_factor * get_ybar_value(
                    lambda_, 0, l_out, m_out, l_in, m_in
                )
                if abs(coefficient) > 1.0e-12:
                    rows.append((output, 0, input_, 0, radial_index, coefficient))
    return _pack_coulomb_couplings(rows, electronic_basis.n_channels, 1)


def _femdvr_metadata(grid: FEMDVRGridSpec) -> dict[str, object]:
    return {
        "family": grid.family,
        "nodes": list(grid.nodes),
        "n_points": list(grid.n_points),
    }
