"""Regression tests for fixed-axis diatomic stationary states."""

import numpy as np
import pytest
from scipy.linalg import eigh

from grid_tdse.spherical.one_radial import OneElectronDiatomicHamiltonian
from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    FixedAxisDiatomicIonSpec,
    NonBornOppenheimerDiatomicIonGroundState,
)
from grid_tdse.systems import OneElectronDiatomicSystem


ELECTRONIC_GRID = FEMDVRGridSpec([0.0, 1.0, 3.0], [4, 4])
INTERNUCLEAR_GRID = FEMDVRGridSpec([0.0, 2.0, 4.4], [3, 3])
RESIDUAL_TOLERANCE = 1.0e-9


def _ground_state(ion):
    calculation = NonBornOppenheimerDiatomicIonGroundState(
        ion,
        nuclear_motion="fixed_axis",
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=2,
        solver="davidson",
        davidson_preconditioner="one-body-spectral",
        radial_coulomb_method="poisson",
        radial_operator_mode="element-local",
        residual_tolerance=RESIDUAL_TOLERANCE,
        max_iterations=100,
        progress_interval=None,
    )
    return calculation.solve()


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_fixed_axis_davidson_matches_dense_weighted_ground_state(ion):
    result = _ground_state(ion)
    representation = result.representation
    hamiltonian = representation.hamiltonian()
    state = result.state
    expected_channels = (
        ((0, 0), (1, 0), (2, 0)) if ion == "HD+" else ((0, 0), (2, 0))
    )
    assert representation.electronic_basis.states == expected_channels
    w_r, w_R = representation.grid1.weights, representation.grid2.weights

    dimension = state.size
    dense = np.column_stack(
        [
            hamiltonian(column.reshape(state.shape)).ravel()
            for column in np.eye(dimension)
        ]
    )
    metric_root = np.broadcast_to(
        np.sqrt(w_r[:, None] * w_R[None, :]), state.shape
    ).ravel()
    symmetric = metric_root[:, None] * dense / metric_root[None, :]
    np.testing.assert_allclose(symmetric, symmetric.T.conj(), atol=2.0e-13)
    energies, vectors = eigh(symmetric, subset_by_index=[0, 0])
    reference = (vectors[:, 0] / metric_root).reshape(state.shape)

    assert result.converged
    assert result.norm == pytest.approx(1.0, abs=2.0e-12)
    assert result.energy == pytest.approx(energies[0], abs=2.0e-11)
    assert abs(representation.inner_product(reference, state)) == pytest.approx(
        1.0, abs=2.0e-12
    )
    residual = hamiltonian(state) - result.energy * state
    measured_residual = np.sqrt(representation.inner_product(residual, residual).real)
    assert measured_residual <= RESIDUAL_TOLERANCE
    assert result.residual_norm == pytest.approx(measured_residual, abs=2.0e-12)

    probability = np.abs(reference.reshape(-1, w_r.size, w_R.size)) ** 2
    np.testing.assert_allclose(
        result.radial_density_r, np.einsum("lab,b->a", probability, w_R),
        atol=2.0e-9, rtol=2.0e-9,
    )
    np.testing.assert_allclose(
        result.radial_density_R, np.einsum("lab,a->b", probability, w_r),
        atol=2.0e-9, rtol=2.0e-9,
    )
    assert w_r @ result.radial_density_r == pytest.approx(1.0, abs=2.0e-12)
    assert w_R @ result.radial_density_R == pytest.approx(1.0, abs=2.0e-12)


def test_fixed_axis_even_ground_state_embeds_by_electronic_channel_labels():
    result = _ground_state("H2+")
    source_channels = result.representation.electronic_basis.states
    target = FixedAxisDiatomicIonSpec(
        "H2+",
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=4,
    ).build()
    embedded = result.embed_into(target)
    assert embedded.shape == target.psi_shape
    for index, channel in enumerate(target.electronic_basis.states):
        if channel in source_channels:
            np.testing.assert_array_equal(
                embedded[index], result.state[source_channels.index(channel)]
            )
        else:
            np.testing.assert_array_equal(embedded[index], 0.0)
    assert target.inner_product(embedded, embedded).real == pytest.approx(
        1.0, abs=2.0e-12
    )

    truncated = FixedAxisDiatomicIonSpec(
        "H2+",
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=0,
    ).build()
    with pytest.raises(ValueError):
        result.embed_into(truncated)


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_fixed_axis_analytic_slice_matches_clamped_nuclei(ion):
    bond_length = 2.0
    temporary = FixedAxisDiatomicIonSpec(
        ion, electronic_grid=ELECTRONIC_GRID, internuclear_grid=INTERNUCLEAR_GRID
    )
    parameters = temporary.parameters
    center_A = parameters.reference_center_scale * bond_length
    center_B = parameters.partner_center_scale * bond_length
    nodes = [0.0, *sorted({abs(center_A), abs(center_B)}), 4.0]
    points = [4] * (len(nodes) - 1)
    electronic_grid = FEMDVRGridSpec(nodes, points)

    fixed = FixedAxisDiatomicIonSpec(
        ion,
        electronic_grid=electronic_grid,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=2,
        radial_coulomb_method="analytic",
    ).build()
    clamped_system = OneElectronDiatomicSystem.from_nuclear_positions(
        parameters.reference_charge,
        parameters.partner_charge,
        (0.0, 0.0, center_A),
        (0.0, 0.0, center_B),
        particle_mass=parameters.electronic_reduced_mass,
    )
    clamped = OneElectronDiatomicHamiltonian(
        clamped_system, nodes=nodes, n_points=points, l_max=2, m_max=0,
        nuclear_method="analytic",
    )

    np.testing.assert_array_equal(fixed.grid1.r, clamped.r)
    index, = np.flatnonzero(fixed.grid2.r == bond_length)
    rng = np.random.default_rng(32)
    electronic_shape = clamped.fixed_m_shape(0)
    slice_state = (
        rng.normal(size=electronic_shape) + 1j * rng.normal(size=electronic_shape)
    )
    state = np.zeros(fixed.psi_shape, dtype=complex)
    state[..., index] = slice_state.T
    hamiltonian = fixed.hamiltonian()
    repulsion = parameters.reference_charge * parameters.partner_charge / bond_length
    without_bond_kinetic = (
        hamiltonian.apply_one_body_coordinate1(state)
        + hamiltonian.apply_coulomb(state)
        + repulsion * state
    )
    expected = clamped.apply_fixed_m(slice_state, m=0) + repulsion * slice_state
    np.testing.assert_allclose(
        without_bond_kinetic[..., index].T, expected, atol=2.0e-12, rtol=2.0e-12
    )
