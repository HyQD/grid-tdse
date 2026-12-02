"""Field-free fixed-axis diatomic Hamiltonian regression tests."""

import numpy as np
import pytest
from matter_field_params import (
    get_reduced_masses_and_charges_3body,
    predefined_3body_systems,
)
from scipy.special import roots_legendre

from grid_tdse.spherical.two_radial import (
    CoupledNonBornOppenheimerDiatomicIonGroundState,
    FEMDVRGridSpec,
    FixedAxisDiatomicIonSpec,
)


L_MAX = 2
N_CHANNELS = L_MAX + 1
ELECTRONIC_GRID = FEMDVRGridSpec([0.0, 1.0, 3.0], [4, 4])
INTERNUCLEAR_GRID = FEMDVRGridSpec([0.0, 2.0, 4.4], [3, 3])


def _specification(ion, method):
    return FixedAxisDiatomicIonSpec(
        ion,
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=L_MAX,
        radial_coulomb_method=method,
    )


def _jacobi_parameters(ion):
    mu_R, mu_e, _, _, mass_A, mass_B, _, _, _, _ = (
        get_reduced_masses_and_charges_3body(
            particles=predefined_3body_systems(ion),
            codata_set="2022",
            frame="nuclear_center",
        )
    )
    return mu_R, mu_e, mass_A, mass_B


def _random_state(shape, rng):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _direct_coulomb(r, R, mass_A, mass_B):
    """Project the two point-charge potentials by independent angular quadrature."""
    # After substituting the electron–nucleus distance, the highest
    # polynomial degree in the integrand is 4*l_max.
    coordinate, weights = roots_legendre(2 * L_MAX + 1)
    angular_prefactors = np.sqrt((2 * np.arange(N_CHANNELS) + 1) / 2)
    total_mass = mass_A + mass_B
    coulomb = np.zeros((N_CHANNELS, N_CHANNELS, r.size, R.size))
    r = r[:, None, None]

    for sign, fraction in ((-1, mass_B / total_mass), (+1, mass_A / total_mass)):
        radius = fraction * R[None, :, None]
        half_span = np.minimum(r, radius)
        distance = np.abs(r - radius) + half_span * (coordinate + 1)
        cosine = sign * (r**2 + radius**2 - distance**2) / (2 * r * radius)
        harmonics = np.polynomial.legendre.legvander(cosine, L_MAX)
        harmonics *= angular_prefactors
        # The Jacobian d(cos(theta))/d(distance) cancels 1/distance.
        coulomb -= np.einsum(
            "abui,abuj,abu->ijab",
            harmonics,
            harmonics,
            weights * half_span / (r * radius),
            optimize=True,
        )
    return coulomb


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_fixed_axis_field_free_matches_direct_angular_quadrature_and_dense_action(ion):
    spec = _specification(ion, "analytic")
    system = spec.build(radial_operator_mode="global")
    local_system = spec.build(radial_operator_mode="element-local")
    hamiltonian = system.hamiltonian()
    r, R = system.grid1.r, system.grid2.r
    mu_R, mu_e, mass_A, mass_B = _jacobi_parameters(ion)
    if ion != "HD+":
        assert 1.0 in r and 2.0 in R

    n_r, n_R = r.size, R.size
    expected_shape = (N_CHANNELS, n_r, n_R)
    rng = np.random.default_rng(42)
    right = _random_state(expected_shape, rng)
    left = _random_state(expected_shape, rng)
    assert system.psi_shape == expected_shape
    coulomb = _direct_coulomb(r, R, mass_A, mass_B)
    np.testing.assert_allclose(
        hamiltonian.apply_coulomb(right),
        np.einsum("ijab,jab->iab", coulomb, right),
        rtol=2.0e-11,
        atol=2.0e-11,
    )

    T_r = -system.grid1.second_derivative(0) / (2.0 * mu_e)
    T_R = -system.grid2.second_derivative(0) / (2.0 * mu_R)
    H_R = T_R + np.diag(1.0 / R)
    l = np.arange(N_CHANNELS)
    centrifugal = l[:, None, None] * (l[:, None, None] + 1) / (
        2.0 * mu_e * r[None, :, None] ** 2
    )
    coulomb_dense = np.einsum(
        "ijab,ac,bd->iabjcd", coulomb, np.eye(n_r), np.eye(n_R)
    )
    dense = (
        np.kron(np.eye(N_CHANNELS), np.kron(T_r, np.eye(n_R)))
        + np.kron(np.eye(N_CHANNELS * n_r), H_R)
        + np.diag(np.broadcast_to(centrifugal, expected_shape).ravel())
        + coulomb_dense.reshape(right.size, right.size)
    )

    action = hamiltonian(right)
    np.testing.assert_allclose(
        action.ravel(), dense @ right.ravel(), rtol=2.0e-11, atol=2.0e-11
    )
    assert local_system.psi_shape == expected_shape
    np.testing.assert_allclose(
        local_system.hamiltonian()(right), action, rtol=2.0e-12, atol=2.0e-12
    )
    optimized = local_system.hamiltonian(
        radial_kernel="row-wise", coulomb_kernel="multipole-grouped"
    )
    np.testing.assert_allclose(optimized(right), action, rtol=2.0e-12, atol=2.0e-12)
    assert system.inner_product(left, action) == pytest.approx(
        system.inner_product(hamiltonian(left), right),
        abs=2.0e-12,
        rel=2.0e-12,
    )


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_fixed_axis_poisson_matches_field_free_L_zero_without_rotational_energy(ion):
    spec = _specification(ion, "poisson")
    system = spec.build(radial_operator_mode="element-local")
    fixed = system.hamiltonian()
    rotation = CoupledNonBornOppenheimerDiatomicIonGroundState(
        ion,
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        inversion_parity=1,
        pair_exchange_parity=None if ion == "HD+" else 1,
        l1_max=L_MAX,
        l2_max=L_MAX,
        L_max=0,
        lambda_max=2 * L_MAX,
        codata_set="2022",
        radial_coulomb_method="poisson",
        radial_operator_mode="element-local",
    )
    coupled = rotation.hamiltonian
    channels = rotation.representation.angular_basis.states
    retained_l = np.array([l_1 for l_1, _, _, _ in channels])
    phase = (-1.0) ** retained_l[:, None, None]
    coupled_state = _random_state(
        rotation.representation.psi_shape, np.random.default_rng(73)
    )
    fixed_state = np.zeros(system.psi_shape, dtype=complex)
    fixed_state[retained_l] = phase * coupled_state

    np.testing.assert_allclose(
        fixed.apply_coulomb(fixed_state)[retained_l],
        phase * coupled.apply_coulomb(coupled_state),
        rtol=2.0e-12,
        atol=2.0e-12,
    )

    mu_R, _, _, _ = _jacobi_parameters(ion)
    nuclear_rotation = retained_l[:, None, None] * (
        retained_l[:, None, None] + 1
    ) / (2.0 * mu_R * system.grid2.r[None, None, :] ** 2)
    rotation_free_action = (
        coupled.physical_action(coupled_state) - nuclear_rotation * coupled_state
    )
    np.testing.assert_allclose(
        fixed(fixed_state)[retained_l],
        phase * rotation_free_action,
        rtol=2.0e-12,
        atol=2.0e-12,
    )
