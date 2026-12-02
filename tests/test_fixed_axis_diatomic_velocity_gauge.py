"""Operator and gauge-equivalence checks for fixed-axis dynamics."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss, legvander

from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    NonBornOppenheimerDiatomicIonGroundState,
    NonBornOppenheimerDiatomicIonTDSE,
)


MODEL = {
    "electronic_grid": FEMDVRGridSpec([0.0, 2.0, 5.0], [3, 3]),
    "internuclear_grid": FEMDVRGridSpec([0.0, 1.0, 4.0], [3, 3]),
    "nuclear_motion": "fixed_axis",
    "progress_interval": None,
}


def _velocity_calculation(ion, state, l_max, **options):
    return NonBornOppenheimerDiatomicIonTDSE(
        ion,
        initial_state=state,
        l_max=l_max,
        **(
            MODEL
            | {
                "field_gauge": "velocity",
                "fields": lambda time: 0.3 * time,
                "final_time": 0.5,
                "time_step": 0.125,
            }
            | options
        ),
    )


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
@pytest.mark.parametrize("mode", ["global", "element-local"])
def test_fixed_axis_velocity_stretch_matches_manufactured_derivative(ion, mode):
    calculation = _velocity_calculation(
        ion, np.ones((1, 3, 3)), l_max=0, radial_operator_mode=mode
    )
    representation = calculation.representation
    parameters = representation.specification.parameters
    R = representation.grid2.r
    time = 0.375
    amplitude = 0.3 * time
    scale_r = np.arange(1.0, 4.0)[None, :, None]

    # This quadratic vanishes at both endpoints and is exact on both elements.
    # In particular, the middle output is at the R=1 bridge.
    state = scale_r * (R * (4.0 - R))
    derivative = scale_r * (4.0 - 2.0 * R)
    velocity_coupling = (
        parameters.partner_charge / parameters.partner_mass
        - parameters.reference_charge / parameters.reference_mass
    )
    expected = 1j * amplitude * velocity_coupling * derivative
    assert R[1] == 1.0
    assert (velocity_coupling > 0.0) == (ion == "HD+")

    interaction = calculation.hamiltonian(
        state, time
    ) - calculation.field_free_hamiltonian(state)
    np.testing.assert_allclose(interaction, expected, atol=2.0e-15, rtol=1.0e-12)
    if ion == "HD+":
        assert np.iscomplexobj(interaction)
        assert np.max(np.abs(interaction)) > 1.0e-5
    else:
        np.testing.assert_array_equal(interaction, 0.0)


def test_fixed_axis_velocity_electronic_momentum_matches_reduced_s_channel():
    calculation = _velocity_calculation("HD+", np.ones((3, 3, 3)), l_max=2)
    r = calculation.representation.grid1.r
    parameters = calculation.representation.specification.parameters
    time = 0.375
    amplitude = 0.3 * time
    charge = parameters.electron_charge
    velocity_coupling = charge / parameters.electron_mass - (
        parameters.reference_charge + parameters.partner_charge
    ) / (parameters.reference_mass + parameters.partner_mass)

    state = np.zeros_like(calculation.initial_state)
    state[0] = (r * (5.0 - r))[:, None]
    # Acting on this s wave, p_z produces i*r/sqrt(3) in the p channel.
    expected = -1j * amplitude * velocity_coupling * r[:, None] / np.sqrt(3.0)
    interaction = calculation.hamiltonian(
        state, time
    ) - calculation.field_free_hamiltonian(state)

    np.testing.assert_allclose(
        interaction[1], np.broadcast_to(expected, (3, 3)), atol=2.0e-14, rtol=1.0e-13
    )
    np.testing.assert_allclose(interaction[2], 0.0, atol=2.0e-14, rtol=0)


def test_fixed_axis_velocity_weighted_hermiticity_and_local_equivalence():
    initial = np.ones((3, 3, 3))
    global_tdse = _velocity_calculation("HD+", initial, l_max=2)
    local_tdse = _velocity_calculation(
        "HD+", initial, l_max=2, radial_operator_mode="element-local"
    )
    representation = global_tdse.representation
    grid = representation.grid2
    weighted_derivative = grid.weights[:, None] * grid.first_derivative(0)
    np.testing.assert_allclose(
        weighted_derivative, -weighted_derivative.T, atol=1.0e-14, rtol=0
    )

    rng = np.random.default_rng(20)
    real = rng.normal(size=(2,) + initial.shape)
    imag = rng.normal(size=real.shape)
    left, right = real + 1j * imag
    time = 0.375
    global_left = global_tdse.hamiltonian(left, time)
    global_right = global_tdse.hamiltonian(right, time)
    np.testing.assert_allclose(
        local_tdse.hamiltonian(right, time), global_right, atol=2.0e-13, rtol=2.0e-13
    )
    np.testing.assert_allclose(
        representation.inner_product(left, global_right),
        representation.inner_product(global_left, right),
        atol=2.0e-13,
        rtol=2.0e-13,
    )


def test_explicit_velocity_state_can_start_at_nonzero_vector_potential():
    initial = np.full((3, 3, 3), 0.5 + 1j)
    calculation = _velocity_calculation(
        "HD+",
        initial,
        l_max=2,
        initial_time=0.25,
        integrator="crank-nicolson",
        integrator_options={"rtol": 1.0e-12, "atol": 1.0e-14},
        radial_operator_mode="element-local",
    )
    np.testing.assert_array_equal(calculation.initial_state, initial)
    result = calculation.run(progress=False)
    norm = calculation.representation.inner_product(initial, initial).real
    np.testing.assert_allclose(result.norm_history, norm, atol=2.0e-10, rtol=0)


@pytest.mark.parametrize("compute", [False, True])
def test_velocity_davidson_initialization_requires_zero_vector_potential(compute):
    if compute:
        options = {"initial_state_policy": "compute"}
    else:
        ground_state = NonBornOppenheimerDiatomicIonGroundState("HD+", l_max=2, **MODEL)
        result = ground_state.solve()
        assert result.converged
        options = {"initial_state": result}
    with pytest.raises(ValueError, match=r"A\(initial_time\)=0"):
        NonBornOppenheimerDiatomicIonTDSE(
            "HD+",
            l_max=2,
            initial_time=0.25,
            final_time=0.5,
            time_step=0.125,
            field_gauge="velocity",
            fields=lambda time: 0.3 * time,
            **MODEL,
            **options,
        )


def test_hd_fixed_axis_gauge_trajectory_and_phase():
    duration = 8.0
    peak_A = 0.05
    pulse_factor = np.pi / duration

    def vector_potential(t):
        return peak_A * np.sin(pulse_factor * t) ** 2 if 0.0 < t < duration else 0.0

    def electric_field(t):
        return (
            -peak_A * pulse_factor * np.sin(2.0 * pulse_factor * t)
            if 0.0 < t < duration
            else 0.0
        )

    def phase_integral(t):
        angle = pulse_factor * t
        return peak_A ** 2 * (
            3.0 * t / 8.0
            - np.sin(2.0 * angle) / (4.0 * pulse_factor)
            + np.sin(4.0 * angle) / (32.0 * pulse_factor)
        )

    model = dict(
        nuclear_motion="fixed_axis",
        electronic_grid=FEMDVRGridSpec([0.0, 1.0, 2.0, 4.0, 8.0, 12.0], [3] * 5),
        internuclear_grid=FEMDVRGridSpec([0.0, 1.0, 2.0, 4.0, 8.0], [3] * 4),
        l_max=4,
        progress_interval=None,
    )
    ground_state = NonBornOppenheimerDiatomicIonGroundState(
        "HD+", residual_tolerance=1.0e-9, **model
    ).solve()
    assert ground_state.converged

    common = dict(
        initial_state=ground_state,
        final_time=duration,
        time_step=0.125,
        integrator="sil",
        integrator_options={
            "rtol": 1.0e-11, "atol": 1.0e-13, "max_krylov_dimension": 30
        },
        samplers={"state": lambda state, time: state.copy()},
        **model,
    )
    length = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", fields=electric_field, field_gauge="length", **common
    )
    velocity = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", fields=vector_potential, field_gauge="velocity", **common
    )
    result_l, result_v = length.run(progress=False), velocity.run(progress=False)
    np.testing.assert_array_equal(result_l.times, result_v.times)
    np.testing.assert_allclose(result_l.norm_history, 1.0, atol=2.0e-11, rtol=0)
    np.testing.assert_allclose(result_v.norm_history, 1.0, atol=2.0e-11, rtol=0)

    representation, parameters = length.representation, length.parameters
    r, R = representation.grid1.r, representation.grid2.r
    phase_coefficient = 0.5 * (
        parameters.electronic_reduced_charge ** 2 / parameters.electronic_reduced_mass
        + parameters.internuclear_reduced_charge ** 2
        / parameters.internuclear_reduced_mass
    )
    cosines, weights = leggauss(24)
    degrees = np.arange(5)
    harmonics = legvander(cosines, degrees[-1]) * np.sqrt((2.0 * degrees + 1.0) / 2.0)

    def spatial_inverse_phase(A, state):
        # Project exp(-i A D_z) by quadrature, retaining the physical R phase.
        electron_phase = np.exp(
            -1j * A * parameters.electronic_reduced_charge * r[:, None] * cosines
        )
        nuclear_phase = np.exp(-1j * A * parameters.internuclear_reduced_charge * R)
        phase_matrix = np.einsum(
            "xa,rx,xb,x->abr", harmonics, electron_phase, harmonics, weights,
            optimize=True,
        )
        return nuclear_phase * np.einsum("abr,brj->arj", phase_matrix, state)

    def norm(state):
        return np.sqrt(representation.inner_product(state, state).real)

    trajectory_error = 0.0
    dipole_error = 0.0
    for time, left, right in zip(
        result_l.times,
        result_l.samples["state"],
        result_v.samples["state"],
        strict=True,
    ):
        restored = spatial_inverse_phase(vector_potential(time), right)
        restored *= np.exp(-1j * phase_coefficient * phase_integral(time))
        trajectory_error = max(trajectory_error, norm(left - restored))
        dipole_error = max(
            dipole_error,
            abs(
                representation.inner_product(left, length.dipole(left))
                - representation.inner_product(right, velocity.dipole(right))
            ),
        )
    final_corrected = result_v.state * np.exp(
        -1j * phase_coefficient * phase_integral(duration)
    )
    endpoint_error = norm(result_l.state - final_corrected)
    raw_endpoint_error = norm(result_l.state - result_v.state)

    assert trajectory_error < 1.0e-3
    assert dipole_error < 3.0e-4
    assert endpoint_error < 3.0e-4
    assert endpoint_error < 0.1 * raw_endpoint_error
