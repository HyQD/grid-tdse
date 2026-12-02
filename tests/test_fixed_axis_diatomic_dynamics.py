"""Regression tests for axial fixed-axis length-gauge propagation."""

import numpy as np
import pytest
from electromagnetic_fields import SineSquareLaser
from scipy.integrate import solve_ivp

from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    NonBornOppenheimerDiatomicIonGroundState,
    NonBornOppenheimerDiatomicIonTDSE,
)


ELECTRONIC_GRID = FEMDVRGridSpec([0.0, 2.0, 5.0], [3, 3])
INTERNUCLEAR_GRID = FEMDVRGridSpec([0.0, 1.0, 4.0], [3, 3])
MODEL = {
    "electronic_grid": ELECTRONIC_GRID,
    "internuclear_grid": INTERNUCLEAR_GRID,
    "l_max": 2,
    "nuclear_motion": "fixed_axis",
    "progress_interval": None,
}


@pytest.fixture(scope="module")
def ground_states():
    return {
        ion: NonBornOppenheimerDiatomicIonGroundState(
            ion, residual_tolerance=2.0e-11, **MODEL
        ).solve()
        for ion in ("H2+", "HD+", "D2+")
    }


def _dipole_matrix(calculation):
    representation = calculation.representation
    p = representation.specification.parameters
    r, R = representation.grid1.r, representation.grid2.r
    pair_mass = p.reference_mass + p.partner_mass
    charge = p.reference_charge + p.partner_charge + p.electron_charge
    xi_r = p.electron_charge - charge * p.electron_mass / (pair_mass + p.electron_mass)
    xi_R = (
        p.partner_charge * p.reference_mass - p.reference_charge * p.partner_mass
    ) / pair_mass

    # Multiplication by cos(theta) in the normalized Y_l0 basis.
    l_next = np.arange(1, representation.specification.l_max + 1)
    adjacent = l_next / np.sqrt(4 * l_next ** 2 - 1)
    cosine = np.diag(adjacent, 1) + np.diag(adjacent, -1)
    electronic = xi_r * np.kron(cosine, np.diag(np.repeat(r, R.size)))
    internuclear = xi_R * np.diag(np.tile(R, cosine.shape[0] * r.size))
    return electronic, internuclear


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_axial_dipole_matches_angular_recurrence_and_stretch_term(ion):
    initial = np.ones((3, 3, 3))
    calculation = NonBornOppenheimerDiatomicIonTDSE(
        ion,
        initial_state=initial,
        fields=(lambda time: 0.1 + time, (0.0, 0.0, -2.0)),
        final_time=0.5,
        time_step=0.25,
        **MODEL,
    )
    assert calculation.representation.electronic_basis.states == (
        (0, 0), (1, 0), (2, 0)
    )
    rng = np.random.default_rng(83)
    state = np.zeros_like(initial, dtype=complex)
    state[1] = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    original = state.copy()

    electronic, internuclear = _dipole_matrix(calculation)
    expected_electronic = (electronic @ state.ravel()).reshape(state.shape)
    expected_stretch = (internuclear @ state.ravel()).reshape(state.shape)
    dipole_state = calculation.dipole(state)
    np.testing.assert_allclose(dipole_state, expected_electronic + expected_stretch)
    np.testing.assert_allclose(dipole_state[[0, 2]], expected_electronic[[0, 2]])
    np.testing.assert_allclose(dipole_state[1], expected_stretch[1], atol=1.0e-14)
    assert np.linalg.norm(dipole_state[[0, 2]]) > 0.0
    if ion == "HD+":
        assert calculation.representation.inner_product(state, dipole_state).real > 0
    else:
        np.testing.assert_array_equal(dipole_state[1], 0.0)

    time = 0.3
    h0 = calculation.field_free_hamiltonian(state)
    np.testing.assert_allclose(
        calculation.hamiltonian(state, time) - h0,
        (0.1 + time) * (expected_electronic + expected_stretch),
        atol=1.0e-14,
    )
    np.testing.assert_array_equal(state, original)


@pytest.mark.parametrize("ion", ["H2+", "HD+", "D2+"])
def test_field_free_lanczos_preserves_ground_state_norm_energy_and_phase(
    ion, ground_states
):
    ground_state = ground_states[ion]
    assert ground_state.converged
    calculation = NonBornOppenheimerDiatomicIonTDSE(
        ion,
        initial_state=ground_state,
        integrator="sil",
        integrator_options={"rtol": 1.0e-12, "atol": 1.0e-14},
        final_time=0.75,
        time_step=0.125,
        samplers={"state": lambda state, time: state.copy()},
        **MODEL,
    )
    representation = calculation.representation
    result = calculation.run(progress=False)
    initial = ground_state.embed_into(representation)
    np.testing.assert_array_equal(calculation.initial_state, initial)
    expected = np.exp(-1j * ground_state.energy * result.times)
    states = result.samples["state"]
    np.testing.assert_allclose(
        states, expected[:, None, None, None] * initial, atol=2.0e-10, rtol=1.0e-10
    )
    np.testing.assert_allclose(result.norm_history, 1.0, atol=2.0e-11, rtol=0)
    energies = [
        representation.inner_product(state, calculation.field_free_hamiltonian(state))
        for state in states
    ]
    np.testing.assert_allclose(energies, ground_state.energy, atol=2.0e-11, rtol=0)


def _weighted_dense_reference(calculation, field, times):
    shape = calculation.representation.psi_shape
    dimension = np.prod(shape)
    grid1, grid2 = calculation.representation.grid1, calculation.representation.grid2
    metric_root = np.broadcast_to(
        np.sqrt(grid1.weights[:, None] * grid2.weights[None, :]), shape
    ).ravel()
    h0 = np.column_stack(
        [
            calculation.field_free_hamiltonian(column.reshape(shape)).ravel()
            for column in np.eye(dimension)
        ]
    )
    h0 = metric_root[:, None] * h0 / metric_root[None, :]
    np.testing.assert_allclose(h0, h0.T.conj(), atol=1.0e-13, rtol=0)
    electronic, internuclear = _dipole_matrix(calculation)
    dipole = electronic + internuclear

    propagation = solve_ivp(
        lambda time, state: -1j * (h0 - field(time) * dipole) @ state,
        (times[0], times[-1]),
        metric_root * calculation.initial_state.ravel().astype(complex),
        t_eval=times,
        method="DOP853",
        rtol=2.0e-12,
        atol=2.0e-14,
    )
    assert propagation.success, propagation.message
    return propagation.y.T, metric_root


@pytest.mark.parametrize(
    ("ion", "integrator", "omega", "coarse_step", "fine_tolerance"),
    [
        ("H2+", "sil", 0.057, 0.5, 2.0e-4),
        ("HD+", "sil", 0.057, 0.5, 2.0e-4),
        ("D2+", "sil", 0.057, 0.5, 2.0e-4),
        ("HD+", "crank-nicolson", 0.57, 0.125, 2.0e-3),
    ],
)
def test_weak_pulse_trajectory_matches_dense_reference_under_refinement(
    ion, integrator, omega, coarse_step, fine_tolerance, ground_states
):
    field = SineSquareLaser(E0=0.001, omega=omega, ncycles=1, phase=0.0, gauge="length")
    final_time = np.ceil(2.0 * np.pi / omega / coarse_step) * coarse_step
    common = dict(
        initial_state=ground_states[ion],
        fields=field,
        integrator=integrator,
        integrator_options={"rtol": 2.0e-12, "atol": 1.0e-14},
        radial_operator_mode=(
            "element-local" if integrator == "crank-nicolson" else "global"
        ),
        final_time=final_time,
        samplers={"state": lambda state, time: state.copy()},
        **MODEL,
    )
    coarse = NonBornOppenheimerDiatomicIonTDSE(ion, time_step=coarse_step, **common)
    fine = NonBornOppenheimerDiatomicIonTDSE(ion, time_step=coarse_step / 2, **common)
    coarse_result, fine_result = coarse.run(progress=False), fine.run(progress=False)
    np.testing.assert_array_equal(coarse_result.times, fine_result.times[::2])

    duration = 2.0 * np.pi / omega

    def reference_field(time):
        if time < 0.0 or time > duration:
            return 0.0
        return 0.001 * np.sin(np.pi * time / duration) ** 2 * np.sin(omega * time)

    reference, metric_root = _weighted_dense_reference(
        coarse, reference_field, coarse_result.times
    )
    coarse_states = coarse_result.samples["state"].reshape(reference.shape)
    fine_states = fine_result.samples["state"][::2].reshape(reference.shape)
    coarse_error = np.linalg.norm(coarse_states * metric_root - reference, axis=1).max()
    fine_error = np.linalg.norm(fine_states * metric_root - reference, axis=1).max()

    assert fine_error < fine_tolerance
    assert coarse_error > 3.5 * fine_error
    np.testing.assert_allclose(fine_result.norm_history, 1.0, atol=5.0e-10, rtol=0)


def test_closed_box_uses_the_supplied_state_without_renormalizing(ground_states):
    model = ground_states["H2+"].representation.specification
    initial_state = 0.5 * ground_states["H2+"].embed_into(model.build())
    calculation = NonBornOppenheimerDiatomicIonTDSE(
        "H2+",
        initial_state=initial_state,
        final_time=0.5,
        time_step=0.25,
        integrator="sil",
        **MODEL,
    )
    result = calculation.run(progress=False)
    np.testing.assert_allclose(result.norm_history, 0.25, atol=1.0e-12, rtol=0)


def test_fixed_axis_dynamics_can_compute_and_embed_a_davidson_state():
    calculation = NonBornOppenheimerDiatomicIonTDSE(
        "D2+",
        initial_state_policy="compute",
        ground_state_options={"residual_tolerance": 1.0e-10, "progress_interval": None},
        final_time=0.25,
        time_step=0.25,
        **MODEL,
    )
    assert calculation.ground_state.converged
    assert calculation.ground_state.residual_norm < 1.0e-10
    np.testing.assert_array_equal(calculation.initial_state[1], 0.0)
    assert calculation.run(progress=False).norm == pytest.approx(1.0, abs=1.0e-12)


def test_hd_stretch_remains_active_in_single_channel_basis():
    calculation = NonBornOppenheimerDiatomicIonTDSE(
        "HD+",
        initial_state=np.ones((1, 3, 3)),
        fields=(lambda time: 0.02, (lambda time: 0.03, (0.0, 0.0, -1.0))),
        final_time=0.25,
        time_step=0.25,
        **(MODEL | {"l_max": 0}),
    )
    state = calculation.initial_state
    _, stretch = _dipole_matrix(calculation)
    expected = (stretch @ state.ravel()).reshape(state.shape)
    np.testing.assert_allclose(calculation.dipole(state), expected, atol=1.0e-14)
    np.testing.assert_allclose(
        calculation.hamiltonian(state, 0.0) - calculation.field_free_hamiltonian(state),
        0.01 * expected,
        atol=1.0e-14,
    )


@pytest.mark.parametrize(
    ("options", "exception", "message"),
    [
        ({"field_gauge": "invalid"}, ValueError, "field_gauge must be"),
        (
            {"fields": (lambda time: 0.1, (1.0, 0.0, 0.0))},
            NotImplementedError,
            "only z-polarized fields",
        ),
        ({"wf_representation": "coupled"}, ValueError, "wf_representation='uncoupled'"),
    ],
)
def test_fixed_axis_rejects_unsupported_field_or_basis(options, exception, message):
    with pytest.raises(exception, match=message):
        NonBornOppenheimerDiatomicIonTDSE(
            "H2+",
            initial_state=np.ones((3, 3, 3)),
            final_time=0.25,
            time_step=0.25,
            **MODEL,
            **options,
        )
