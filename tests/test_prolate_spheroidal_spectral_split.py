from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from grid_tdse.prolate_spheroidal import (
    CartesianRadiusCosineMask,
    OneElectronDiatomicSystem,
    ProlateSpheroidalAbsorbingBoundaries,
    ProlateSpheroidalCubicCAP,
    ProlateSpheroidalFixedMSpectralSplitOperator,
    ProlateSpheroidalFixedMTimeDependentHamiltonian,
    ProlateSpheroidalOneElectronHamiltonian,
    diagonalize_fixed_m,
)
from grid_tdse.real_time import (
    RealTimePropagator,
    load_real_time_checkpoint,
    save_real_time_checkpoint,
)


class ConstantField:
    gauge = "length"

    def __init__(self, amplitude):
        self.amplitude = float(amplitude)

    def __call__(self, time):
        del time
        return self.amplitude


@pytest.fixture(scope="module")
def spectral_problem():
    system = OneElectronDiatomicSystem(
        nuclear_charge1=1.0,
        nuclear_charge2=1.0,
        half_bond_length=1.0,
        name="H2+",
    )
    hamiltonian = ProlateSpheroidalOneElectronHamiltonian(
        system,
        xi_boundaries=[1.0, 3.0],
        xi_points_per_element=5,
        eta_degree=5,
        m_max=0,
    )
    eigenstates = diagonalize_fixed_m(
        hamiltonian,
        m=0,
        n_states=1,
        solver="direct",
    )
    return hamiltonian, eigenstates


def _propagator(split_operator, final_time, time_step, *, initial_time=0.0):
    return RealTimePropagator(
        initial_time=initial_time,
        final_time=final_time,
        time_step=time_step,
        integrator=split_operator,
        progress_interval=None,
    )


def _state_error(hamiltonian, candidate, reference):
    difference = candidate - reference
    return np.sqrt(
        hamiltonian.inner_product(difference, difference).real
    )


def test_complete_field_free_spectral_step_is_exact(spectral_problem):
    hamiltonian, eigenstates = spectral_problem
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(hamiltonian)
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    final_time = 0.3

    result = action.propagate(
        _propagator(split_operator, final_time, 0.1),
        eigenstates.orbital,
    )

    expected = (
        np.exp(-1j * eigenstates.electronic_energy * final_time)
        * eigenstates.orbital
    )
    np.testing.assert_allclose(result.state, expected, atol=2.0e-13)
    assert result.norm == pytest.approx(result.initial_norm, abs=2.0e-13)
    assert split_operator.complete_eigensystem
    assert split_operator.retained_dimension == split_operator.dimension
    assert split_operator.maximum_eigenpair_residual < 1.0e-11


def test_spectral_strang_step_has_second_order_global_convergence(
    spectral_problem,
):
    hamiltonian, eigenstates = spectral_problem
    field = ConstantField(0.08)
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=field,
    )
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    final_time = 0.4

    symmetric_hamiltonian = hamiltonian.fixed_m_matrix(
        representation="symmetric"
    ).toarray()
    spatial_diagonal = action.dipole_interaction.spatial_action(
        np.ones(hamiltonian.fixed_m_shape()),
    ).reshape(-1)
    exact_matrix = symmetric_hamiltonian + np.diag(
        field.amplitude * spatial_diagonal
    )
    symmetric_initial = hamiltonian.to_symmetric_fixed_m(
        eigenstates.orbital
    ).reshape(-1)
    exact_symmetric = expm(-1j * final_time * exact_matrix) @ symmetric_initial
    exact = hamiltonian.from_symmetric_fixed_m(
        exact_symmetric.reshape(hamiltonian.fixed_m_shape())
    )

    errors = []
    for time_step in (0.1, 0.05):
        result = action.propagate(
            _propagator(split_operator, final_time, time_step),
            eigenstates.orbital,
        )
        errors.append(_state_error(hamiltonian, result.state, exact))
        assert result.norm == pytest.approx(1.0, abs=3.0e-13)

    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.08)


def test_diagonal_cap_and_checkpoint_are_supported(
    spectral_problem,
    tmp_path,
):
    hamiltonian, _ = spectral_problem
    boundaries = ProlateSpheroidalAbsorbingBoundaries(
        hamiltonian.representation,
        cap=ProlateSpheroidalCubicCAP(alpha=0.4, eta=1.0),
    )
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        absorbing_boundaries=boundaries,
    )
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    rng = np.random.default_rng(9182)
    state = rng.normal(size=hamiltonian.fixed_m_shape()) + 1j * rng.normal(
        size=hamiltonian.fixed_m_shape()
    )
    state /= np.sqrt(hamiltonian.inner_product(state, state).real)
    checkpoint_path = tmp_path / "spectral-split.chkpt"

    result = action.propagate(
        _propagator(split_operator, 0.2, 0.1),
        state,
        checkpoint_path=checkpoint_path,
        checkpoint_interval=1,
        compatibility_metadata=action.archive_metadata(),
    )

    assert result.norm < result.initial_norm
    stored = load_real_time_checkpoint(checkpoint_path)
    assert stored.latest_segment.complete
    assert stored.latest_segment.integrator["method"] == split_operator.method
    assert stored.latest_segment.integrator["complete_eigensystem"] is True


def test_post_step_mask_is_supported(spectral_problem):
    hamiltonian, _ = spectral_problem
    boundaries = ProlateSpheroidalAbsorbingBoundaries(
        hamiltonian.representation,
        mask=CartesianRadiusCosineMask(r0=1.5),
    )
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        absorbing_boundaries=boundaries,
    )
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    state = np.zeros(hamiltonian.fixed_m_shape(), dtype=complex)
    state[-1] = 1.0
    state /= np.sqrt(hamiltonian.inner_product(state, state).real)

    result = action.propagate(
        _propagator(split_operator, 0.1, 0.1),
        state,
    )

    assert result.norm < result.initial_norm


def test_spectral_split_rejects_velocity_gauge_and_mismatched_action(
    spectral_problem,
):
    hamiltonian, eigenstates = spectral_problem
    vector_potential = ConstantField(0.02)
    vector_potential.gauge = "velocity"
    velocity_action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=vector_potential,
        field_gauge="velocity",
    )
    with pytest.raises(ValueError, match="requires length gauge"):
        ProlateSpheroidalFixedMSpectralSplitOperator(velocity_action)

    first = ProlateSpheroidalFixedMTimeDependentHamiltonian(hamiltonian)
    second = ProlateSpheroidalFixedMTimeDependentHamiltonian(hamiltonian)
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(first)
    with pytest.raises(ValueError, match="different.*Hamiltonian"):
        second.propagate(
            _propagator(split_operator, 0.1, 0.1),
            eigenstates.orbital,
        )


def test_spectral_split_energy_cutoff_is_explicit_projection(
    spectral_problem,
):
    hamiltonian, eigenstates = spectral_problem
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(hamiltonian)
    retained = ProlateSpheroidalFixedMSpectralSplitOperator(
        action,
        energy_cutoff=eigenstates.electronic_energy + 0.2,
    )

    assert retained.retained_dimension < retained.dimension
    assert retained.complete_eigensystem is False
    assert retained.integrator_metadata["energy_cutoff"] == pytest.approx(
        eigenstates.electronic_energy + 0.2
    )

    with pytest.raises(ValueError, match="excludes every"):
        ProlateSpheroidalFixedMSpectralSplitOperator(
            action,
            energy_cutoff=eigenstates.electronic_energy - 1.0,
        )


@pytest.mark.parametrize("legacy_residual", [False, True])
def test_spectral_split_resume_ignores_eigenpair_diagnostic(
    spectral_problem, tmp_path, legacy_residual
):
    hamiltonian, eigenstates = spectral_problem
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=ConstantField(0.04),
    )
    original = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    initial = eigenstates.orbital
    final_time = 0.5
    time_step = 0.125
    path = tmp_path / "interrupted-spectral-split.chkpt"
    compatibility = action.archive_metadata()

    def sample(state, time):
        del time
        return action.inner_product(initial, state)

    def interrupt(state, time):
        if time > 0.25:
            raise RuntimeError("simulated interruption")
        return sample(state, time)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        action.propagate(
            _propagator(original, final_time, time_step),
            initial,
            samplers={"overlap": interrupt},
            checkpoint_path=path,
            checkpoint_interval=2,
            compatibility_metadata=compatibility,
        )

    stored = load_real_time_checkpoint(path)
    assert stored.current_time == 0.25
    assert not stored.latest_segment.complete
    assert "maximum_eigenpair_residual" not in stored.latest_segment.integrator
    if legacy_residual:
        legacy_integrator = {
            **stored.latest_segment.integrator,
            "maximum_eigenpair_residual": original.maximum_eigenpair_residual,
        }
        legacy_segment = replace(stored.latest_segment, integrator=legacy_integrator)
        save_real_time_checkpoint(
            path, replace(stored, segments=(legacy_segment,)), overwrite=True
        )

    restarted_action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=ConstantField(0.04),
    )
    restarted = ProlateSpheroidalFixedMSpectralSplitOperator(restarted_action)
    # A different BLAS thread count can change this diagnostic.
    restarted.maximum_eigenpair_residual = original.maximum_eigenpair_residual + 1e-12
    propagator = _propagator(
        restarted, final_time, time_step, initial_time=stored.current_time
    )
    different_cutoff = ProlateSpheroidalFixedMSpectralSplitOperator(
        restarted_action, energy_cutoff=eigenstates.electronic_energy + 0.2
    )
    incompatible = _propagator(
        different_cutoff, final_time, time_step, initial_time=stored.current_time
    )
    with pytest.raises(ValueError, match="original integrator settings"):
        incompatible.resume(
            path,
            restarted_action,
            restarted_action.inner_product,
            samplers={"overlap": sample},
            compatibility_metadata=compatibility,
        )

    resumed = propagator.resume(
        path,
        restarted_action.apply,
        restarted_action.inner_product,
        samplers={"overlap": sample},
        compatibility_metadata=compatibility,
    )
    uninterrupted = action.propagate(
        _propagator(original, final_time, time_step),
        initial,
        samplers={"overlap": sample},
    )

    np.testing.assert_array_equal(resumed.times, uninterrupted.times)
    np.testing.assert_allclose(resumed.state, uninterrupted.state, atol=2e-13, rtol=0)
    np.testing.assert_allclose(
        resumed.samples["overlap"], uninterrupted.samples["overlap"], atol=2e-13, rtol=0
    )
    assert load_real_time_checkpoint(path).latest_segment.complete


@pytest.mark.parametrize("use_bound_method", [False, True])
def test_spectral_split_accepts_matching_direct_hamiltonian(
    spectral_problem,
    use_bound_method,
):
    hamiltonian, eigenstates = spectral_problem
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=ConstantField(0.08),
    )
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)
    supplied_action = action.apply if use_bound_method else action

    direct = _propagator(split_operator, 0.25, 0.125).propagate(
        eigenstates.orbital,
        supplied_action,
        action.inner_product,
    )
    wrapped = action.propagate(
        _propagator(split_operator, 0.25, 0.125),
        eigenstates.orbital,
    )

    np.testing.assert_allclose(direct.state, wrapped.state, rtol=0.0, atol=1.0e-14)


@pytest.mark.parametrize("entry_point", ["propagate", "resume", "continue_from"])
def test_spectral_split_rejects_mismatched_direct_hamiltonian(
    spectral_problem,
    tmp_path,
    entry_point,
):
    hamiltonian, eigenstates = spectral_problem
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=ConstantField(0.08),
    )
    other_action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        fields=ConstantField(0.12),
    )
    split_operator = ProlateSpheroidalFixedMSpectralSplitOperator(action)

    if entry_point == "propagate":
        source = eigenstates.orbital
        propagator = _propagator(split_operator, 0.25, 0.125)
    else:
        path = tmp_path / "interrupted.chkpt"

        def interrupt_after_checkpoint(
            state, step, time, diagnostics, final, checkpoint
        ):
            if checkpoint:
                raise RuntimeError("simulated interruption")

        with pytest.raises(RuntimeError, match="simulated interruption"):
            action.propagate(
                _propagator(split_operator, 0.25, 0.125),
                eigenstates.orbital,
                checkpoint_path=path,
                checkpoint_interval=1,
                state_observer=interrupt_after_checkpoint,
            )
        source = load_real_time_checkpoint(path)
        assert source.current_time == pytest.approx(0.125)
        assert not source.latest_segment.complete
        propagator = _propagator(
            split_operator, 0.25, 0.125, initial_time=source.current_time
        )

    def wrapped_action(state, time):
        return action(state, time)

    advance = getattr(propagator, entry_point)
    for mismatched_action in (
        other_action,
        other_action.apply,
        hamiltonian.apply_fixed_m,
        action.inner_product,
        wrapped_action,
    ):
        with pytest.raises(ValueError, match="(?i)hamiltonian"):
            advance(source, mismatched_action, action.inner_product)
