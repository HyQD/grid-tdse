"""Absorption, observables, and rolling restart for fixed-axis dynamics."""

import numpy as np
import pytest

from grid_tdse.real_time import load_real_time_checkpoint
from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    NonBornOppenheimerDiatomicIonTDSE,
    load_fixed_axis_diatomic_state,
)


GRIDS = {
    "electronic_grid": FEMDVRGridSpec([0.0, 2.0, 5.0], [3, 3]),
    "internuclear_grid": FEMDVRGridSpec([0.0, 1.0, 4.0], [3, 3]),
}
MODEL = {
    **GRIDS,
    "nuclear_motion": "fixed_axis",
    "final_time": 0.625,
    "time_step": 0.125,
    "progress_interval": None,
}
STATE = np.random.default_rng(42).normal(size=(3, 3, 3)) * 0.2


@pytest.mark.parametrize("coordinates", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("absorber", ["mask", "cap"])
def test_norm_loss_on_each_radial_coordinate_and_both(coordinates, absorber):
    electronic, nuclear = coordinates
    if absorber == "mask":
        options = {
            "mask_r": np.full(3, 0.95) if electronic else None,
            "mask_R": np.full(3, 0.92) if nuclear else None,
        }
        integrator = "sil"
    else:
        options = {
            "cap_r": np.full(3, -0.05j) if electronic else None,
            "cap_R": np.full(3, -0.08j) if nuclear else None,
        }
        integrator = "sia"
    tdse = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", initial_state=STATE, integrator=integrator, **MODEL, **options
    )
    result = tdse.run(progress=False)
    if absorber == "mask":
        amplitude = (0.95 if electronic else 1.0) * (0.92 if nuclear else 1.0)
        factor = amplitude ** (2 * np.arange(result.times.size))
    else:
        decay = electronic * 0.05 + nuclear * 0.08
        factor = np.exp(-2 * decay * result.times)
    np.testing.assert_allclose(
        result.norm_history, result.initial_norm * factor, atol=1.0e-10, rtol=1.0e-10
    )


def test_cap_can_be_combined_with_mask_using_crank_nicolson():
    with pytest.raises(ValueError, match="CAP requires"):
        NonBornOppenheimerDiatomicIonTDSE(
            "HD+", initial_state=STATE, cap_R=np.full(3, -0.03j), **MODEL
        )
    tdse = NonBornOppenheimerDiatomicIonTDSE(
        "HD+",
        initial_state=STATE,
        integrator="crank-nicolson",
        mask_r=np.full(3, 0.97),
        cap_R=np.full(3, -0.03j),
        **MODEL,
    )
    assert np.all(np.diff(tdse.run(progress=False).norm_history) < 0.0)


def test_raw_observables_and_sparse_marginal_norms():
    tdse = NonBornOppenheimerDiatomicIonTDSE(
        "HD+",
        initial_state=STATE,
        cap_r=np.full(3, -0.08j),
        integrator="sia",
        radial_probability_interval=2,
        samplers={"state": lambda state, time: state},
        **MODEL,
    )
    result = tdse.run(progress=False)
    representation = tdse.representation
    inner = representation.inner_product
    samples = result.samples["state"]
    np.testing.assert_allclose(
        result.energy_numerator,
        [inner(state, tdse.field_free_hamiltonian(state)).real for state in samples],
    )
    dipoles = np.array([inner(state, tdse.dipole(state)).real for state in samples])
    stretch = tdse.parameters.internuclear_reduced_charge * representation.grid2.r
    stretch_numerators = [inner(state, stretch * state).real for state in samples]
    np.testing.assert_allclose(result.total_dipole_numerator, dipoles)
    np.testing.assert_allclose(
        result.electronic_dipole_numerator, dipoles - stretch_numerators
    )
    reference = dipoles[0] / result.initial_norm
    np.testing.assert_allclose(
        result.induced_dipole_numerator, dipoles - reference * result.norm_history
    )

    steps = result.sample_steps("radial_marginals")
    np.testing.assert_array_equal(steps, [0, 2, 4, 5])
    np.testing.assert_allclose(result.radial_density_times, result.times[steps])
    np.testing.assert_allclose(
        result.radial_density_r @ representation.grid1.weights,
        result.norm_history[steps],
    )
    np.testing.assert_allclose(
        result.radial_density_R @ representation.grid2.weights,
        result.norm_history[steps],
    )


def test_rolling_resume_preserves_sparse_samples_reference_and_final_state(tmp_path):
    checkpoint_path = tmp_path / "rolling.chkpt"
    final_state_path = tmp_path / "saved-state.npz"

    def field(time):
        return 0.04 * time * (MODEL["final_time"] - time)

    def sample(state, time):
        return np.sum(state)

    def interrupt(state, time):
        if time >= 0.375:
            raise RuntimeError("interrupting an in-progress run")
        return sample(state, time)

    options = {
        **MODEL,
        "fields": field,
        "field_gauge": "velocity",
        "integrator": "sia",
        "integrator_options": {"max_refinements": 1},
        "radial_probability_interval": 3,
        "mask_r": np.array([1.0, 1.0, 0.9]),
        "cap_R": np.array([0.0, 0.0, -0.015j]),
        "samplers": {"sum": sample},
    }
    full = NonBornOppenheimerDiatomicIonTDSE("HD+", initial_state=STATE, **options)
    expected = full.run(progress=False)
    interrupted_options = {
        **options,
        "samplers": {"sum": interrupt},
        "checkpoint_path": checkpoint_path,
        "checkpoint_interval": 2,
    }
    interrupted = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", initial_state=STATE, **interrupted_options
    )
    with pytest.raises(RuntimeError, match="interrupting"):
        interrupted.run(progress=False)
    stored = load_real_time_checkpoint(checkpoint_path)
    assert stored.current_step == 2
    assert not stored.latest_segment.complete
    np.testing.assert_array_equal(
        stored.latest_segment.sample_steps("radial_marginals"), [0]
    )

    resume_options = {**options, "initial_time": stored.current_time}
    changed_field = {**resume_options, "fields": lambda time: field(time) + 0.01}
    changed_substep_field = {
        **resume_options,
        "fields": lambda time: field(time) + (0.01 if time == 0.40625 else 0.0),
    }
    changed_absorber = {**resume_options, "cap_R": np.full(3, -0.03j)}
    changed_stride = {**resume_options, "radial_probability_interval": 4}
    changed_gauge = {**resume_options, "field_gauge": "length"}
    changed_integrator = {**resume_options, "integrator": "crank-nicolson"}
    changed_integrator.pop("integrator_options")
    for changed, message in (
        (changed_field, "dynamics metadata"),
        (changed_substep_field, "dynamics metadata"),
        (changed_absorber, "dynamics metadata"),
        (changed_stride, "sample intervals"),
        (changed_gauge, "dynamics metadata"),
        (changed_integrator, "integrator settings"),
    ):
        candidate = NonBornOppenheimerDiatomicIonTDSE("HD+", **changed)
        with pytest.raises(ValueError, match=message):
            candidate.resume(stored, progress=False)

    resumed = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", final_state_path=final_state_path, **resume_options
    )
    actual = resumed.resume(checkpoint_path, progress=False)
    np.testing.assert_allclose(actual.state, expected.state, atol=2.0e-13, rtol=0)
    np.testing.assert_array_equal(actual.times, expected.times)
    np.testing.assert_allclose(actual.norm_history, expected.norm_history)
    for name, values in expected.samples.items():
        np.testing.assert_allclose(actual.samples[name], values, atol=2.0e-13, rtol=0)
    assert load_real_time_checkpoint(checkpoint_path).latest_segment.complete
    assert set(tmp_path.iterdir()) == {final_state_path, checkpoint_path}

    archive = load_fixed_axis_diatomic_state(final_state_path)
    np.testing.assert_array_equal(archive.state, actual.state)
    assert archive.snapshot.time == pytest.approx(0.625)
    assert archive.snapshot.norm == pytest.approx(actual.norm)
    assert archive.snapshot.dynamics["field_gauge"] == "velocity"
    assert archive.snapshot.integrator["method"] == "short_iterative_arnoldi"
    new_stage = NonBornOppenheimerDiatomicIonTDSE(
        "HD+", initial_state=archive, **MODEL, radial_probability_interval=None
    )
    np.testing.assert_array_equal(new_stage.initial_state, actual.state)
    assert new_stage.run(progress=False).radial_density_times is None


def test_reject_rotating_checkpoint_with_matching_storage_shape(tmp_path):
    path = tmp_path / "rotating.chkpt"
    rotating = NonBornOppenheimerDiatomicIonTDSE(
        "H2+",
        pair_exchange_parity=1,
        l_max=0,
        initial_state=np.ones((1, 3, 3)),
        final_time=0.125,
        time_step=0.125,
        progress_interval=None,
        checkpoint_path=path,
        **GRIDS,
    )
    rotating.run(progress=False)
    stored = load_real_time_checkpoint(path)
    fixed = NonBornOppenheimerDiatomicIonTDSE(
        "H2+", l_max=0, initial_time=stored.current_time, **MODEL
    )
    assert stored.state.shape == fixed.representation.psi_shape
    with pytest.raises(ValueError, match="compatibility"):
        fixed.resume(stored, progress=False)
