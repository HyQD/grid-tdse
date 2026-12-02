"""Sparse real-time trajectory sampling and rolling restart regressions."""

import json

import numpy as np
import pytest

from grid_tdse.real_time import RealTimePropagator, load_real_time_checkpoint


def _propagator(initial_time=0.0, final_time=0.7):
    return RealTimePropagator(
        initial_time=initial_time,
        final_time=final_time,
        time_step=0.1,
        progress_interval=None,
    )


def _hamiltonian(state, time):
    return (np.array([0.4, 0.9]) + time) * state


def _samplers():
    return {
        "dense": lambda state, time: float(time),
        "sparse": lambda state, time: state.copy(),
    }


def test_sparse_checkpoint_resumes_at_off_stride_step(tmp_path):
    path = tmp_path / "rolling.chkpt"
    initial = np.array([1.0, 0.2j])
    schedule = {"sparse": 3}
    setup = {
        "samplers": _samplers(),
        "sample_intervals": schedule,
        "checkpoint_path": path,
        "checkpoint_interval": 2,
    }

    def interrupt(state, step, time, diagnostics, final, checkpoint):
        if step == 4:
            assert checkpoint
            raise RuntimeError("planned interruption")

    with pytest.raises(RuntimeError, match="planned interruption"):
        _propagator().propagate(
            initial, _hamiltonian, np.vdot, state_observer=interrupt, **setup
        )

    interrupted = load_real_time_checkpoint(path)
    assert set(tmp_path.iterdir()) == {path}
    assert interrupted.current_step == 4
    assert interrupted.latest_segment.sample_intervals == schedule
    np.testing.assert_array_equal(interrupted.latest_segment.sample_steps("sparse"), [0, 3])
    np.testing.assert_allclose(interrupted.latest_segment.sample_times("sparse"), [0, 0.3])

    with pytest.raises(ValueError, match="original sample intervals"):
        _propagator(interrupted.current_time).resume(
            path, _hamiltonian, np.vdot, **(setup | {"sample_intervals": {}})
        )
    resumed = _propagator(interrupted.current_time).resume(
        path, _hamiltonian, np.vdot, **setup
    )
    uninterrupted = _propagator().propagate(
        initial, _hamiltonian, np.vdot, samplers=_samplers(), sample_intervals=schedule
    )
    np.testing.assert_allclose(resumed.state, uninterrupted.state, rtol=0, atol=1.0e-14)
    np.testing.assert_allclose(resumed.samples["sparse"], uninterrupted.samples["sparse"])
    np.testing.assert_allclose(resumed.samples["dense"], uninterrupted.samples["dense"])
    np.testing.assert_array_equal(resumed.sample_steps("sparse"), [0, 3, 6, 7])
    np.testing.assert_allclose(resumed.sample_times("sparse"), [0, 0.3, 0.6, 0.7])
    np.testing.assert_array_equal(resumed.sample_times("dense"), resumed.times)
    completed = load_real_time_checkpoint(path)
    assert completed.latest_segment.complete
    assert completed.latest_segment.sample_intervals == schedule
    np.testing.assert_array_equal(completed.latest_segment.sample_steps("sparse"), [0, 3, 6, 7])

    continued = _propagator(resumed.final_time, final_time=1.2).continue_from(
        completed, _hamiltonian, np.vdot, samplers=_samplers(), sample_intervals={"sparse": 4}
    )
    np.testing.assert_array_equal(continued.sample_steps("sparse"), [0, 4, 5])
    completed = load_real_time_checkpoint(path)
    assert len(completed.segments) == 2
    assert completed.segments[0].sample_intervals == schedule
    assert completed.segments[1].sample_intervals == {"sparse": 4}


def test_dense_checkpoints_keep_version_three(tmp_path):
    path = tmp_path / "dense.chkpt"
    result = _propagator(final_time=0.1).propagate(
        np.ones(2),
        _hamiltonian,
        np.vdot,
        samplers=_samplers(),
        sample_intervals={"sparse": 1},
        checkpoint_path=path,
    )
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
    assert metadata["format_version"] == 3
    assert load_real_time_checkpoint(path).latest_segment.sample_intervals == {}
    assert result.sample_intervals == {}


@pytest.mark.parametrize("intervals, error", [
    ({"unknown": 2}, ValueError),
    ({"sparse": 0}, ValueError),
    ({"sparse": 1.5}, TypeError),
    ({"sparse": True}, TypeError),
])
def test_reject_invalid_sample_intervals(intervals, error):
    with pytest.raises(error):
        _propagator().propagate(
            np.ones(2),
            _hamiltonian,
            np.vdot,
            samplers=_samplers(),
            sample_intervals=intervals,
        )
