import numpy as np
import pytest
from scipy.linalg import expm

import grid_tdse.real_time.propagation as propagation_module
from grid_tdse.real_time import RealTimePropagator


class ExactDiagonalCustomIntegrator:
    method = "test_exact_diagonal"

    def __init__(self, energies):
        self.energies = np.asarray(energies)

    @property
    def integrator_metadata(self):
        return {
            "method": self.method,
            "order": "exact",
        }

    def __call__(self, state, time, step_size, linear_rhs):
        del time, linear_rhs
        return np.exp(-1j * step_size * self.energies) * state


def _weighted_inner_product(weights):
    def inner_product(left, right):
        return np.sum(left.conj() * right * weights)

    return inner_product


def test_real_time_accepts_metadata_described_custom_integrator():
    energies = np.array([0.4, 0.9])
    initial = np.array([1.0, -0.2j])
    custom = ExactDiagonalCustomIntegrator(energies)
    propagator = RealTimePropagator(
        final_time=0.6,
        time_step=0.2,
        integrator=custom,
        progress_interval=None,
    )

    result = propagator.propagate(
        initial,
        lambda state, time: energies * state,
        np.vdot,
    )

    np.testing.assert_allclose(
        result.state,
        np.exp(-0.6j * energies) * initial,
        atol=2.0e-14,
    )
    assert propagator.integrator == custom.method
    assert propagator.integrator_metadata == custom.integrator_metadata
    np.testing.assert_array_equal(result.linear_iterations, np.zeros(3))


@pytest.mark.parametrize(
    ("integrator", "error", "match"),
    [
        (object(), TypeError, "supported name or a callable"),
        (lambda state, time, step_size, rhs: state, TypeError, "attribute 'method'"),
    ],
)
def test_real_time_validates_custom_integrator_protocol(
    integrator,
    error,
    match,
):
    with pytest.raises(error, match=match):
        RealTimePropagator(
            final_time=0.1,
            time_step=0.1,
            integrator=integrator,
        )


@pytest.mark.parametrize("linear_solver", ["gmres", "bicgstab"])
def test_real_time_matches_crank_nicolson_cayley_factors(linear_solver):
    energies = np.array([[0.4, 0.9], [1.3, 2.0]])
    weights = np.array([[2.0, 3.0], [4.0, 5.0]])
    initial = np.array([[1.0, 0.2j], [-0.3, 0.7 - 0.1j]])
    original = initial.copy()
    propagator = RealTimePropagator(
        final_time=0.6,
        time_step=0.2,
        linear_solver=linear_solver,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=None,
    )

    result = propagator.propagate(
        initial,
        lambda state, time: energies * state,
        _weighted_inner_product(weights),
    )

    factor = (1.0 - 0.5j * result.time_step * energies) / (
        1.0 + 0.5j * result.time_step * energies
    )
    expected = initial * factor**result.n_steps
    np.testing.assert_allclose(result.state, expected, atol=2.0e-13)
    np.testing.assert_array_equal(initial, original)
    assert result.state.shape == initial.shape
    assert result.n_steps == 3
    assert result.norm == pytest.approx(result.initial_norm, abs=2.0e-13)
    np.testing.assert_allclose(
        result.norm_history,
        np.full(4, result.initial_norm),
        atol=2.0e-13,
    )
    assert result.linear_iterations.shape == (3,)
    assert np.all(result.linear_iterations > 0)
    assert np.max(result.linear_residual_norms) < 1.0e-12


def test_time_step_is_adjusted_to_reach_final_time_exactly():
    evaluated_times = []
    propagator = RealTimePropagator(
        initial_time=0.2,
        final_time=1.2,
        time_step=0.3,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=None,
    )

    def hamiltonian(state, time):
        evaluated_times.append(time)
        return time * state

    result = propagator(np.ones(2), hamiltonian, np.vdot)

    assert result.requested_time_step == pytest.approx(0.3)
    assert result.time_step == pytest.approx(0.25)
    assert result.n_steps == 4
    np.testing.assert_allclose(result.times, np.linspace(0.2, 1.2, 5))
    np.testing.assert_allclose(np.unique(evaluated_times), [0.325, 0.575, 0.825, 1.075])


def test_real_time_does_not_normalize_the_initial_state():
    initial = np.array([3.0, 4.0])
    propagator = RealTimePropagator(
        final_time=0.4,
        time_step=0.2,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=None,
    )

    result = propagator(initial, lambda state, time: 2.0 * state, np.vdot)

    assert result.initial_norm == pytest.approx(25.0)
    assert result.norm == pytest.approx(25.0, abs=1.0e-13)


def test_real_time_supports_a_shaped_preconditioner():
    calls = []

    def preconditioner(state):
        calls.append(state.shape)
        return state

    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.2,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=None,
    )
    initial = np.ones((2, 3))

    result = propagator(
        initial,
        lambda state, time: state,
        np.vdot,
        preconditioner=preconditioner,
    )

    assert result.state.shape == initial.shape
    assert calls
    assert set(calls) == {initial.shape}


def test_real_time_samples_initial_state_and_every_accepted_step():
    propagator = RealTimePropagator(
        initial_time=0.2,
        final_time=0.5,
        time_step=0.1,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=None,
    )
    initial = np.array([1.0, 2.0])

    result = propagator(
        initial,
        lambda state, time: np.zeros_like(state),
        np.vdot,
        samplers={
            "sum": lambda state, time: np.sum(state),
            "time_and_norm": lambda state, time: np.array(
                [time, np.vdot(state, state).real]
            ),
        },
    )

    np.testing.assert_allclose(result.samples["sum"], np.full(4, 3.0))
    np.testing.assert_allclose(
        result.samples["time_and_norm"],
        np.column_stack((result.times, np.full(4, 5.0))),
    )


def test_state_observer_receives_initial_and_accepted_states(tmp_path):
    events = []

    def observe(state, step, time, diagnostics, final, checkpoint):
        assert not state.flags.writeable
        events.append((step, time, diagnostics, final, checkpoint, state.copy()))

    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.1,
        integrator="sil",
        progress_interval=None,
    )
    result = propagator.propagate(
        np.array([1.0, 0.0]),
        lambda state, time: np.array([state[0], 2.0 * state[1]]),
        np.vdot,
        state_observer=observe,
        checkpoint_path=tmp_path / "observed.chkpt",
    )

    assert [event[0] for event in events] == [0, 1, 2]
    assert [event[1] for event in events] == pytest.approx([0.0, 0.1, 0.2])
    assert events[0][2] is None
    assert events[1][2] is result.history[0]
    assert events[2][2] is result.history[1]
    assert [event[3] for event in events] == [False, False, True]
    assert [event[4] for event in events] == [False, False, True]


def test_state_observer_must_be_callable():
    propagator = RealTimePropagator(final_time=0.1, time_step=0.1)

    with pytest.raises(TypeError, match="state_observer must be callable"):
        propagator.propagate(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            state_observer=1.0,
        )


def test_post_step_transformation_precedes_diagnostics_and_sampling():
    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.1,
        progress_interval=None,
    )
    initial = np.ones(2)

    result = propagator.propagate(
        initial,
        lambda state, time: np.zeros_like(state),
        np.vdot,
        post_step=lambda state, time: 0.5 * state,
        samplers={"amplitudes": lambda state, time: state.copy()},
    )

    np.testing.assert_allclose(result.state, 0.25 * initial)
    np.testing.assert_allclose(result.norm_history, [2.0, 0.5, 0.125])
    np.testing.assert_allclose(
        result.samples["amplitudes"],
        [initial, 0.5 * initial, 0.25 * initial],
    )


@pytest.mark.parametrize(
    ("post_step", "error", "message"),
    [
        (1.0, TypeError, "callable"),
        (lambda state, time: np.ones(3), ValueError, "shape"),
        (
            lambda state, time: np.array([np.nan, 0.0]),
            ValueError,
            "non-finite",
        ),
    ],
)
def test_real_time_validates_post_step_transformations(
    post_step, error, message
):
    propagator = RealTimePropagator(final_time=0.1, time_step=0.1)

    with pytest.raises(error, match=message):
        propagator.propagate(
            np.ones(2),
            lambda state, time: np.zeros_like(state),
            np.vdot,
            post_step=post_step,
        )


def test_sampler_receives_a_read_only_state_view():
    propagator = RealTimePropagator(
        final_time=0.1,
        time_step=0.1,
        progress_interval=None,
    )

    def mutate(state, time):
        state[0] = time
        return 0.0

    with pytest.raises(ValueError, match="read-only"):
        propagator(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            samplers={"mutation": mutate},
        )


@pytest.mark.parametrize(
    ("samplers", "error", "message"),
    [
        ([lambda state, time: 0.0], TypeError, "mapping"),
        ({"": lambda state, time: 0.0}, ValueError, "nonempty"),
        ({"value": 1.0}, TypeError, "callable"),
        (
            {"value": lambda state, time: np.nan},
            ValueError,
            "non-finite",
        ),
    ],
)
def test_real_time_validates_samplers(samplers, error, message):
    propagator = RealTimePropagator(final_time=0.1, time_step=0.1)

    with pytest.raises(error, match=message):
        propagator(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            samplers=samplers,
        )


def test_sampler_output_shape_must_remain_constant():
    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.1,
        progress_interval=None,
    )

    with pytest.raises(ValueError, match="changed its output shape"):
        propagator(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            samplers={
                "changing": lambda state, time: (
                    np.ones(1) if time == 0.0 else np.ones(2)
                )
            },
        )


@pytest.mark.parametrize(
    ("initial_state", "hamiltonian", "inner_product", "error", "message"),
    [
        (
            np.zeros(2),
            lambda state, time: state,
            np.vdot,
            ValueError,
            "zero norm",
        ),
        (
            np.ones(2),
            lambda state, time: np.ones(3),
            np.vdot,
            ValueError,
            "shape",
        ),
        (
            np.ones(2),
            lambda state, time: state,
            lambda left, right: np.ones(2),
            ValueError,
            "scalar",
        ),
        (
            np.ones(2),
            lambda state, time: state,
            lambda left, right: 1.0 + 1.0j,
            ValueError,
            "imaginary part",
        ),
        (
            np.ones(2),
            lambda state, time: np.array([np.nan, 1.0]),
            np.vdot,
            ValueError,
            "non-finite",
        ),
    ],
)
def test_real_time_rejects_invalid_representation_operations(
    initial_state,
    hamiltonian,
    inner_product,
    error,
    message,
):
    propagator = RealTimePropagator(final_time=0.1, time_step=0.1)

    with pytest.raises(error, match=message):
        propagator(initial_state, hamiltonian, inner_product)


@pytest.mark.parametrize(
    ("keyword", "value", "error"),
    [
        ("initial_time", np.inf, ValueError),
        ("final_time", 0.0, ValueError),
        ("time_step", 0.0, ValueError),
        ("integrator", "invalid", ValueError),
        ("linear_solver", "invalid", ValueError),
        ("linear_rtol", 0.0, ValueError),
        ("linear_max_iterations", 1.5, TypeError),
        ("gmres_restart", 0, ValueError),
        ("max_krylov_dimension", 0, ValueError),
        ("krylov_rtol", -1.0, ValueError),
        ("max_krylov_refinements", -1, ValueError),
        ("krylov_reorthogonalize", 1, TypeError),
        ("krylov_breakdown_tolerance", 0.0, ValueError),
        ("reality_tolerance", -1.0, ValueError),
        ("progress_interval", 0, ValueError),
        ("progress_bar", 1, TypeError),
    ],
)
def test_real_time_validates_propagator_options(keyword, value, error):
    options = {"final_time": 1.0, "time_step": 0.1, keyword: value}
    if keyword == "linear_rtol":
        options["linear_atol"] = 0.0
    with pytest.raises(error):
        RealTimePropagator(**options)


def test_real_time_reports_progress_at_requested_interval_and_final_step(capsys):
    assert RealTimePropagator(final_time=1.0, time_step=0.1).progress_interval == 10
    propagator = RealTimePropagator(
        final_time=0.7,
        time_step=0.1,
        linear_rtol=1.0e-13,
        linear_atol=1.0e-15,
        progress_interval=3,
    )

    propagator(np.ones(2), lambda state, time: state, np.vdot)

    lines = capsys.readouterr().out.splitlines()
    assert [int(line.split()[1].split("/")[0]) for line in lines] == [3, 6, 7]
    assert all("t=" in line for line in lines)
    assert all("norm=" in line for line in lines)
    assert all("linear_iterations=" in line for line in lines)
    assert all("linear_residual=" in line for line in lines)


def test_real_time_progress_can_be_disabled(capsys):
    propagator = RealTimePropagator(
        final_time=0.1,
        time_step=0.1,
        progress_interval=None,
    )
    propagator(np.ones(2), lambda state, time: state, np.vdot)

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("integrator", "diagnostic_names"),
    [
        ("crank-nicolson", {"iterations", "residual"}),
        ("sia", {"calls", "dimension", "error"}),
    ],
)
def test_real_time_tqdm_progress_bar_reports_step_diagnostics(
    monkeypatch,
    capsys,
    integrator,
    diagnostic_names,
):
    progress_bars = []

    class RecordingProgressBar:
        def __init__(self, **options):
            self.options = options
            self.updates = []
            self.postfixes = []
            self.closed = False
            progress_bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, error_type, error, traceback):
            del error_type, error, traceback
            self.closed = True

        def set_postfix(self, values, *, refresh):
            assert not refresh
            self.postfixes.append(values.copy())

        def update(self, amount):
            self.updates.append(amount)

    monkeypatch.setattr(propagation_module, "tqdm", RecordingProgressBar)
    propagator = RealTimePropagator(
        final_time=0.3,
        time_step=0.1,
        integrator=integrator,
        max_krylov_dimension=2,
        progress_interval=1,
        progress_bar=True,
    )

    result = propagator(np.ones(2), lambda state, time: state, np.vdot)

    assert result.n_steps == 3
    assert capsys.readouterr().out == ""
    assert len(progress_bars) == 1
    progress = progress_bars[0]
    assert progress.options == {
        "total": 3,
        "initial": 0,
        "desc": "TDSE",
        "unit": "step",
        "dynamic_ncols": True,
    }
    assert progress.updates == [1, 1, 1]
    assert progress.closed
    assert len(progress.postfixes) == 3
    assert set(progress.postfixes[-1]) == {
        "t",
        "norm",
        *diagnostic_names,
    }


def test_real_time_tqdm_progress_bar_closes_after_failure(monkeypatch):
    progress_bars = []

    class RecordingProgressBar:
        def __init__(self, **options):
            del options
            self.closed_with = None
            progress_bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, error_type, error, traceback):
            del error, traceback
            self.closed_with = error_type

        def set_postfix(self, values, *, refresh):
            del values, refresh

        def update(self, amount):
            del amount

    monkeypatch.setattr(propagation_module, "tqdm", RecordingProgressBar)
    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.1,
        progress_bar=True,
    )

    def failing_hamiltonian(state, time):
        del state, time
        raise RuntimeError("simulated failure")

    with pytest.raises(RuntimeError, match="simulated failure"):
        propagator(np.ones(2), failing_hamiltonian, np.vdot)

    assert len(progress_bars) == 1
    assert progress_bars[0].closed_with is RuntimeError


@pytest.mark.parametrize(
    "integrator",
    ["sil", "sia", "cf4-sil", "cf4-sia"],
)
def test_krylov_integrators_match_exact_hermitian_propagation(integrator):
    hamiltonian = np.array(
        [[0.4, 0.1 - 0.2j], [0.1 + 0.2j, 1.1]], dtype=complex
    )
    initial = np.array([1.0, -0.3j])
    propagator = RealTimePropagator(
        final_time=0.6,
        time_step=0.2,
        integrator=integrator,
        max_krylov_dimension=2,
        krylov_rtol=1.0e-13,
        krylov_atol=1.0e-15,
        progress_interval=None,
    )

    result = propagator(
        initial,
        lambda state, time: hamiltonian @ state,
        np.vdot,
    )

    expected = expm(-1j * 0.6 * hamiltonian) @ initial
    np.testing.assert_allclose(result.state, expected, atol=2.0e-13)
    assert result.norm == pytest.approx(result.initial_norm, abs=3.0e-13)
    assert np.all(result.linear_iterations == 0)
    assert np.all(result.linear_residual_norms == 0.0)
    assert np.all(result.krylov_operator_calls > 0)
    assert np.all(result.krylov_accepted_substeps > 0)
    assert np.all(result.krylov_dimensions == 2)
    assert np.all(result.krylov_error_estimates >= 0.0)


@pytest.mark.parametrize(
    "integrator",
    ["sil", "sia", "cf4-sil", "cf4-sia"],
)
def test_krylov_integrators_use_batched_inner_products(integrator):
    hamiltonian = np.array(
        [[0.4, 0.1 - 0.2j], [0.1 + 0.2j, 1.1]], dtype=complex
    )
    initial = np.array([1.0, -0.3j])
    batch_sizes = []

    def inner_products(left, right):
        batch_sizes.append(len(left))
        return np.asarray([np.vdot(values, right) for values in left])

    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.2,
        integrator=integrator,
        max_krylov_dimension=2,
        krylov_rtol=1.0e-13,
        krylov_atol=1.0e-15,
        progress_interval=None,
    )

    result = propagator.propagate(
        initial,
        lambda state, time: hamiltonian @ state,
        np.vdot,
        inner_products=inner_products,
    )

    expected = expm(-0.2j * hamiltonian) @ initial
    np.testing.assert_allclose(result.state, expected, atol=2.0e-13)
    assert batch_sizes
    assert max(batch_sizes) > 1


def test_crank_nicolson_rejects_batched_inner_products():
    propagator = RealTimePropagator(final_time=0.1, time_step=0.1)

    with pytest.raises(ValueError, match="supported only by integrators"):
        propagator.propagate(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            inner_products=lambda left, right: np.asarray(
                [np.vdot(values, right) for values in left]
            ),
        )


@pytest.mark.parametrize("integrator", ["sia", "cf4-sia"])
def test_arnoldi_integrators_match_exact_cap_like_propagation(integrator):
    hamiltonian = np.array(
        [[0.5 - 0.2j, 0.1], [0.1, 1.0 - 0.4j]], dtype=complex
    )
    initial = np.array([1.0, 0.5j])
    propagator = RealTimePropagator(
        final_time=0.4,
        time_step=0.2,
        integrator=integrator,
        max_krylov_dimension=2,
        krylov_rtol=1.0e-13,
        krylov_atol=1.0e-15,
        progress_interval=None,
    )

    result = propagator(
        initial,
        lambda state, time: hamiltonian @ state,
        np.vdot,
    )

    expected = expm(-1j * 0.4 * hamiltonian) @ initial
    np.testing.assert_allclose(result.state, expected, atol=2.0e-13)
    assert result.norm < result.initial_norm


@pytest.mark.parametrize("integrator", ["sil", "sia"])
def test_krylov_integrators_sample_the_hamiltonian_at_midpoints(integrator):
    evaluated_times = []
    propagator = RealTimePropagator(
        initial_time=0.2,
        final_time=0.6,
        time_step=0.2,
        integrator=integrator,
        max_krylov_dimension=2,
        progress_interval=None,
    )

    def hamiltonian(state, time):
        evaluated_times.append(time)
        return np.array([0.4, 0.9]) * state

    propagator(np.ones(2), hamiltonian, np.vdot)

    np.testing.assert_allclose(np.unique(evaluated_times), [0.3, 0.5])


@pytest.mark.parametrize("integrator", ["cf4-sil", "cf4-sia"])
def test_cf4_integrators_sample_both_gauss_nodes(integrator):
    evaluated_times = []
    propagator = RealTimePropagator(
        initial_time=0.2,
        final_time=0.4,
        time_step=0.2,
        integrator=integrator,
        max_krylov_dimension=2,
        progress_interval=None,
    )

    def hamiltonian(state, time):
        evaluated_times.append(time)
        return np.array([0.4, 0.9]) * state

    propagator(np.ones(2), hamiltonian, np.vdot)

    expected = [
        0.2 + 0.2 * node
        for node in (
            0.5 - np.sqrt(3.0) / 6.0,
            0.5 + np.sqrt(3.0) / 6.0,
        )
    ]
    np.testing.assert_allclose(np.unique(evaluated_times), expected)


def test_cf4_forwards_structured_linear_combination_factory():
    hamiltonian_calls = []
    factory_calls = []
    energies = np.array([0.4, 0.9])
    initial = np.array([1.0, -0.3j])

    def hamiltonian(state, time):
        hamiltonian_calls.append(time)
        return energies * state

    def factory(linear_rhs, nodes, weights):
        factory_calls.append((linear_rhs, nodes, weights))
        return lambda state: -1j * sum(weights) * energies * state

    propagator = RealTimePropagator(
        final_time=0.2,
        time_step=0.2,
        integrator="cf4-sia",
        max_krylov_dimension=2,
        krylov_rtol=1.0e-13,
        krylov_atol=1.0e-15,
        progress_interval=None,
    )
    result = propagator.propagate(
        initial,
        hamiltonian,
        np.vdot,
        linear_combination_factory=factory,
    )

    np.testing.assert_allclose(
        result.state,
        np.exp(-0.2j * energies) * initial,
        atol=2.0e-13,
    )
    assert len(factory_calls) == 2
    assert hamiltonian_calls == []
    assert propagator.integrator_metadata["method"] == (
        "commutator_free_magnus4_arnoldi"
    )


def test_non_cf4_integrator_rejects_linear_combination_factory():
    propagator = RealTimePropagator(
        final_time=0.1,
        time_step=0.1,
        integrator="sia",
    )

    with pytest.raises(ValueError, match="supported only.*cf4"):
        propagator.propagate(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            linear_combination_factory=lambda linear_rhs, nodes, weights: (
                lambda state: state
            ),
        )


@pytest.mark.parametrize(
    "integrator",
    ["sil", "sia", "cf4-sil", "cf4-sia"],
)
def test_krylov_integrators_reject_preconditioners(integrator):
    propagator = RealTimePropagator(
        final_time=0.1,
        time_step=0.1,
        integrator=integrator,
    )

    with pytest.raises(ValueError, match="preconditioner is not supported"):
        propagator(
            np.ones(2),
            lambda state, time: state,
            np.vdot,
            preconditioner=lambda state: state,
        )


@pytest.mark.parametrize(
    "integrator",
    ["sil", "sia", "cf4-sil", "cf4-sia"],
)
def test_krylov_progress_reports_exponential_diagnostics(integrator, capsys):
    propagator = RealTimePropagator(
        final_time=0.1,
        time_step=0.1,
        integrator=integrator,
        max_krylov_dimension=2,
        progress_interval=1,
    )

    propagator(np.ones(2), lambda state, time: state, np.vdot)

    output = capsys.readouterr().out
    assert "operator_calls=" in output
    assert "krylov_dimension=" in output
    assert "krylov_error=" in output
    assert "linear_iterations=" not in output
