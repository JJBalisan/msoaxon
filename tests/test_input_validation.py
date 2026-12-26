"""Inputs no cell or search could use raise a clear ValueError (issue #72).

Each case used to return a silent wrong answer (a window at a negative
margin, NaN conductances), or fail deep inside numpy or scipy with a message
that did not name the argument. The model runs are patched to fail the test
if they are reached, so a passing test also shows that the error arrives
before any simulation.
"""

import inspect
import math
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _dispatch,
    _solve,
    coincidence,
    constants,
    models,
    multi,
    resonance,
    spiking,
    synaptic,
    two,
)

BAD = [0.0, -1.0, float("nan")]


@pytest.fixture
def no_simulation(monkeypatch):
    """Fails the test if anything reaches a model run or the solver."""

    def reached(*args, **kw):
        raise AssertionError("a model run happened before the check")

    for name in ("_run", "response", "spikes"):
        monkeypatch.setattr(_dispatch, name, reached)
    monkeypatch.setattr(_solve, "integrate", reached)


@pytest.fixture
def no_solver(monkeypatch):
    """Fails the test if a run gets past the models' own checks."""

    def reached(*args, **kw):
        raise AssertionError("the solver was reached before the check")

    monkeypatch.setattr(_solve, "integrate", reached)


# --- coincidence: margins and the criterion ---


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_window_rejects_a_margin_that_is_not_positive(no_simulation, bad):
    with pytest.raises(ValueError, match=r"margin must be > 0"):
        coincidence._window(models._Resolved("two", -68.0, 3, {}), bad)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_window_with_events_rejects_a_margin_that_is_not_positive(
    no_simulation, bad
):
    with pytest.raises(ValueError, match=r"margin must be > 0"):
        coincidence._window(
            models._Resolved("two", -68.0, 3, {}), bad, dt_inh=-0.1
        )


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_window_edges_rejects_a_margin_that_is_not_positive(no_simulation, bad):
    src = synaptic.PairSource()
    with pytest.raises(ValueError, match=r"margin must be > 0"):
        coincidence._window_edges(
            models._Resolved("two", -68.0, 3, {}), bad, events=src
        )


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_half_width_rejects_a_negative_margin(bad):
    with pytest.raises(ValueError, match=r"margin must be >= 0"):
        coincidence.threshold_curve_width(
            [0.0, 0.1, 0.2], [80.0, 90.0, 120.0], bad
        )


def test_half_width_still_takes_a_zero_margin():
    assert (
        coincidence.threshold_curve_width([0.0, 0.1], [80.0, 90.0], 0.0) == 0.0
    )


@pytest.mark.parametrize("bad", BAD)
def test_resolve_criterion_rejects_a_float_that_is_not_positive(bad):
    with pytest.raises(ValueError, match=r"criterion must be > 0"):
        coincidence._resolve_criterion(
            bad, models._Resolved("two", -68.0, 3, {})
        )


@pytest.mark.parametrize("bad", BAD)
def test_threshold_rejects_a_float_criterion_that_is_not_positive(
    no_simulation, bad
):
    with pytest.raises(ValueError, match=r"criterion must be > 0"):
        coincidence._threshold(
            models._Resolved("two", -68.0, 3, {}), 0.0, criterion=bad
        )


# --- with_dendrites: sizes ---


@pytest.mark.parametrize(
    "kw",
    [
        {"n_seg": 0},
        {"n_seg": -1},
        {"length": 0.0},
        {"length": -10.0},
        {"length": float("nan")},
        {"diameter": 0.0},
        {"diameter": -1.0},
    ],
)
def test_with_dendrites_rejects_sizes_that_are_not_positive(kw):
    name = next(iter(kw))
    with pytest.raises(ValueError, match=rf"{name} must be > 0"):
        multi.with_dendrites(**kw)


# --- the models: t_end, max_step, r1 ---

EPSG = ("EPSG", 5.0, 9.0, 60.0, 3, "active-full")


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_a_t_end_that_is_not_positive(no_simulation, model, bad):
    with pytest.raises(ValueError, match=r"t_end must be > 0"):
        model(*EPSG, bad, -68.0, 1)


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_a_max_step_that_is_not_positive(
    no_simulation, model, bad
):
    with pytest.raises(ValueError, match=r"max_step must be > 0"):
        model(*EPSG, 20.0, -68.0, 1, max_step=bad)


@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_an_infinite_t_end(no_simulation, model):
    """It allocated until memory ran out (#278)."""
    with pytest.raises(ValueError, match=r"^t_end must be finite, got inf$"):
        model(*EPSG, math.inf, -68.0, 1)


@pytest.mark.parametrize("bad", [*BAD, math.inf])
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_a_tol_that_is_not_positive_and_finite(
    no_simulation, model, bad
):
    """A negative tol gave wrong numbers (#278)."""
    want = r"^tol must be (> 0|finite), got "
    with pytest.raises(ValueError, match=want):
        model(*EPSG, 20.0, -68.0, 1, tol=bad)


@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_a_tol_of_none_is_the_models_own(model):
    run = (*EPSG, 8.0, -68.0, 1)
    own = {multi.mso_axon: multi, two.two_cpt: two}[model]
    assert own.RTOL == own.ATOL
    (t, x), (t_own, x_own) = model(*run, tol=None), model(*run, tol=own.RTOL)
    np.testing.assert_array_equal(t, t_own)
    np.testing.assert_array_equal(x, x_own)


@pytest.mark.parametrize(
    ("fn", "arg", "kw", "named"),
    [
        (coincidence.coincidence_window, 0.03, {"max_delay": math.inf}, None),
        (
            coincidence.coincidence_window,
            0.03,
            {"max_delay": math.inf, "dt_inh": -0.1},
            None,
        ),
        (resonance.soma_impedance, 200.0, {"settle": math.inf}, "t_end"),
        (resonance.sine_threshold_current, 200.0, {"dur": math.inf}, "t_end"),
    ],
    ids=["window", "window-inhibition", "impedance", "sine"],
)
@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
def test_searches_and_measures_reject_an_infinite_time(
    cell, fn, arg, kw, named, no_solver
):
    """Each of these hung (#278). The solver is patched, so none can here."""
    named = named or "max_delay"
    with pytest.raises(ValueError, match=rf"^{named} must be finite, got inf"):
        fn(cell, arg, **kw)


@pytest.mark.parametrize("bad", BAD)
def test_two_cpt_rejects_an_r1_that_is_not_positive(no_simulation, bad):
    with pytest.raises(ValueError, match=r"r1 must be > 0"):
        two.two_cpt(*EPSG, 20.0, -68.0, 1, r1=bad)


@pytest.mark.parametrize("bad", BAD)
def test_get_params_rejects_an_r1_that_is_not_positive(bad):
    with pytest.raises(ValueError, match=r"r1 must be > 0"):
        two.get_params(-68.0, 3, 1, "active-full", r1=bad)


# --- two_cpt: the calibration and the conductances must be finite (#170) ---
#
# Each used to run on past get_params and fail in the 1.12.0 rest check with
# numpy's LinAlgError ("Array must not contain infs or NaNs"), after
# RuntimeWarnings from the equations; none names the argument.

INF = [float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", BAD)
def test_two_cpt_rejects_a_tau_est_that_is_not_positive(no_simulation, bad):
    with pytest.raises(ValueError, match=r"tau_est must be > 0"):
        two.two_cpt(*EPSG, 6.0, -68.0, 1, tau_est=bad)


@pytest.mark.parametrize("bad", BAD)
def test_get_params_rejects_a_tau_est_that_is_not_positive(bad):
    with pytest.raises(ValueError, match=r"tau_est must be > 0"):
        two.get_params(-68.0, 3, 1, "active-full", tau_est=bad)


# the keyword, the value, and the message's bound: a positive infinity
# clears "> 0" and ">= 0", so it is reported as not finite; a negative
# one fails the bound first, as 0 and NaN do
NOT_FINITE = [
    ("v0", float("inf"), "finite"),
    ("v0", float("-inf"), "finite"),
    ("v0", float("nan"), "finite"),
    ("r1", float("inf"), "finite"),
    ("r1", float("-inf"), "> 0"),
    ("tau_est", float("inf"), "finite"),
    ("tau_est", float("-inf"), "> 0"),
    ("gC", float("inf"), "finite"),
    ("gC", float("-inf"), "> 0"),
    ("gC", float("nan"), "> 0"),
    ("area_ratio", float("inf"), "finite"),
    ("area_ratio", float("nan"), "> 0"),
    ("gNa2", float("inf"), "finite"),
    ("gNa2", float("-inf"), ">= 0"),
    ("gNa2", float("nan"), ">= 0"),
    ("gKHT", float("inf"), "finite"),
    ("gKHT", float("-inf"), ">= 0"),
    ("gKHT", float("nan"), ">= 0"),
]


@pytest.mark.parametrize(("name", "bad", "bound"), NOT_FINITE)
def test_get_params_rejects_a_value_that_is_not_finite(name, bad, bound):
    kw = {"v0": -68.0, name: bad}
    with pytest.raises(ValueError, match=rf"{name} must be {bound}"):
        two.get_params(kw.pop("v0"), 3, 1, "active-full", **kw)


@pytest.mark.parametrize(("name", "bad", "bound"), NOT_FINITE)
def test_two_cpt_rejects_a_value_that_is_not_finite(
    no_simulation, name, bad, bound
):
    kw = {"v0": -68.0, name: bad}
    with pytest.raises(ValueError, match=rf"{name} must be {bound}"):
        two.two_cpt(*EPSG, 6.0, kw.pop("v0"), 1, **kw)


@pytest.mark.parametrize(
    "kw",
    [{"tau_est": 0.0}, {"tau_est": float("nan")}, {"gNa2": float("inf")}],
    ids=["tau_est=0", "tau_est=nan", "gNa2=inf"],
)
def test_two_cpt_names_the_argument_before_any_arithmetic(no_simulation, kw):
    # issue #170's three cases: the ValueError, and no RuntimeWarning (a
    # divide by zero or an invalid value) ahead of it
    name = next(iter(kw))
    with (
        warnings.catch_warnings(),
        pytest.raises(ValueError, match=rf"^{name} must be"),
    ):
        warnings.simplefilter("error")
        args = ("EPSG", 5, 10, 1.0, 3, "active-full", 6, -68.0, 1)
        two.two_cpt(*args, **kw)


def test_two_cpt_still_takes_goldwyns_calibration(no_simulation):
    # the checks accept every calibration in use: no_simulation fails the
    # test at the solver, so this gets exactly that far
    kw = dict(two.GOLDWYN_2019)
    with pytest.raises(AssertionError, match="a model run happened"):
        two.two_cpt(*EPSG, 6.0, kw.pop("v0"), 1, **kw)


# --- SynParams: EPSG kinetics ---


@pytest.mark.parametrize(
    "tau", [(0.1, 0.1), (-0.1, 0.18), (0.1, -0.18), (0.0, 0.18)]
)
def test_syn_params_rejects_equal_or_non_positive_taus(tau):
    with pytest.raises(ValueError, match=r"epsg_tau needs"):
        synaptic.SynParams(epsg_tau=tau)


def test_syn_params_takes_the_kinetics_in_use():
    for tau in (synaptic.EPSG_TAU, (0.1, 0.3), synaptic.IPSG_TAU):
        assert synaptic.SynParams(epsg_tau=tau).epsg_tau == tau


# --- matlab_round with digits > 0 ---


def test_matlab_round_is_exact_for_positive_digits():
    assert spiking.matlab_round(0.3, 1) == 0.3
    assert spiking.matlab_round(0.25, 1) == 0.3
    assert spiking.matlab_round(-0.25, 1) == -0.3
    assert spiking.matlab_round(1.2345, 2) == 1.23


def test_matlab_round_is_unchanged_for_the_digits_callers_use():
    """threshold.halving_threshold passes 0 and -1 only: same bits as before."""

    def old(x, digits):
        scale = 10.0**digits
        return math.copysign(math.floor(abs(x) * scale + 0.5), x) * (
            10.0**-digits
        )

    xs = np.random.default_rng(72).uniform(-5000.0, 5000.0, 2000)
    xs = np.concatenate([xs, np.arange(-200.0, 200.0, 0.5)])
    for digits in (0, -1):
        for x in xs:
            assert spiking.matlab_round(x, digits).hex() == old(x, digits).hex()


# --- finite values and whole compartment numbers (#281) ---
#
# A nan time dropped the stimulus and returned a resting run, a compartment
# of 2.5 ran, and the rest failed in the solver with errors that differ
# between the modes and name no argument.

NAN = math.nan
MODELS = pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])


def _run(model, stim="step", **change):
    """One 10 ms run of a model with some arguments changed."""
    args = {"start": 2.0, "stop": 8.0, "amp": 50.0, "node": 3, "t_end": 10.0}
    args |= {"v0": -68.0, "input_node": 1, "model_type": "active-full"}
    return model(stim, **(args | change))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start": NAN}, "start must be finite, got nan"),
        ({"start": -math.inf}, "start must be finite, got -inf"),
        ({"stop": NAN}, "stop must be finite or inf, got nan"),
        ({"stop": -math.inf}, "stop must be finite or inf, got -inf"),
        ({"amp": NAN}, "amp must be finite, got nan"),
        ({"amp": math.inf}, "amp must be finite, got inf"),
        ({"v0": NAN}, "v0 must be finite, got nan"),
        ({"stop_on_spike": NAN}, "stop_on_spike must be finite or inf"),
        ({"node": 2.5}, "node must be a whole number, got 2.5"),
        ({"input_node": 1.5}, "input_node must be a whole number, got 1.5"),
        ({"node": [3]}, r"node must be a whole number, got \[3\]"),
        ({"node": np.array([3])}, "node must be a whole number"),
        ({"input_node": NAN}, "input_node must be a whole number, got nan"),
        ({"input_node": None}, "input_node must be a whole number, got None"),
    ],
)
@MODELS
def test_models_name_a_bad_argument(no_solver, model, change, message):
    for stim in ("step", "EPSGpair"):
        with pytest.raises(ValueError, match=f"^{message}"):
            _run(model, stim, **change)


@MODELS
def test_a_ramp_needs_a_finite_stop(no_solver, model):
    for stim in ("ramp", "ramp2"):
        with pytest.raises(ValueError, match="^stop must be finite, got inf"):
            _run(model, stim, stop=math.inf)


@pytest.mark.parametrize(
    ("stim", "field"),
    [
        ("sine", "sine_freq"),
        ("Synaptic", "t_end"),
        ("Synaptic", "syn_freq"),
        ("Synaptic", "gE"),
        ("SynapticPair", "VsynE"),
        ("SynapticPair", "diff"),
    ],
)
@MODELS
def test_models_check_the_syn_fields_their_stimulus_uses(
    no_solver, model, stim, field
):
    for bad in (NAN, math.inf):
        syn = synaptic.SynParams(**{field: bad})
        with pytest.raises(ValueError, match=rf"^syn\.{field} must be finite"):
            _run(model, stim, syn=syn)


def test_input_node2_is_a_whole_number(no_solver):
    with pytest.raises(ValueError, match="^input_node2 must be a whole"):
        _run(multi.mso_axon, "EPSGbilateral", input_node2=2.5)


@MODELS
def test_an_events_time_constants_are_finite(no_solver, model):
    syn = synaptic.SynParams(events=(synaptic.Event(5.0, tau=(0.1, math.inf)),))
    with pytest.raises(ValueError, match=r"^events\[0\]\.tau must be finite"):
        _run(model, "Events", syn=syn)


@pytest.mark.parametrize("bad", [2.5, NAN, math.inf, [3], np.array([3]), None])
@pytest.mark.parametrize(
    "build",
    [
        lambda n: Multi(node=n),
        lambda n: Two(node=n),
        lambda n: synaptic.Event(5.0, node=n),
        lambda n: two.get_params(-68.0, n, 1, "active-full"),
    ],
    ids=["Multi", "Two", "Event", "get_params"],
)
def test_a_node_is_one_whole_number(build, bad):
    with pytest.raises(ValueError, match="^node must be a whole number"):
        build(bad)


WHOLE = [3.0, np.int64(3), np.float32(3), np.array(3), np.array(3.0)]


@pytest.mark.parametrize("three", WHOLE, ids=[repr(w) for w in WHOLE])
@MODELS
def test_any_whole_number_names_a_compartment(model, three):
    """They passed the range check, and could fail after it."""
    one = three - 2
    spike = {"amp": 60.0, "stop": 2.0, "stop_on_spike": 10.0, "t_end": 6.0}
    want = _run(model, "EPSGpair", **spike)[1]
    got = _run(model, "EPSGpair", **spike, node=three, input_node=one)[1]
    np.testing.assert_array_equal(got, want)
    events = [(synaptic.Event(2.0, node=k),) for k in (1, one)]
    want, got = (
        _run(model, "Events", syn=synaptic.SynParams(events=e))[1]
        for e in events
    )
    np.testing.assert_array_equal(got, want)
    if model is multi.mso_axon:
        want, got = (
            _run(model, "EPSGbilateral", input_node2=k)[1] for k in (3, three)
        )
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("three", WHOLE, ids=[repr(w) for w in WHOLE])
def test_cells_and_dendrites_keep_whole_numbers_as_ints(three):
    for cell in (Multi, Two):
        assert cell(node=three) == cell(node=3)
        assert hash(cell(node=three)) == hash(cell(node=3))
        assert type(cell(node=three).node) is int
    assert type(synaptic.Event(5.0, node=three).node) is int
    a, b = (multi.with_dendrites(n_seg=n) for n in (3, three))
    assert a == b and a.key == b.key and a.n == b.n
    np.testing.assert_array_equal(a.g_ax, b.g_ax)


def test_what_a_stimulus_ignores_is_not_checked():
    """SynParams asks only for the fields in use; Events has its own times."""
    short = synaptic.SynParams(t_end=10.0, diff=NAN)  # SynapticPair's alone
    for model in (multi.mso_axon, two.two_cpt):
        got = _run(model, "Synaptic", syn=short)[1]
        want = _run(model, "Synaptic", syn=synaptic.SynParams(t_end=10.0))[1]
        np.testing.assert_array_equal(got, want)
    syn = synaptic.SynParams(
        sine_freq=NAN, gE=NAN, events=(synaptic.Event(2.0),)
    )
    for model in (multi.mso_axon, two.two_cpt):
        for stim, bad in (
            ("step", {}),
            ("Events", {"start": NAN, "stop": NAN}),
        ):
            got = _run(model, stim, syn=syn, **bad)[1]
            want = _run(model, stim, syn=synaptic.SynParams(events=syn.events))
            np.testing.assert_array_equal(got, want[1])


@MODELS
def test_what_works_at_infinity_still_does(model):
    """An input that stays on: stop=inf is a stop after the run's end."""
    for stim in ("step", "sine", "EPSG"):
        on, late = (_run(model, stim, stop=s)[1] for s in (math.inf, 1e6))
        np.testing.assert_array_equal(on, late)
    whole = _run(model, node=np.int64(3), input_node=np.int64(1))[1]
    np.testing.assert_array_equal(whole, _run(model)[1])


def test_a_dendrite_still_takes_an_infinite_length_constant():
    flat = multi.with_dendrites(klt_lambda=math.inf).g_klt[-5:]
    assert np.ptp(flat) == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "v0",
        "soma_klt_scale",
        "ais_klt_scale",
        "soma_na_vhalf",
        "dendrite_klt_scale",
    ],
)
def test_membrane_names_a_value_that_is_not_finite(name):
    for bad in (NAN, math.inf):
        kw = {"v0": -68.0, "morph": multi.with_dendrites(), name: bad}
        with pytest.raises(ValueError, match=f"^{name} must be finite"):
            multi.membrane(**kw)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("length", math.inf),
        ("diameter", math.inf),
        ("n_seg", 2.5),
        ("klt_lambda", NAN),
        ("klt_lambda", -math.inf),
        ("n_seg", np.array([3])),
        ("dendrite_ra", NAN),
        ("dendrite_ra", math.inf),
    ],
)
def test_with_dendrites_names_a_bad_argument(name, bad):
    with pytest.raises(ValueError, match=f"^{name} must be "):
        multi.with_dendrites(**{name: bad})


@pytest.mark.parametrize("bad", [NAN, math.inf, -math.inf])
@pytest.mark.parametrize("name", ["t0", "g", "g_sd", "jitter"])
def test_fibre_events_need_finite_numbers(name, bad):
    """An onset drawn at -inf was clipped to 0, a valid one."""
    with pytest.raises(ValueError, match=f"^{name} must be finite"):
        synaptic.fibre_events(2, 0, **{name: bad})
    with pytest.raises(ValueError, match="^delay must be finite"):
        synaptic.bilateral_events(bad, 0)
    poisson = {"rate": 100.0, "duration": 10.0}
    for drive in poisson:
        with pytest.raises(ValueError, match=f"^{drive} must be finite"):
            synaptic.fibre_events(2, 0, **(poisson | {drive: bad}))
    with pytest.raises(ValueError, match="^tau must be finite"):
        synaptic.fibre_events(2, 0, tau=(0.1, bad))


def test_a_fibres_compartment_is_checked_when_nothing_is_released():
    """It was checked by the events alone, of which there may be none."""
    for none in ({"release_p": 0.0}, {"rate": 0.0, "duration": 1.0}):
        with pytest.raises(ValueError, match="^node must be a whole number"):
            synaptic.fibre_events(4, 0, node=1.5, **none)
        for nodes in ((1.5, 2), (2, 1.5)):
            rng = np.random.default_rng(0)
            with pytest.raises(ValueError, match="^nodes must be a whole"):
                synaptic.bilateral_events(0.0, rng, nodes=nodes, **none)
            assert rng.random() == np.random.default_rng(0).random()  # undrawn


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tau": (0, 1)}, "tau must be 0 < rise < decay, got"),
        ({"tau": (0.2, 0.1)}, "tau must be 0 < rise < decay, got"),
        ({"nodes": (1,)}, "nodes must be two compartments, got"),
        ({"nodes": (1, 2, 3)}, "nodes must be two compartments, got"),
        ({"nodes": 1}, "nodes must be two compartments, got"),
    ],
)
def test_random_events_are_checked_before_any_draw(change, message):
    """A draw before the error would change the caller's next trial."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=f"^{message}"):
        synaptic.bilateral_events(0.0, rng, jitter=0.1, **change)
    if "tau" in change:
        with pytest.raises(ValueError, match=f"^{message}"):
            synaptic.fibre_events(1, rng, jitter=0.1, **change)
    assert rng.random() == np.random.default_rng(0).random()


@pytest.mark.parametrize(
    ("n", "rate", "message"),
    [
        (-1, 200.0, "n must be >= 1, got -1"),
        (0, 200.0, "n must be >= 1, got 0"),
        (1.5, 200.0, "n must be a whole number, got 1.5"),
        (2, 0.0, "freq must be > 0, got 0.0"),
        (2, -5.0, "freq must be > 0, got -5.0"),
        (2, NAN, "freq must be finite, got nan"),
        (2, math.inf, "freq must be finite, got inf"),
    ],
)
def test_an_epsc_train_needs_pulses_and_a_rate(n, rate, message):
    """They gave no events, or a ZeroDivisionError."""
    with pytest.raises(ValueError, match=f"^{message}"):
        synaptic.epsc_train(n, rate, 1.0)
    assert len(synaptic.epsc_train(np.int64(2), 200.0, 1.0)) == 2


@pytest.mark.parametrize(
    "tau", [(0.1, math.inf), (NAN, 0.18), (0.1, 0.1), (-0.1, 0.18)]
)
@MODELS
def test_epsg_kinetics_set_later_are_checked(no_solver, model, tau):
    """SynParams checks them when it is built, but it can be changed."""
    syn = synaptic.SynParams()
    syn.epsg_tau = tau
    stims = ["EPSG", "EPSGpair"]
    if model is multi.mso_axon:
        stims.append("EPSGbilateral")
    for stim in stims:
        site = {"input_node2": 1} if stim == "EPSGbilateral" else {}
        with pytest.raises(ValueError, match="^epsg_tau "):
            _run(model, stim, syn=syn, **site)


@MODELS
def test_a_step_does_not_use_the_epsg_kinetics(model):
    syn = synaptic.SynParams()
    want = _run(model, "step", syn=syn)[1]
    syn.epsg_tau = (0.1, math.inf)
    got = _run(model, "step", syn=syn)[1]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("bad", [NAN, math.inf])
@pytest.mark.parametrize(
    "name",
    [
        "ih_slope",
        "ih_tau_fit",
        "kht_vhalf",
        "kht_slope",
        "kht_power",
        "kht_tau",
    ],
)
def test_the_gate_presets_settings_are_checked(no_solver, name, bad):
    """The arguments of the whole-cell h and KHT presets (#246)."""
    knob = {name: (79.0, bad, -61.5, 800.0) if name == "ih_tau_fit" else bad}
    for cell in (Multi(membrane=knob), Two(params=knob)):
        with pytest.raises(ValueError, match=f"^{name} must be "):
            msoaxon.run(cell, "step", 1.0, 2.0, 10.0, 4.0)


# --- inputs with no meaning (#281) ---

SPANS = [
    (m, s)
    for m in (multi.mso_axon, two.two_cpt)
    for s in ("step", "sine", "Synaptic", "SynapticPair", "EPSG")
    if (m, s) != (two.two_cpt, "EPSG")  # it runs on past stop
]


@pytest.mark.parametrize(("model", "stim"), SPANS)
def test_models_refuse_a_stop_before_the_start(no_solver, model, stim):
    """It was a resting run."""
    with pytest.raises(ValueError, match="^stop must be >= start, got start=8"):
        _run(model, stim, start=8.0, stop=2.0)


@MODELS
def test_stop_and_start_in_either_order_where_they_are_onsets(model):
    for stim, start, stop in (("EPSGpair", 4.0, 3.0), ("step", 3.0, 3.0)):
        t, _ = _run(model, stim, start=start, stop=stop)
        assert t[-1] == 10.0
    if model is two.two_cpt:
        _run(model, "EPSG", start=4.0, stop=3.0)


@pytest.mark.parametrize("bad", [0.0, -74.0, NAN])
@pytest.mark.parametrize("name", ["klt_lambda", "dendrite_ra"])
def test_with_dendrites_needs_a_positive(name, bad):
    with pytest.raises(ValueError, match=f"^{name} must be (> 0|finite)"):
        multi.with_dendrites(**{name: bad})


def test_an_infinite_klt_lambda_is_a_uniform_density():
    g_klt = multi.with_dendrites(klt_lambda=math.inf).g_klt[multi.N :]
    assert (g_klt == g_klt[0]).all() and g_klt[0] > 0


@pytest.mark.parametrize(
    "name", ["soma_klt_scale", "ais_klt_scale", "dendrite_klt_scale"]
)
def test_a_klt_scale_may_be_zero_but_not_negative(name):
    morph = multi.with_dendrites()
    multi.membrane(-68.0, morph=morph, **{name: 0.0})
    with pytest.raises(ValueError, match=f"^{name} must be >= 0"):
        multi.membrane(-68.0, morph=morph, **{name: -1.0})


# --- values that are not numbers, such as a string from a file or a form ---

NOT_NUMBERS = ["1", None, [1.0]]


@pytest.mark.parametrize("bad", NOT_NUMBERS)
@pytest.mark.parametrize(
    "name", ["ih_reversal", "ih_slope", "kht_vhalf", "kht_slope", "kht_tau"]
)
def test_membrane_names_a_gate_setting_that_is_not_a_number(name, bad):
    """It was a TypeError without the name."""
    if name == "kht_tau" and bad is None:
        return  # the default
    with pytest.raises(ValueError, match=f"^{name} must be a number, got"):
        multi.membrane(-68.0, **{name: bad})


@pytest.mark.parametrize("bad", NOT_NUMBERS)
def test_get_params_names_an_ih_reversal_that_is_not_a_number(bad):
    with pytest.raises(ValueError, match="^ih_reversal must be a number"):
        two.get_params(-68.0, 3, 1, "active-full", ih_reversal=bad)


@pytest.mark.parametrize("bad", [None, 79.0])
def test_ih_tau_fit_takes_numbers_only(bad):
    with pytest.raises(ValueError, match="^ih_tau_fit must be four finite"):
        multi.membrane(-68.0, ih_tau_fit=bad)


@pytest.mark.parametrize("bad", ["79", ("79", "417", "-61.5", "800")])
def test_ih_tau_fit_takes_no_text(bad):
    """The strings were accepted. Since #431 text is refused as text."""
    told = "^ih_tau_fit must be a number, got '79': text is not taken"
    with pytest.raises(TypeError, match=told):
        multi.membrane(-68.0, ih_tau_fit=bad)


@pytest.mark.parametrize("part", ["fast_share", "num", "string", "fit"])
def test_ih_two_gate_takes_numbers_only(part):
    """fast_share="0.5" was accepted."""
    gate = constants.IH_TWO_GATE_KHURANA_2011
    kw = {
        "fast_share": {"ih_two_gate": gate._replace(fast_share="0.5")},
        "num": {"ih_two_gate": gate._replace(fast=gate.fast._replace(num="1"))},
        "string": {"ih_two_gate": "0.5"},
        "fit": {"ih_two_gate": gate, "ih_tau_fit": ("79", 1.0, 1.0, 1.0)},
    }[part]
    with pytest.raises(ValueError, match="^ih_t(wo_gate|au_fit) must be"):
        multi.membrane(-68.0, **kw)


SEARCHES = {
    "coincident": lambda **kw: coincidence.coincident_threshold(Two(), **kw),
    "sine": lambda **kw: resonance.sine_threshold_current(Two(), 440.0, **kw),
}


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("bad", NOT_NUMBERS)
def test_searches_name_a_ceiling_that_is_not_a_number(
    no_simulation, search, bad
):
    """It was a TypeError without the name."""
    with pytest.raises(ValueError, match="^ceiling must be a number, got"):
        SEARCHES[search](ceiling=bad)


@pytest.mark.parametrize("name", ["guess", "rel_tol"])
@pytest.mark.parametrize("search", SEARCHES)
def test_searches_name_a_guess_or_tolerance_that_is_a_string(
    no_simulation, search, name
):
    with pytest.raises(ValueError, match=f"^{name} must be a number, got '4'"):
        SEARCHES[search](**{name: "4"})


@pytest.mark.parametrize("bad", ["1", [1.0]])  # None is its default
def test_calibrate_gna2_names_a_ceiling_that_is_not_a_number(
    no_simulation, bad
):
    with pytest.raises(ValueError, match="^ceiling must be a number, got"):
        coincidence._calibrate_gna2(
            30.0, models._Resolved("two", -68.0, 3, {}), ceiling=bad
        )


@pytest.mark.parametrize("name", ["stop", "stop_on_spike"])
def test_models_name_a_time_or_margin_that_is_a_string(no_solver, name):
    with pytest.raises(ValueError, match=f"^{name} must be a number, got '2'"):
        _run(two.two_cpt, "step", **{name: "2"})


@pytest.mark.parametrize("bad", NOT_NUMBERS)
def test_klt_lambda_must_be_a_number(bad):
    with pytest.raises(ValueError, match="^klt_lambda must be a number"):
        multi.with_dendrites(klt_lambda=bad)


def test_numpy_scalars_are_numbers():
    for number in (np.float64(-38.0), np.float32(-38.0), np.array(-38.0)):
        assert constants.h_reversal(number) == -38.0


ZERO_D = [np.array("4000"), np.array(None)]


@pytest.mark.parametrize("bad", ZERO_D)
@pytest.mark.parametrize("name", ["ceiling", "guess", "rel_tol"])
def test_searches_look_into_a_0_d_array(no_simulation, name, bad):
    told = f"^{name} must be a plain array of whole or real numbers, got arr"
    with pytest.raises(TypeError, match=told):
        coincidence.coincident_threshold(Two(), **{name: bad})


def test_fits_look_into_a_0_d_array():
    """np.array("0.5") was accepted as 0.5."""
    gate = constants.IH_TWO_GATE_KHURANA_2011
    with pytest.raises(ValueError, match="^ih_two_gate must be"):
        multi.membrane(
            -68.0, ih_two_gate=gate._replace(fast_share=np.array("0.5"))
        )
    fit = (np.array("79"), 417.0, -61.5, 800.0)
    with pytest.raises(TypeError, match="^ih_tau_fit must be a plain array"):
        multi.membrane(-68.0, ih_tau_fit=fit)
    number = gate._replace(fast_share=np.array(gate.fast_share))
    assert constants._floats((np.array(0.5), 1)) == (0.5, 1.0)
    multi.membrane(-68.0, ih_two_gate=number)


NUMBERS = [
    name
    for name in inspect.signature(multi.membrane).parameters
    if name not in ("morph", "rebalance_rest", "klt_to_leak", "kht_power")
    and name not in ("ih_tau_fit", "ih_two_gate", "ih_axon_curve")
]


@pytest.mark.parametrize("bad", ["2", np.array("2"), [1.0]])
@pytest.mark.parametrize("name", NUMBERS)
def test_membrane_names_every_setting_that_is_not_a_number(name, bad):
    kw = {"v0": -68.0, "morph": multi.with_dendrites(), name: bad}
    if name == "axon_rest":
        kw["rebalance_rest"] = True
    told = f"^{name} must be (a number|a plain array of whole or real numbers)"
    with pytest.raises(ValueError, match=told + ", got"):
        multi.membrane(**kw)
