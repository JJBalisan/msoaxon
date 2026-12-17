"""Inputs no cell or search could use raise a clear ValueError (issue #72).

Each case used to return a silent wrong answer (a window at a negative
margin, NaN conductances), or fail deep inside numpy or scipy with a message
that did not name the argument. The model runs are patched to fail the test
if they are reached, so a passing test also shows that the error arrives
before any simulation.
"""

import math
import warnings

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _dispatch,
    _solve,
    coincidence,
    measure,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)

BAD = [0.0, -1.0, float("nan")]


@pytest.fixture
def no_simulation(monkeypatch):
    """Fails the test if anything reaches a model run or the solver."""

    def reached(*args, **kw):
        raise AssertionError("a model run happened before the check")

    for name in ("run_model", "response", "spikes"):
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
        coincidence.window("two", bad)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_window_with_events_rejects_a_margin_that_is_not_positive(
    no_simulation, bad
):
    with pytest.raises(ValueError, match=r"margin must be > 0"):
        coincidence.window("two", bad, dt_inh=-0.1)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_window_edges_rejects_a_margin_that_is_not_positive(no_simulation, bad):
    src = synaptic.PairSource()
    with pytest.raises(ValueError, match=r"margin must be > 0"):
        coincidence.window_edges("two", bad, events=src)


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_half_width_rejects_a_negative_margin(bad):
    with pytest.raises(ValueError, match=r"margin must be >= 0"):
        coincidence.half_width([0.0, 0.1, 0.2], [80.0, 90.0, 120.0], bad)


def test_half_width_still_takes_a_zero_margin():
    assert coincidence.half_width([0.0, 0.1], [80.0, 90.0], 0.0) == 0.0


@pytest.mark.parametrize("bad", BAD)
def test_resolve_criterion_rejects_a_float_that_is_not_positive(bad):
    with pytest.raises(ValueError, match=r"criterion must be > 0"):
        coincidence.resolve_criterion(bad, "two")


@pytest.mark.parametrize("bad", BAD)
def test_threshold_rejects_a_float_criterion_that_is_not_positive(
    no_simulation, bad
):
    with pytest.raises(ValueError, match=r"criterion must be > 0"):
        coincidence.threshold("two", 0.0, criterion=bad)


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


MODES = ["exact", "fast", "native"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_an_infinite_t_end(no_simulation, model, mode):
    """Native allocated until memory ran out, exact never returned (#278)."""
    with pytest.raises(ValueError, match=r"^t_end must be finite, got inf$"):
        model(*EPSG, math.inf, -68.0, 1, mode=mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bad", [*BAD, math.inf])
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_models_reject_a_tol_that_is_not_positive_and_finite(
    no_simulation, model, bad, mode
):
    """A negative tol gave wrong numbers in native mode (#278)."""
    want = r"^tol must be (> 0|finite), got "
    with pytest.raises(ValueError, match=want):
        model(*EPSG, 20.0, -68.0, 1, tol=bad, mode=mode)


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
# RuntimeWarnings from two._rhs; none names the argument.

INF = [float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", BAD)
def test_two_cpt_rejects_a_tau_est_that_is_not_positive(no_simulation, bad):
    with pytest.raises(ValueError, match=r"tau_est must be > 0"):
        two.two_cpt(*EPSG, 6.0, -68.0, 1, mode="exact", tau_est=bad)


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
        two.two_cpt(*EPSG, 6.0, kw.pop("v0"), 1, mode="exact", **kw)


@pytest.mark.parametrize(
    "kw",
    [{"tau_est": 0.0}, {"tau_est": float("nan")}, {"gNa2": float("inf")}],
    ids=["tau_est=0", "tau_est=nan", "gNa2=inf"],
)
def test_two_cpt_names_the_argument_before_any_arithmetic(no_simulation, kw):
    # issue #170's three cases: the ValueError, and no RuntimeWarning (a
    # divide by zero or an invalid value in two._rhs) ahead of it
    name = next(iter(kw))
    with (
        warnings.catch_warnings(),
        pytest.raises(ValueError, match=rf"^{name} must be"),
    ):
        warnings.simplefilter("error")
        args = ("EPSG", 5, 10, 1.0, 3, "active-full", 6, -68.0, 1)
        two.two_cpt(*args, mode="exact", **kw)


def test_two_cpt_still_takes_goldwyns_calibration(no_simulation):
    # the checks accept every calibration in use: no_simulation fails the
    # test at the solver, so this gets exactly that far
    kw = dict(two.GOLDWYN_2019)
    with pytest.raises(AssertionError, match="a model run happened"):
        two.two_cpt(*EPSG, 6.0, kw.pop("v0"), 1, mode="exact", **kw)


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
    """threshold.binary_search passes 0 and -1 only: same bits as before."""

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
CELLS = pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
MODELS = pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])


def _run(model, stim="step", mode=None, **change):
    """One 10 ms run of a model with some arguments changed."""
    args = {"start": 2.0, "stop": 8.0, "I": 50.0, "node": 3, "t_end": 10.0}
    args |= {"v0": -68.0, "input_node": 1, "model_type": "active-full"}
    return model(stim, **(args | change), mode=mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start": NAN}, "start must be finite, got nan"),
        ({"start": -math.inf}, "start must be finite, got -inf"),
        ({"stop": NAN}, "stop must not be nan"),
        ({"I": NAN}, "I must be finite, got nan"),
        ({"I": math.inf}, "I must be finite, got inf"),
        ({"v0": NAN}, "v0 must be finite, got nan"),
        ({"stop_on_spike": NAN}, "stop_on_spike must not be nan"),
        ({"node": 2.5}, "node must be a whole number, got 2.5"),
        ({"input_node": 1.5}, "input_node must be a whole number, got 1.5"),
    ],
)
@MODELS
def test_models_name_a_bad_argument(no_solver, model, change, message, mode):
    for stim in ("step", "EPSGpair"):
        with pytest.raises(ValueError, match=f"^{message}"):
            _run(model, stim, mode, **change)


@MODELS
def test_a_ramp_needs_a_finite_stop(no_solver, model):
    for stim in ("ramp", "ramp2"):
        with pytest.raises(ValueError, match="^stop must be finite, got inf"):
            _run(model, stim, stop=math.inf)


@pytest.mark.parametrize(
    ("stim", "field"),
    [
        ("sine", "f"),
        ("Synaptic", "t_end"),
        ("Synaptic", "freq"),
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


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (synaptic.Event(5.0, node=1.5), r"node must be a whole number"),
        (synaptic.Event(5.0, tau=(0.1, math.inf)), r"tau must be finite"),
    ],
)
@MODELS
def test_events_are_checked(no_solver, model, event, message):
    syn = synaptic.SynParams(events=(event,))
    with pytest.raises(ValueError, match=rf"^events\[0\]\.{message}"):
        _run(model, "Events", syn=syn)


def test_what_a_stimulus_ignores_is_not_checked():
    """SynParams asks only for the fields in use; Events has its own times."""
    syn = synaptic.SynParams(f=NAN, gE=NAN, events=(synaptic.Event(2.0),))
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


def test_searches_and_builders_still_take_infinity():
    cell = Two()
    free = coincidence.coincident_threshold(cell, ceiling=math.inf)
    assert free == coincidence.coincident_threshold(cell)
    flat = multi.with_dendrites(klt_lambda=math.inf).g_klt[-5:]
    assert np.ptp(flat) == 0.0


SEARCHES = [
    (coincidence.coincident_threshold, (NAN,), {}, "delay"),
    (coincidence.coincident_threshold, (), {"guess": math.inf}, "guess"),
    (coincidence.coincident_threshold, (), {"rel_tol": math.inf}, "rel_tol"),
    (coincidence.coincident_threshold, (), {"ceiling": NAN}, "ceiling"),
    (
        coincidence.coincident_threshold,
        (),
        {"criterion": math.inf},
        "criterion",
    ),
    (
        coincidence.coincident_threshold,
        (),
        {"epsg_tau": (0.1, math.inf)},
        "epsg_tau",
    ),
    (coincidence.coincidence_window, (math.inf,), {}, "margin"),
    (coincidence.coincidence_window, (0.03,), {"max_delay": -1.0}, "max_delay"),
    (coincidence.coincidence_window, (0.03,), {"max_delay": NAN}, "max_delay"),
    (coincidence.lowest_threshold, (), {"delay_tol": -1.0}, "delay_tol"),
    (coincidence.lowest_threshold, (), {"span": NAN}, "span"),
    (coincidence.spike_probability, ([0.0, NAN], 60.0), {}, "delays"),
    (coincidence.spike_probability, ([0.0], NAN), {}, "amplitude"),
    (coincidence.spike_probability, ([0.0], 60.0), {"amp_cv": NAN}, "amp_cv"),
    (coincidence.spike_probability, ([0.0], 60.0), {"jitter": NAN}, "jitter"),
    (somatic.rheobase_current, (), {"guess": math.inf}, "guess"),
    (somatic.rheobase_current, (), {"rel_tol": math.inf}, "rel_tol"),
    (somatic.rheobase_current, (), {"criterion": math.inf}, "criterion"),
    (somatic.step_fires, (NAN,), {}, "I"),
    (measure.passive_response, (), {"amp": NAN}, "I"),
    (measure.train_resistance, (), {"rate": NAN}, "rate"),
    (resonance.soma_impedance, (math.inf,), {}, "f"),
    (resonance.soma_impedance, (200.0,), {"amp": math.inf}, "amp"),
    (resonance.sine_threshold_current, (math.inf,), {}, "f"),
    (resonance.sine_threshold_current, (200.0,), {"ceiling": NAN}, "ceiling"),
    (resonance.epsg_train_threshold_conductance, (math.inf,), {}, "rate"),
    (
        resonance.epsg_train_threshold_conductance,
        (200.0,),
        {"dur": math.inf},
        "dur",
    ),
]


@pytest.mark.parametrize("mode", ["exact", "native"])
@pytest.mark.parametrize(
    ("fn", "args", "kw", "named"),
    SEARCHES,
    ids=[f"{f.__name__}-{name}" for f, _, _, name in SEARCHES],
)
@CELLS
def test_searches_and_measures_name_a_bad_argument(
    no_solver, monkeypatch, cell, fn, args, kw, named, mode
):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    want = rf"^{named} (must (be|not be) |needs )"
    with pytest.raises(ValueError, match=want):
        fn(cell, *args, **kw)


def test_a_max_delay_of_zero_still_runs():
    width = coincidence.coincidence_window(Two(), 0.03, max_delay=0.0)[0]
    assert math.isnan(width)  # it still spikes there: documented


@pytest.mark.parametrize("name", ["factor", "max_I", "epsg_pair_dt"])
def test_halving_threshold_names_a_bad_argument(no_simulation, name):
    args = {"factor": 10.0, "max_I": 100.0, name: NAN}
    with pytest.raises(ValueError, match=f"^{name} must be finite, got nan"):
        threshold.halving_threshold("EPSG", 1, 3, workers=1, **args)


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
        ("dendrite_ra", NAN),
        ("dendrite_ra", math.inf),
    ],
)
def test_with_dendrites_names_a_bad_argument(name, bad):
    with pytest.raises(ValueError, match=f"^{name} must (be|not be) "):
        multi.with_dendrites(**{name: bad})


def test_train_and_sample_times_need_finite_numbers():
    with pytest.raises(ValueError, match="^rate must be finite"):
        resonance.epsg_train_events(NAN)
    with pytest.raises(ValueError, match="^f must be finite"):
        resonance.impedance_times(NAN)
