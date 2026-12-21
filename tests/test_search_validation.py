"""The searches and measures name a value they could not use (#281).

As in test_input_validation.py the solver is patched to fail the test, so
each error also arrives before the first run.
"""

import math

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _dispatch,
    _solve,
    coincidence,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    synaptic,
    threshold,
)

INF, NAN = math.inf, math.nan
HALF = coincidence.Relative(0.5)  # its reference spike is a run of its own
ONE = {"n_trials": 1, "workers": 1}
CELLS = pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])


@pytest.fixture
def no_solver(monkeypatch):
    """Fails the test if a run gets past the checks."""

    def reached(*args, **kw):
        raise AssertionError("the solver was reached before the check")

    monkeypatch.setattr(_solve, "integrate", reached)
    coincidence._HEIGHTS.clear()


SEARCHES = [
    (coincidence.coincident_threshold, (NAN,), {}, "delay"),
    (coincidence.coincident_threshold, (), {"guess": INF}, "guess"),
    (coincidence.coincident_threshold, (), {"rel_tol": INF}, "rel_tol"),
    (coincidence.coincident_threshold, (), {"ceiling": NAN}, "ceiling"),
    (
        coincidence.coincident_threshold,
        (),
        {"criterion": INF},
        "criterion",
    ),
    (
        coincidence.coincident_threshold,
        (),
        {"epsg_tau": (0.1, INF)},
        "epsg_tau",
    ),
    (coincidence.coincidence_window, (INF,), {}, "margin"),
    (coincidence.coincidence_window, (0.03,), {"max_delay": -1.0}, "max_delay"),
    (coincidence.coincidence_window, (0.03,), {"max_delay": NAN}, "max_delay"),
    (coincidence.lowest_threshold, (), {"delay_tol": -1.0}, "delay_tol"),
    (coincidence.lowest_threshold, (), {"span": NAN}, "span"),
    (
        coincidence.lowest_threshold,
        (),
        {"criterion": HALF, "rel_tol": INF},
        "rel_tol",
    ),
    (coincidence.coincident_threshold, (), {"ceiling": -INF}, "ceiling"),
    (
        coincidence.coincident_threshold_curve,
        ([0.0, NAN],),
        {"workers": 1},
        "delays",
    ),
    (
        coincidence.prepulse_coincident_thresholds,
        (),
        {"pre_dts": (-1.0, NAN), "criterion": HALF, "workers": 1},
        "pre_dts",
    ),
    (
        coincidence.prepulse_coincident_thresholds,
        (),
        {"g_pre": NAN, "criterion": HALF, "workers": 1},
        "g_pre",
    ),
    (coincidence.bilateral_spike_probability, ([0.0, -INF],), ONE, "delays"),
    (
        coincidence.bilateral_spike_probability,
        ([0.0],),
        {"jitter": INF, **ONE},
        "jitter",
    ),
    (
        coincidence.fibre_window,
        ([-INF, 0.0],),
        {"repeats": 1, **ONE},
        "delays",
    ),
    (coincidence.itd_tuning, (), {"itds": [0.0, NAN], **ONE}, "delays"),
    (coincidence.itd_tuning, (), {"g": NAN, **ONE}, "g"),
    (
        coincidence.spike_probability,
        ([0.0], 60.0),
        {"events": synaptic.PairSource(start=-INF), **ONE},
        "event onsets",
    ),
    (
        coincidence.coincidence_window_edges,
        (0.1,),
        {
            "reference": (NAN, 50.0),
            "events": synaptic.PairSource(),
            "criterion": HALF,
        },
        r"reference\[0\]",
    ),
    (coincidence.coincidence_window, (0.1,), {"threshold0": 0.0}, "threshold0"),
    (coincidence.lowest_threshold, (), {"span": -0.5}, "span"),
    (
        coincidence.bilateral_spike_probability,
        ([0.0],),
        {"repeats": 0},
        "repeats",
    ),
    (coincidence.bilateral_spike_probability, ([0.0],), {"g": -1.0}, "g"),
    (coincidence.bilateral_spike_probability, ([0.0],), {"g_sd": -1.0}, "g_sd"),
    (coincidence.bilateral_spike_probability, ([0.0],), {"n": 1.5}, "n"),
    (
        coincidence.bilateral_spike_probability,
        ([0.0],),
        {"jitter": -1.0},
        "jitter",
    ),
    (coincidence.fibre_window, ([0.0, -0.1],), ONE, "delays"),
    (coincidence.fibre_window, ([],), ONE, "delays"),
    (coincidence.itd_tuning, (), {"itds": [0.1, 0.0], **ONE}, "itds"),
    (coincidence.itd_tuning, (), {"itds": [], **ONE}, "itds"),
    (coincidence.itd_tuning, (), {"n_trials": 0}, "n_trials"),
    (coincidence.spike_probability, ([0.0], 60.0), {"n_trials": 0}, "n_trials"),
    (
        coincidence.spike_probability,
        ([0.0], 60.0),
        {"n_trials": 2.5},
        "n_trials",
    ),
    (coincidence.spike_probability, ([0.0], 60.0), {"amp_cv": -0.1}, "amp_cv"),
    (coincidence.spike_probability, ([0.0], 60.0), {"jitter": -0.1}, "jitter"),
    (
        coincidence.spike_probability,
        ([0.0], 60.0),
        {"inh_jitter": -0.1, "dt_inh": 0.0},
        "inh_jitter",
    ),
    (resonance.spike_resonance_scan, (), {"freqs": (200.0, 100.0)}, "freqs"),
    (resonance.spike_resonance_scan, (), {"freqs": ()}, "freqs"),
    (resonance.subthreshold_resonance_scan, (), {"n_fine": -1}, "n_fine"),
    (resonance.soma_impedance, (200.0,), {"cycles": 1.5}, "cycles"),
    (resonance.soma_impedance, (200.0,), {"cycles": 0}, "cycles"),
    (measure.passive_response, (), {"n_grid": 1}, "n_grid"),
    (measure.train_resistance, (), {"rate": 0.0}, "rate"),
    (measure.train_resistance, (), {"n": 0}, "n"),
    (measure.train_resistance, (), {"probe_tau": (4.0, 2.0)}, "probe_tau"),
    (resonance.spike_resonance_scan, (), {"freqs": (100.0, NAN)}, "freqs"),
    (resonance.subthreshold_resonance_scan, (), {"n_fine": 4.5}, "n_fine"),
    (coincidence.spike_probability, ([0.0, NAN], 60.0), {}, "delays"),
    (coincidence.spike_probability, ([0.0], NAN), {}, "amplitude"),
    (coincidence.spike_probability, ([0.0], 60.0), {"amp_cv": NAN}, "amp_cv"),
    (coincidence.spike_probability, ([0.0], 60.0), {"jitter": NAN}, "jitter"),
    (somatic.rheobase_current, (), {"guess": INF}, "guess"),
    (somatic.rheobase_current, (), {"rel_tol": INF}, "rel_tol"),
    (somatic.rheobase_current, (), {"criterion": INF}, "criterion"),
    (somatic.step_fires, (NAN,), {}, "I"),
    (somatic.step_fires, (NAN,), {"criterion": HALF}, "I"),
    (somatic.step_response, (INF,), {"criterion": HALF}, "I"),
    (somatic.ap_amplitude, (NAN,), {"criterion": HALF}, "I"),
    (measure.passive_response, (), {"amp": NAN}, "I"),
    (measure.train_resistance, (), {"rate": NAN}, "rate"),
    (measure.train_resistance, (), {"amp": NAN}, "amp"),
    (measure.train_resistance, (), {"probe": NAN}, "probe"),
    (measure.train_resistance, (), {"probe_tau": (2.0, INF)}, "probe_tau"),
    (resonance.soma_impedance, (INF,), {}, "f"),
    (resonance.soma_impedance, (200.0,), {"amp": INF}, "amp"),
    (resonance.sine_threshold_current, (INF,), {}, "f"),
    (resonance.sine_threshold_current, (200.0,), {"ceiling": NAN}, "ceiling"),
    (resonance.epsg_train_threshold_conductance, (INF,), {}, "rate"),
    (
        resonance.epsg_train_threshold_conductance,
        (200.0,),
        {"dur": INF},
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
    want = rf"^{named} must be "
    with pytest.raises(ValueError, match=want):
        fn(cell, *args, **kw)


INHIBITED = [
    ({"dt_inh": NAN}, "dt_inh must be finite, got nan"),
    ({"inh": synaptic.Inhibition(g=INF)}, r"inh\.g must be finite, got inf"),
    ({"inh": synaptic.Inhibition(dt=-INF)}, r"inh\.dt must be finite"),
    ({"inh": synaptic.Inhibition(tau=(0.1, INF))}, r"inh\.tau must be finite"),
    ({"inh": synaptic.Inhibition(node=1.5)}, r"inh\.node must be a whole"),
    ({"dt_inh": 0.0, "input_node2": 1.5}, "input_node2 must be a whole"),
    ({"dt_inh": 0.0, "input_node": 1.5}, "input_node must be a whole"),
]


@pytest.mark.parametrize(("kw", "message"), INHIBITED)
@CELLS
def test_an_inhibition_is_checked_before_the_reference_spike(
    no_solver, cell, kw, message
):
    """A Relative criterion's spike was measured first."""
    kw = kw | {"criterion": HALF}
    with pytest.raises(ValueError, match=f"^{message}"):
        coincidence.coincidence_window(cell, 0.1, **kw)
    with pytest.raises(ValueError, match=f"^{message}"):
        coincidence.spike_probability(cell, [0.0], 60.0, **ONE, **kw)


BAD_EVENTS = [
    (synaptic.Event(5.0, g=NAN),),
    (synaptic.Event(-1.0),),
    (synaptic.Event(5.0, tau=(0.2, 0.1)),),
    synaptic.PairSource(inh=synaptic.Inhibition(g=INF)),
    synaptic.PairSource(pre=((-50.0, 10.0),)),
]


@pytest.mark.parametrize("events", BAD_EVENTS, ids=range(len(BAD_EVENTS)))
@CELLS
def test_events_are_checked_before_the_reference_spike(no_solver, cell, events):
    kw = {"events": events, "criterion": HALF}
    for call in (
        lambda: coincidence.coincident_threshold(cell, **kw),
        lambda: coincidence.coincident_threshold_curve(cell, [0.0], **kw),
        lambda: coincidence.lowest_threshold(cell, **kw),
        lambda: coincidence.coincidence_window(cell, 0.1, **kw),
        lambda: coincidence.coincidence_window_edges(cell, 0.1, **kw),
        lambda: somatic.step_fires(cell, 1.0, **kw),
        lambda: somatic.step_response(cell, 1.0, **kw),
        lambda: somatic.rheobase_current(cell, **kw),
    ):
        with pytest.raises(ValueError, match=r"^events\[0\]"):
            call()


def test_a_fixed_list_has_no_delay_to_vary(no_solver):
    events = (synaptic.Event(5.0),)
    with pytest.raises(ValueError, match="a fixed event tuple has no delay"):
        coincidence.coincident_threshold_curve(
            Two(), [0.0, 0.1], events=events, criterion=HALF, workers=1
        )


def test_what_a_search_refuses_a_probability_may_take():
    """Its onsets are clipped at 0 ms, and the somatic runs are longer."""
    early = synaptic.PairSource(inh=synaptic.Inhibition(dt=-50.0))
    p = coincidence.spike_probability(Two(), [0.0], 90.0, events=early, **ONE)
    assert p[0] == 1.0
    late = (synaptic.Event(90.0),)
    assert somatic.step_fires(Two(), 200.0, events=late)
    assert somatic.rheobase_current(Two(), guess=100.0, events=late) < 200.0


def test_a_source_of_the_callers_own_is_called_for_its_runs_only(no_solver):
    """It may count its calls, or draw."""
    calls = []

    def source(delay, amp):
        calls.append(delay)
        return (synaptic.Event(5.0, g=amp),)

    with pytest.raises(AssertionError, match="the solver was reached"):
        coincidence.coincident_threshold(Two(), events=source, criterion=HALF)
    assert not calls


def test_a_max_delay_of_zero_still_runs():
    width = coincidence.coincidence_window(Two(), 0.03, max_delay=0.0)[0]
    assert math.isnan(width)  # it still spikes there: documented


@pytest.mark.parametrize("name", ["factor", "max_I", "epsg_pair_dt"])
def test_halving_threshold_names_a_bad_argument(no_solver, name):
    args = {"factor": 10.0, "max_I": 100.0, name: NAN}
    with pytest.raises(ValueError, match=f"^{name} must be finite, got nan"):
        threshold.halving_threshold("EPSG", 1, 3, workers=1, **args)


@pytest.mark.parametrize("bad", [0.0, -1.0, -INF])
def test_a_windows_reference_threshold_is_positive(no_solver, bad):
    """As threshold0: a negative one gave nan edges."""
    source = synaptic.PairSource()
    for criterion in (coincidence.FACTOR, HALF):
        with pytest.raises(ValueError, match=r"^reference\[1\] must be > 0"):
            coincidence.coincidence_window_edges(
                Two(),
                0.1,
                events=source,
                reference=(0.0, bad),
                criterion=criterion,
            )
    for none in (INF, NAN):  # where nothing fires: nan edges, as before
        edges = coincidence.coincidence_window_edges(
            Two(), 0.1, events=source, reference=(NAN, none)
        )
        assert math.isnan(edges.lo) and math.isnan(edges.hi)


def test_train_and_sample_times_need_finite_numbers():
    with pytest.raises(ValueError, match="^rate must be finite"):
        resonance.epsg_train_events(NAN)
    with pytest.raises(ValueError, match="^f must be finite"):
        resonance.impedance_times(NAN)
    with pytest.raises(ValueError, match="^input_node must be a whole"):
        resonance.epsg_train_events(300.0, input_node=1.5)


def test_a_search_still_takes_an_infinite_ceiling():
    free = coincidence.coincident_threshold(Two(), ceiling=INF)
    assert free == coincidence.coincident_threshold(Two())


@pytest.mark.parametrize("mode", ["exact", "native"])
@pytest.mark.parametrize("three", [3.0, np.int64(3), np.array(3)], ids=repr)
def test_searches_take_any_whole_number(three, mode, monkeypatch):
    """The old names take the node itself, and a site that enters a key."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
    sites = {"stim": "EPSGbilateral", "input_node": 1, "input_node2": 3}
    for kw in ({}, {"criterion": HALF, **sites}):
        want, got = (
            coincidence.threshold.__wrapped__(
                "multi",
                0.0,
                node=n,
                rel_tol=1e-2,
                model_kw={"tol": 1e-3},
                **(kw | ({"input_node2": n} if kw else {})),
            )
            for n in (3, three)
        )
        assert got == want
    assert _dispatch.axon_column("multi", three) == 2


def test_threshold_curve_width_needs_finite_delays():
    curve = ([0.0, 0.1, 0.2], [80.0, 90.0, 120.0])
    with pytest.raises(ValueError, match="^delays must be finite, got nan"):
        coincidence.threshold_curve_width([0.0, NAN, 0.2], curve[1], 0.03)
    # no crossing below an infinite level: nan, as in test_fast.py
    assert math.isnan(coincidence.threshold_curve_width(*curve, INF))
    # an infinite threshold is one the search did not find (#277)
    assert math.isnan(
        coincidence.threshold_curve_width([0.0, 0.1], [80.0, INF], 0.03)
    )


def test_calibrated_gna2_needs_finite_numbers(no_solver):
    for kw in ({"delay": NAN}, {"bracket": (1.0, INF)}, {"ceiling": INF}):
        (name,) = kw
        with pytest.raises(ValueError, match=f"^{name} must be finite"):
            coincidence.calibrated_gna2(50.0, Two(), **kw)


def test_reading_a_run_needs_numbers():
    t, x = np.linspace(0.0, 1.0, 5), np.zeros((5, 45))
    with pytest.raises(ValueError, match="^t1 must be finite, got nan"):
        measure.soma_voltage(t, x, v0=0.0, t0=0.0, t1=NAN)
    for kw in ({"rise": NAN}, {"lead": NAN}, {"reference": 2.5}):
        (name,) = kw
        with pytest.raises(ValueError, match=f"^{name} must be "):
            initiation.spike_sites(t, x, **kw)


ODD_STIMS = ["step", "ramp", "sine", "Synaptic", "Events", "EPSG", "no such"]


@pytest.mark.parametrize("stim", ODD_STIMS)
@CELLS
def test_a_search_over_a_pair_of_epsgs_needs_one(no_solver, cell, stim):
    """ "step" found a current, and "EPSG" ended at its own onset ("multi")."""
    kw = {"stim": stim}
    for call in (
        lambda: coincidence.coincident_threshold(cell, **kw),
        lambda: coincidence.coincident_threshold_curve(cell, [0.0], **kw),
        lambda: coincidence.coincidence_window(cell, 0.1, **kw),
        lambda: coincidence.spike_height(cell, **kw),
        lambda: coincidence.spike_probability(cell, [0.0], 60.0, **ONE, **kw),
    ):
        with pytest.raises(ValueError, match='^stim must be "EPSGpair" or '):
            call()


@pytest.mark.parametrize("name", ["factor", "max_I", "zoom"])
@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_halving_threshold_needs_positive_numbers(no_solver, name, bad):
    args = {"factor": 10.0, "max_I": 100.0, name: bad}
    with pytest.raises(ValueError, match=f"^{name} must be > 0"):
        threshold.halving_threshold("EPSG", 1, 3, workers=1, **args)
    with pytest.raises(ValueError, match="^n_points must be >= 0"):
        threshold.halving_threshold("EPSG", -1, 3, 10.0, 100.0, workers=1)


def test_trains_and_sample_times_need_a_train():
    for fn, args, kw, message in (
        (resonance.epsg_train_events, (0.0,), {}, "rate must be > 0"),
        (
            resonance.epsg_train_events,
            (9.0,),
            {"dur": -1.0},
            "dur must be >= 0",
        ),
        (resonance.impedance_times, (-1.0,), {}, "f must be > 0"),
        (resonance.impedance_times, (9.0,), {"settle": -1.0}, "settle must be"),
        (resonance.impedance_times, (9.0,), {"cycles": 1.5}, "cycles must be"),
    ):
        with pytest.raises(ValueError, match=f"^{message}"):
            fn(*args, **kw)


BAD_CURVES = [
    ([0.2, 0.1, 0.0], [80.0, 90.0, 120.0], "{x} must be in increasing"),
    ([0.0, NAN, 1.0], [80.0, 90.0, 120.0], "{x} must be finite, got nan"),
    ([0.0, 0.1, INF], [80.0, 90.0, 120.0], "{x} must be finite, got inf"),
    ([], [], "{x} must be one-dimensional and not empty"),
    ([[0.0, 0.1]], [[80.0, 90.0]], "{x} must be one-dimensional"),
    ([0.0, 0.1], [80.0, 90.0, 120.0], "{y} must be one value for each"),
]


@pytest.mark.parametrize("mode", ["exact", "native"])
@pytest.mark.parametrize(("x", "y", "message"), BAD_CURVES)
def test_a_curve_rises_in_x_with_one_value_each(
    monkeypatch, x, y, message, mode
):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    want = "^" + message.format(x="delays", y="thresholds")
    with pytest.raises(ValueError, match=want):
        coincidence.threshold_curve_width(x, y, 0.1)
    with pytest.raises(ValueError, match="^" + message.format(x="x", y="p")):
        measure.tuning_summary(x, y)


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_reading_a_run_needs_a_run(monkeypatch, mode):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    t, x = np.linspace(0.0, 1.0, 5), np.zeros((5, 45))
    for times, state, message in (
        (t[::-1], x, "t must be in increasing order"),
        ([0.0, NAN, 0.5, 0.7, 1.0], x, "t must be finite, got nan"),
        ([], x[:0], "t must be one-dimensional and not empty"),
        (t, x[:4], "x must be a run's state, 5 times by"),
        (t, x[:, 0], "x must be a run's state"),
        (t, x[:, :0], "x must be a run's state"),
    ):
        with pytest.raises(ValueError, match=f"^{message}"):
            initiation.spike_sites(times, state)
        with pytest.raises(ValueError, match=f"^{message}"):
            measure.soma_voltage(times, state, v0=0.0, t0=0.0, t1=1.0)
    with pytest.raises(ValueError, match="at least 45 columns"):
        initiation.spike_sites(t, x[:, :44])
    for kw in ({"t1": -1.0}, {"dt": 0.0}, {"dt": -0.1}):
        (name,) = kw
        with pytest.raises(ValueError, match=f"^{name} must be "):
            measure.soma_voltage(
                t, x, **({"v0": 0.0, "t0": 0.0, "t1": 1.0} | kw)
            )


def test_what_keeps_a_meaning_still_runs():
    """Zero jitter, scales of 0, repeated times and an input never on."""
    still = {"jitter": 0.0, **ONE}
    p = coincidence.spike_probability(
        Two(), [0.1, -0.1], 90.0, amp_cv=0.0, **still
    )
    assert p.tolist() == [1.0, 1.0]  # in any order: nothing reads a width
    assert coincidence.spike_probability(Two(), [], 90.0, **still).shape == (0,)
    assert math.isnan(
        coincidence.coincidence_window(Two(), 0.1, threshold0=INF)[0]
    )
    off = {"soma_klt_scale": 0.0, "ais_klt_scale": 0.0}
    multi.membrane(-68.0, **off)
    t, x = np.array([0.0, 0.5, 0.5, 1.0]), np.zeros((4, 45))
    assert initiation.spike_sites(t, x) == []
    assert measure.soma_voltage(t, x, v0=0.0, t0=0.0, t1=1.0)[1].max() == 0.0
    assert threshold.halving_threshold("EPSG", 0, 3, 10.0, 9.0) == ([], [])
    assert len(resonance.epsg_train_events(300.0, dur=0.0)) == 1
