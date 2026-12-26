"""PRs 5-9 of the #28 port: a whole run is one Rust call (P1, P6).

_solve.integrate hands every segment after the quiet prefix to
_fast.Native.run_segments, the Rust loop (integrate.rs, run_segments). It
agrees to the bit, for every golden case and every stop, with a loop over
Native.segment written here (python_loop).
"""

import functools
import itertools

import numpy as np
import pytest
import test_golden

import msoaxon
from msoaxon import (
    Multi,
    _bisect,
    _common,
    _dispatch,
    _fast,
    _solve,
    coincidence,
    models,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)

SPIKE = {"stop_on_spike": 20.0}
SETTLED = {"stop_on_spike": 20.0, "stop_when_settled": True}
# (model, EPSG pair amplitude [nS], stop): a spike stop, and the settled
# stop after a spike and with none
STOPS = [
    (model, amp, stop)
    for model in (multi.mso_axon, two.two_cpt)
    for amp, stop in ((100, SPIKE), (100, SETTLED), (30, SETTLED))
]


@pytest.fixture
def calls(monkeypatch):
    """The edges of every run_segments call, made through a spy."""
    seen = []
    real = _fast.Native.run_segments

    def spy(self, edges, *args):
        seen.append(list(edges))
        return real(self, edges, *args)

    monkeypatch.setattr(_fast.Native, "run_segments", spy)
    return seen


def python_loop(monkeypatch, run):
    """run() with this loop over Native.segment for Rust's over the segments."""

    def loop(self, edges, y, rtol, atol, max_step, events=None):
        ts, ys, stopped = [], [], False
        for a, b in itertools.pairwise(edges):
            t, x, stopped = self.segment(a, b, y, rtol, atol, max_step, events)
            skip = 1 if ts else 0  # a later segment's start is there already
            ts.append(t[skip:])
            ys.append(x[:, skip:])
            y = x[:, -1]
            if stopped:
                break
        return np.concatenate(ts), np.concatenate(ys, axis=1).T, stopped

    with monkeypatch.context() as m:
        m.setattr(_fast.Native, "run_segments", loop)
        return run()


def assert_same(got, want):
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)


@pytest.mark.parametrize("name", sorted(test_golden.CASES))
def test_a_golden_run_is_one_rust_call_equal_to_the_python_loop(
    name, calls, monkeypatch
):
    model, kw, _ = test_golden.CASES[name]

    def run():
        return test_golden._run(model, **kw)

    got = run()
    assert len(calls) == 1
    assert_same(got, python_loop(monkeypatch, run))


@pytest.mark.parametrize(("model", "amp", "stop"), STOPS)
def test_a_stopped_run_equals_the_python_loop(
    model, amp, stop, calls, monkeypatch
):
    def run():
        args = ("EPSGpair", 5, 5.1, amp, 3, "active-full", 20, -68.0, 1)
        return model(*args, **stop)

    t, x = run()
    assert len(calls) == 1 and t[-1] < 20  # stopped, in one call
    assert_same((t, x), python_loop(monkeypatch, run))


def test_the_quiet_prefix_is_not_solved_again(calls):
    # the first segment is the cached stimulus-free solution; the run starts
    # at its end
    multi.mso_axon("EPSGpair", 5, 5.1, 30, 3, "active-full", 8, -68.0, 1)
    assert calls[0][0] > 0.0 and calls[0][-1] == 8


def test_run_segments_needs_two_edges():
    mem = multi.membrane(-68.0)
    s = _common.stimulus("EPSGpair", 5.0, 5.1, 30.0, 8.0, synaptic.SynParams())
    rhs = _fast._build("EPSGpair", s, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    with pytest.raises(ValueError, match="need two edges or more, got 1"):
        _fast.Native(rhs).run_segments([0.0], y0, 1e-8, 1e-8, 0.8)


@pytest.mark.parametrize("col", [45, 46, 10**6])
def test_an_event_on_a_column_that_is_no_voltage_is_an_error(col):
    """The settled check read past the voltages, a Rust panic (#279)."""
    mem = multi.membrane(-68.0)
    s = _common.stimulus("EPSGpair", 5.0, 5.1, 30.0, 8.0, synaptic.SynParams())
    rhs = _fast._build("EPSGpair", s, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    settled = _solve.settled_event(0.0, col, 1e9)
    for event in (settled, _solve.spike_event(col, 10.0)):
        with pytest.raises(
            ValueError, match=rf"axon_col={col} is not in 0..45"
        ):
            _fast.Native(rhs).run_segments(
                [0.0, 8.0], y0, 1e-8, 1e-8, 0.8, event
            )


def test_the_native_quiet_cache_is_rusts_and_changes_no_bit(monkeypatch):
    args = ("EPSGpair", 5, 5.1, 30, 3, "active-full", 8, -68.0, 1)
    _solve.clear_quiet_cache()
    first = multi.mso_axon(*args)
    again = multi.mso_axon(*args[:3], 40, *args[4:])  # same prefix: a hit
    assert _fast._ext.quiet_cache_len() == 1
    multi.mso_axon(*args[:7], -60.0, *args[8:])  # another rest: a miss
    assert _fast._ext.quiet_cache_len() == 2

    def solved(self, key, b, y0, rtol, atol, max_step):  # noqa: ARG001
        return self.segment(0.0, b, y0, rtol, atol, max_step)[:2]

    with monkeypatch.context() as m:  # the prefix solved again every time
        m.setattr(_fast.Native, "quiet_prefix", solved)
        _solve.clear_quiet_cache()
        assert_same(first, multi.mso_axon(*args))
        assert_same(again, multi.mso_axon(*args[:3], 40, *args[4:]))
        assert _solve.quiet_cache_len() == 0
    _solve.clear_quiet_cache()
    assert _solve.quiet_cache_len() == 0


@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
@pytest.mark.parametrize("amp", [100, 30])
@pytest.mark.parametrize("stop", [SPIKE, SETTLED])
def test_the_rust_decision_is_pythons_to_the_bit(model, amp, stop):
    # PR 7 (P5 for the stop test): Rust reads the run as spike_decision does
    args = ("EPSGpair", 5, 5.1, amp, 3, "active-full", 20, -68.0, 1)
    col = 2 if model is multi.mso_axon else 1

    def run(**kw):
        return model(*args, **stop, **kw)

    got = run(_decide=True)
    assert type(got) is _solve.Decision
    t, x = run()  # the Python reading of the same run
    assert _solve.spike_decision(t, x, col, 20.0, 20) == got
    assert got.spiked == (amp == 100)


def test_the_decision_counts_the_quiet_prefixs_peak():
    # near threshold at -58 mV the prefix's axon - soma (about 5 mV) is
    # above everything after it, so the peak is the prefix's
    args = ("EPSGpair", 5, 5.1, 1.0, 3, "active-full", 20, -58.0, 1)
    got = multi.mso_axon(*args, **SETTLED, _decide=True)
    t, x = multi.mso_axon(*args, **SETTLED)
    prefix = t <= 5.0
    margin = x[:, 2] - x[:, 0]
    assert margin[prefix].max() > margin[~prefix].max()
    assert got.peak == margin.max()


def test_a_decision_needs_a_spike_stop():
    with pytest.raises(ValueError, match="needs a spike_event"):
        multi.mso_axon(
            "EPSGpair", 5, 5.1, 30, 3, "active-full", 8, -68.0, 1, _decide=True
        )


# (model, delay [ms], threshold keywords): a pair into each model, and a
# bilateral pair
THRESHOLDS = [
    ("multi", 0.3, {}),
    ("two", 0.2, {}),
    ("two", 0.0, {"node": 5}),
    (
        "multi",
        0.1,
        {"stim": "EPSGbilateral", "input_node": 2, "input_node2": 5},
    ),
]


def resolved(model, kw):
    """The cell the old keywords node, v0 and model_kw name, and the rest."""
    kw = dict(kw)
    v0, node = kw.pop("v0", -68.0), kw.pop("node", 3)
    return models._Resolved(model, v0, node, kw.pop("model_kw", {})), kw


@pytest.mark.parametrize(("model", "delay", "kw"), THRESHOLDS)
def test_the_rust_search_is_pythons_to_the_bit(model, delay, kw, monkeypatch):
    # PR 9 (P2, P3c): coincident_threshold's runs, all in one Rust call
    cell, kw = resolved(model, kw)
    made = []
    real = _dispatch.search

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    def no_decision(*args):
        raise AssertionError("a probe crossed the binding")

    with monkeypatch.context() as m:
        m.setattr(_dispatch, "search", spy)
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got = coincidence._threshold(cell, delay, **kw)
    assert len(made) == 1 and callable(made[0])
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        assert coincidence._threshold(cell, delay, **kw) == got
    assert 1.0 < got < 2000.0


WINDOWS = [
    ("multi", 0.2, {}),
    ("two", 0.5, {"node": 5}),
    (
        "multi",
        0.1,
        {"stim": "EPSGbilateral", "input_node": 2, "input_node2": 5},
    ),
    ("two", 0.2, {"max_delay": 0.0}),  # spikes at max_delay: nan
]


@pytest.mark.parametrize(("model", "margin", "kw"), WINDOWS)
def test_the_rust_delay_search_is_pythons_to_the_bit(
    model, margin, kw, monkeypatch
):
    # PR 10 (P3d): coincidence_window's delay runs, all in one Rust call
    cell, kw = resolved(model, kw)
    th0 = coincidence._threshold(
        cell,
        0.0,
        **{k: v for k, v in kw.items() if k != "max_delay"},
    )
    delays = []
    real = _fast.NativeSearch.delay

    def spy(self, *args):
        delays.append(real(self, *args))
        return delays[-1]

    decided = []
    decide = _fast.Native.decide_segments

    def counted(*args, **kwargs):
        decided.append(args)
        return decide(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_fast.NativeSearch, "delay", spy)
        m.setattr(_fast.Native, "decide_segments", counted)
        got = coincidence._window(cell, margin, threshold=th0, **kw)
    # two different sites: the other edge with the other site first (B1)
    two_sites = kw.get("input_node2") not in (None, kw.get("input_node"))
    assert len(delays) == (2 if two_sites else 1)
    # the given threshold0's one run at delay 0 (B7); no probe crosses the
    # binding
    assert len(decided) == 1
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        want = coincidence._window(cell, margin, threshold=th0, **kw)
    np.testing.assert_array_equal(got, want)  # nan == nan here
    assert np.isnan(got[0]) == (kw.get("max_delay") == 0.0)


def test_the_rust_delay_search_counts_the_quiet_prefixs_peak(monkeypatch):
    # Planted fault R09: the peak of each delay probe folds in the peak of
    # the quiet prefix, as Python's runs do ("the prefix's rows count towards
    # the peak too"). The search takes the peak at max_delay as its first
    # point. This cell starts away from its rest: axon - soma falls from
    # 5 mV during the prefix, above anything the runs after it reach, so a
    # probe that drops the prefix's peak moves the window in its 5th digit.
    # off rest on purpose, which NotAtRestWarning says (deep review B2).
    # Its far axon fires at the start, so a search refuses it since #430:
    # that check is taken out here, as the test is about the node's peaks
    monkeypatch.setattr(_solve, "start_up_spike", lambda *_: None)
    with pytest.warns(msoaxon.NotAtRestWarning):
        off = Multi(-58.0, membrane={"soma_na_vhalf": -62.5})
        cell = models._resolve(off)
    th0 = coincidence._threshold(cell, 0.0)
    prefix_peaks = []
    real = _fast.NativeSearch.delay

    def spy(self, *args):
        prefix_peaks.append(self._prefix_peak)
        return real(self, *args)

    decided = []
    decide = _fast.Native.decide_segments

    def counted(*args, **kwargs):
        decided.append(args)
        return decide(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_fast.NativeSearch, "delay", spy)
        m.setattr(_fast.Native, "decide_segments", counted)
        got = coincidence._window(cell, 0.03, threshold=th0)
    assert len(prefix_peaks) == 1 and prefix_peaks[0] > 5.0  # mV
    # the given threshold0's one run at delay 0 (B7); no probe crosses
    assert len(decided) == 1
    with monkeypatch.context() as m:  # every probe from Python
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        want = coincidence._window(cell, 0.03, threshold=th0)
    np.testing.assert_array_equal(got, want)


# (model, threshold keywords, amp_cv, jitter, seed): pairs into each model at
# other nodes, a bilateral pair, trials without noise, and off rest
TRIALS = [
    ("multi", {}, 0.03, 0.015, 0),
    ("two", {}, 0.03, 0.015, 1),
    ("two", {"node": 5}, 0.0, 0.0, 0),
    ("multi", {"input_node": 2}, 0.0, 0.0, 3),
    ("two", {"v0": -60.0}, 0.03, 0.015, 4),
    ("multi", THRESHOLDS[-1][-1], 0.05, 0.02, 2),
]


def _trial_hits(fn, monkeypatch):
    """fn() with every trial's yes/no, chunk by chunk, recorded."""
    hits, real = [], coincidence._trial_chunk

    def spy(args):
        hits.extend(real(args))
        return hits[len(hits) - len(args[1]) :]

    monkeypatch.setattr(coincidence, "_trial_chunk", spy)
    return fn(), hits


@pytest.mark.parametrize(("model", "kw", "cv", "jitter", "seed"), TRIALS)
def test_the_rust_pair_trials_are_pythons_to_the_bit(
    model, kw, cv, jitter, seed, monkeypatch
):
    # PR 14c: spike_probability's pair trials, a chunk per Rust call
    cell, kw = resolved(model, kw)
    th0 = coincidence._threshold(cell, 0.0, rel_tol=1e-3, **kw)
    delays = [-0.1, 0.0, 0.05, 0.2]
    kw = {"seed": seed, "workers": 1, **kw}

    def trials():
        return coincidence._probability_trials(
            cell,
            delays,
            th0,
            6,
            cv,
            jitter,
            **kw,
        )

    def no_decision(*args):
        raise AssertionError("a trial crossed the binding")

    with monkeypatch.context() as m:
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got, hits = _trial_hits(trials, m)
    with monkeypatch.context() as m:  # every trial from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        want, want_hits = _trial_hits(trials, m)
    assert len(hits) == 24 and hits == want_hits
    np.testing.assert_array_equal(got, want)
    assert 0 < sum(hits) < 24


# KLT at 30%: the voltages still fall below -50 mV when a late input is over
# (an "active-sodium" cell lingers above it, and no longer stops: #293)
WEAK_KLT = multi.membrane(
    -60.0, soma_klt_scale=0.3, ais_klt_scale=0.3, rebalance_rest=True
)


@pytest.mark.parametrize("settled", [True, False])
@pytest.mark.parametrize(
    ("model", "v0", "tau", "kw"),
    [
        ("multi", -68.0, synaptic.EPSG_TAU, {}),
        ("two", -68.0, synaptic.EPSG_TAU, {}),
        ("multi", -60.0, (0.2, 0.76), {"mem": WEAK_KLT}),
        ("two", -55.0, (0.2, 0.76), {"gNa2": 300.0}),
    ],
)
def test_a_trial_chunk_is_each_trials_run(
    settled, model, v0, tau, kw, monkeypatch
):
    # hand-picked (amp, t1, t2): either order, coincident, an onset at 0
    # (no quiet prefix), one after the window, a threshold to 1e-9 (a knife
    # edge), and, with tau (0.2, 0.76), runs that stop settled before T_END
    # though the chunk's first run (at START) has no settled stop
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", settled)
    th = functools.partial(
        coincidence._threshold, models._Resolved(model, v0, 3, kw), epsg_tau=tau
    )
    th0, edge = th(0.0, rel_tol=1e-3), th(0.25, rel_tol=1e-9)
    trials = [
        (1.05 * th0, 5.0, 5.0),
        (1.05 * th0, 5.3, 5.01),
        (1.05 * th0, 5.01, 5.3),
        (1.2 * th0, 0.0, 0.1),
        (0.98 * th0, 4.98, 5.0),
        (1.05 * th0, 6.0, 7.5),
        (3.0 * th0, 7.5, 6.0),
        (edge, 5.0, 5.25),
        (0.9 * th0, 2.0, 2.1),
        (0.5 * th0, 1.2, 1.0),
    ]
    run = (3, v0, tau, ("EPSGpair", 1, None), kw, 10.0)
    search = coincidence._respond(model, 1.0, 0.0, *run[:-1], search=True)
    got = search.pair_trials(tau, trials, settled)
    want = [
        _dispatch._run(
            models._Resolved(model, v0, 3, kw), "EPSGpair", min(t1, t2),
            max(t1, t2), amp, coincidence.T_END,
            syn=synaptic.SynParams(t_end=coincidence.T_END, epsg_tau=tau),
            stop_on_spike=10.0, stop_when_settled=settled, _decide=True,
        )[::2]  # (spiked, t_last)
        for amp, t1, t2 in trials
    ]  # fmt: skip
    assert got == want and 0 < sum(s for s, _ in got) < len(got)
    assert any(t < coincidence.T_END for s, t in got if not s) == settled
    assert coincidence._trial_chunk((model, trials, *run)) == [
        coincidence._trial((model, *t, *run)) for t in trials
    ]
    search.quiet = None
    with pytest.raises(ValueError, match="needs a run with a quiet prefix"):
        search.pair_trials(tau, trials, settled)


@pytest.mark.parametrize("stim", ["step", "ramp", "sine", "EPSGpair"])
def test_the_rust_halving_is_pythons_to_the_bit(stim, monkeypatch):
    # PR 14 (P4): BinarySearch.m's search, all in one Rust call per point
    args = (stim, 2, 3, 10.0, 15000.0 if stim != "EPSGpair" else 150.0)
    kw = {"workers": 1, "rounded": False}
    halvings = []
    real = _fast.NativeSearch.halving

    def spy(self, *a):
        halvings.append(real(self, *a))
        return halvings[-1]

    def no_decision(*a):
        raise AssertionError("a probe crossed the binding")

    with monkeypatch.context() as m:
        m.setattr(_fast.NativeSearch, "halving", spy)
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got = threshold.halving_threshold(*args, **kw)
    assert len(halvings) == 4  # two points, two models
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *a, **k: None)
        assert threshold.halving_threshold(*args, **kw) == got


def test_a_halving_that_would_test_nothing_is_refused(monkeypatch):
    # zoom >= max_amp: the loop would never run and give 0 as the threshold
    # (deep review B4); refused before any run
    monkeypatch.setattr(_dispatch, "search", None)  # calling it would fail
    for zoom in (5.0, 6.0):
        with pytest.raises(ValueError, match="zoom must be below max_amp"):
            threshold.halving_threshold(
                "step", 1, 3, 10.0, 5.0, zoom, workers=1
            )


def test_matlab_round_is_pythons_in_rust():
    # PR 14: the port of spiking.matlab_round, to the bit
    rng = np.random.default_rng(14)
    xs = [*rng.uniform(-1e4, 1e4, 2000), *(np.arange(-50, 50) + 0.5)]
    for x in xs:
        for digits in (-2, -1, 0, 1, 2):
            want = spiking.matlab_round(float(x), digits)
            assert _fast._ext.matlab_round(float(x), digits) == want


RHEOBASES = [
    ("multi", {}),
    ("two", {"node": 5}),
    ("multi", {"mem": "dtx"}),  # all or none: bisection's runs
    ("two", {"guess": 100.0}),  # the search steps up
]


@pytest.mark.parametrize(("model", "kw"), RHEOBASES)
def test_the_rust_rheobase_is_pythons_to_the_bit(model, kw, monkeypatch):
    # PR 11 (P3a, P3b): somatic.rheobase_current's runs, all in one Rust call
    if kw.get("mem") == "dtx":
        dtx = {"soma_klt_scale": 0, "ais_klt_scale": 0, "rebalance_rest": True}
        kw = {"mem": multi.membrane(-68.0, **dtx)}
    kw = dict(kw)
    node, guess = kw.pop("node", 3), kw.pop("guess", 2000.0)
    given = models._Resolved(model, -68.0, node, kw)
    searches = []
    real = _fast.NativeSearch.__call__

    def spy(self, *args, **kwargs):
        searches.append(real(self, *args, **kwargs))
        return searches[-1]

    def no_decision(*args):
        raise AssertionError("a probe crossed the binding")

    with monkeypatch.context() as m:
        m.setattr(_fast.NativeSearch, "__call__", spy)
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got = somatic.rheobase_current(given, rel_tol=1e-3, guess=guess)
    assert len(searches) == 1
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        assert somatic.rheobase_current(given, rel_tol=1e-3, guess=guess) == got
    assert 10.0 < got < 1e5


SEARCH = (
    models._Resolved("multi", -68.0, 3, {}),
    "EPSGpair",
    5.0,
    5.3,
    50.0,
    20.0,
)


def test_a_search_runs_in_rust():
    assert callable(_dispatch.search(*SEARCH, factor=20.0))


def test_a_search_needs_an_amplitude():
    mem = multi.membrane(-68.0)
    s = _common.stimulus("none", 5.0, 5.1, 30.0, 8.0, synaptic.SynParams())
    rhs = _fast._build("none", s, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    spike = _solve.spike_event(2, 20.0)
    search = _fast.Native(rhs).search(
        [0.0, 8.0], y0, 1e-8, 1e-8, 0.8, spike, -np.inf
    )
    with pytest.raises(ValueError, match="no amplitude"):
        search(50.0, 2e3, 1e-4)


def test_a_rust_search_that_fires_without_input_names_the_call(monkeypatch):
    def fires(guess, ceiling, rel_tol):
        raise _bisect.FiresWithoutInputError("fires with no input")

    monkeypatch.setattr(_dispatch, "search", lambda *args, **kwargs: fires)
    with pytest.raises(_bisect.FiresWithoutInputError, match="threshold\\("):
        coincidence._threshold(models._Resolved("two", -68.0, 3, {}), 0.0)


RESONANCE = [
    ("sine_threshold_current", "two", 300.0, {}),
    ("sine_threshold_current", "multi", 600.0, {"dur": 20.0}),
    ("epsg_train_threshold_conductance", "two", 400.0, {}),
    ("epsg_train_threshold_conductance", "multi", 250.0, {"dur": 20.0}),
    ("epsg_train_threshold_conductance", "two", 800.0, {"guess": 1.0}),
]  # the last steps up


@pytest.mark.parametrize(("fn", "model", "f", "kw"), RESONANCE)
def test_the_rust_resonance_thresholds_are_pythons_to_the_bit(
    fn, model, f, kw, monkeypatch
):
    # PR 14b: a sine or EPSG train threshold's runs, in one Rust call
    searches = []
    real = _fast.NativeSearch.__call__

    def spy(self, *args, **kwargs):
        searches.append(real(self, *args, **kwargs))
        return searches[-1]

    def no_decision(*args):
        raise AssertionError("a probe crossed the binding")

    threshold = getattr(resonance, fn)
    cell = models.Multi() if model == "multi" else models.Two()
    with monkeypatch.context() as m:
        m.setattr(_fast.NativeSearch, "__call__", spy)
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got = threshold(cell, f, **kw)
    assert len(searches) == 1 and np.isfinite(got)
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        assert threshold(cell, f, **kw) == got


PREPULSES = [
    ("multi", {}),
    ("two", {}),
    # pre-pulses after the pair's first EPSG, a smaller g_pre, a delay
    ("multi", {"pre_dts": (-0.25, 0.3, 1.0), "g_pre": 20.0, "delay": 0.2}),
    ("two", {"pre_dts": (-2.0, 0.5), "g_pre": 60.0, "delay": -0.3}),
    ("two", {"pre_dts": (-0.5,), "node": 5, "epsg_tau": (0.2, 0.5)}),
]


def native_searches(monkeypatch):
    """Spies on NativeSearch calls; a probe from Python fails."""
    searches = []
    real = _fast.NativeSearch.__call__

    def spy(self, *args, **kwargs):
        searches.append(real(self, *args, **kwargs))
        return searches[-1]

    def no_decision(*args):
        raise AssertionError("a probe crossed the binding")

    monkeypatch.setattr(_fast.NativeSearch, "__call__", spy)
    monkeypatch.setattr(_fast.Native, "decide_segments", no_decision)
    return searches


@pytest.mark.parametrize(("model", "kw"), PREPULSES)
def test_the_rust_prepulse_thresholds_are_pythons_to_the_bit(
    model, kw, monkeypatch
):
    # PR 14d: each PairSource threshold's runs, in one Rust call
    cell, kw = resolved(model, kw)
    kw = {"workers": 1, **kw}
    with monkeypatch.context() as m:
        searches = native_searches(m)
        th0, th = coincidence._prepulse_thresholds(cell, **kw)
    assert len(searches) == 1 + len(th) and np.all(np.isfinite(th))
    with monkeypatch.context() as m:  # every probe from Python, as before
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        want0, want = coincidence._prepulse_thresholds(cell, **kw)
    assert th0 == want0
    np.testing.assert_array_equal(th, want, strict=True)


PAIR_SOURCES = [
    ("multi", 0.1, synaptic.PairSource(node2=5, pre=((-0.6, 30.0),))),
    ("two", 0.0, synaptic.PairSource(inh=synaptic.Inhibition(dt=-0.3))),
    ("two", -0.2, synaptic.PairSource(start=3.0, pre=((0.4, 25.0),))),
]


@pytest.mark.parametrize(("model", "delay", "source"), PAIR_SOURCES)
def test_a_pair_source_threshold_is_one_rust_search(
    model, delay, source, monkeypatch
):
    with monkeypatch.context() as m:
        searches = native_searches(m)
        got = coincidence._threshold(
            models._Resolved(model, -68.0, 3, {}), delay, events=source
        )
    assert searches == [got] and np.isfinite(got)
    with monkeypatch.context() as m:
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        assert (
            coincidence._threshold(
                models._Resolved(model, -68.0, 3, {}), delay, events=source
            )
            == got
        )


def test_another_event_source_is_probed_from_python(monkeypatch):
    # a general source is a Python callable: its runs leave Rust
    pair = synaptic.PairSource()
    searches, runs = [], []
    monkeypatch.setattr(_fast.NativeSearch, "__call__", searches.append)
    real = _fast.Native.decide_segments

    def spy(self, *args, **kw):
        runs.append(real(self, *args, **kw))
        return runs[-1]

    monkeypatch.setattr(_fast.Native, "decide_segments", spy)

    def source(delay, amp):  # the pair, but not a PairSource
        return pair(delay, amp)

    got = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.0, events=source
    )
    assert not searches and len(runs) > 3
    events = pair(0.0, 1.0)
    assert (
        coincidence._threshold(
            models._Resolved("two", -68.0, 3, {}), 0.0, events=events
        )
        == got
    )
    assert not searches


class PairFirst(synaptic.PairSource):
    """A PairSource whose pair comes before its pre-pulses, not last."""

    def __call__(self, delay, amp):
        events = super().__call__(delay, amp)
        return events[-2:] + events[:-2]


def test_a_pair_source_subclass_is_probed_from_python(monkeypatch):
    # #220: Rust scales the last two events, a subclass may reorder them
    source = PairFirst(pre=((-0.6, 30.0),))
    with monkeypatch.context() as m:  # every probe from Python
        m.setattr(_dispatch, "search", lambda *args, **kwargs: None)
        want = coincidence._threshold(
            models._Resolved("two", -68.0, 3, {}), 0.1, events=source
        )
    got = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.1, events=source
    )
    assert np.isfinite(want) and got == want


def test_a_hold_beyond_the_events_is_refused():
    mem = multi.membrane(-68.0)
    syn = synaptic.SynParams(t_end=8.0, events=(synaptic.Event(5.0),))
    s = _common.stimulus("Events", 0.0, 0.0, 1.0, 8.0, syn)
    rhs = _fast._build("Events", s, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    spike = _solve.spike_event(2, 20.0)
    search = _fast.Native(rhs).search(
        [0.0, 8.0], y0, 1e-8, 1e-8, 0.8, spike, -np.inf
    )
    with pytest.raises(ValueError, match="cannot hold 2 of 1 events"):
        search.hold(2)


E = synaptic.Event
# compartments, overlapping and unsorted onsets, an onset at 0 (no quiet
# prefix), one near T_END, an IPSG, kinetics, subthreshold, random fibres
EVENT_LISTS = [
    (E(5.0, 1, 60.0), E(5.0, 1, 60.0)),
    (E(5.2, 1, 30.0), E(5.0, 2, 80.0), E(5.2, 5, 30.0)),  # unsorted
    (E(0.0, 1, 90.0), E(0.3, 1, 40.0)),
    (E(0.3, 1, 40.0), E(0.0, 1, 90.0)),  # the onset at 0 not first
    (E(19.9, 1, 200.0),),
    (E(19.9, 1, 1250.0),),  # rises to T_END, not over the criterion
    (E(4.0, 1, 30.0, e_rev=-70.0, tau=(0.4, 2.0)), E(5.0, 1, 70.0)),
    (E(5.0, 1, 50.0), E(5.1, 3, 50.0, tau=(0.2, 0.5))),
    (E(5.0, 1, 20.0), E(5.2, 2, 5.0, tau=(0.2, 0.4))),  # settled stops
    (E(5.0, 1, 50.0), E(5.5, 1, 50.0)),
    *(synaptic.bilateral_events(d, 3, g=37.0) for d in (-0.4, 0.0, 0.3)),
]


def no_decision(*args):
    raise AssertionError("a trial crossed the binding")


@pytest.mark.parametrize("model", ["multi", "two"])
@pytest.mark.parametrize("settled", [True, False])
def test_the_rust_event_trials_are_pythons_to_the_bit(
    model, settled, monkeypatch
):
    # PR 14c: trial_spikes' runs, a chunk in one Rust call
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", settled)
    factor = coincidence._resolve_criterion(
        coincidence.FACTOR, models._Resolved(model, -68.0, 3, {})
    )
    t_end = coincidence.T_END
    with monkeypatch.context() as m:
        m.setattr(_fast.Native, "decide_segments", no_decision)
        first = EVENT_LISTS[2 if settled else 1]  # with no prefix, and one
        run = _dispatch.event_trials(
            models._Resolved(model, -68.0, 3, {}), first, t_end, factor=factor
        )
        got = run(EVENT_LISTS)
    want = [
        _dispatch._run(
            models._Resolved(model, -68.0, 3, {}), "Events", 0.0, 0.0, 1.0,
            t_end, syn=synaptic.SynParams(t_end=t_end, events=ev),
            stop_on_spike=factor, stop_when_settled=settled, _decide=True,
        )[::2]  # (spiked, t_last)
        for ev in EVENT_LISTS
    ]  # fmt: skip
    assert got == want and 0 < sum(s for s, _ in got) < len(got)


@pytest.mark.parametrize("model", ["multi", "two"])
def test_the_event_columns_go_to_rust_by_name(model, monkeypatch):
    # 439: a trial's table was the dictionary's values in its own order
    cell = models._Resolved(model, -68.0, 3, {})
    factor = coincidence._resolve_criterion(coincidence.FACTOR, cell)
    t_end = coincidence.T_END

    def trials():
        run = _dispatch.event_trials(cell, EVENT_LISTS[1], t_end, factor=factor)
        return run(EVENT_LISTS)

    want = trials()
    arrays = synaptic.event_arrays
    monkeypatch.setattr(
        synaptic,
        "event_arrays",
        lambda events: dict(reversed(arrays(events).items())),
    )
    assert trials() == want and 0 < sum(s for s, _ in want) < len(want)


TRIALS = [
    (coincidence._bilateral_probability, ([-0.3, 0.4],), {"repeats": 2}),
    (coincidence._bilateral_probability, ([0.0],), {"seed": 7, "jitter": 0.1}),
    (coincidence._fibre_window_trials, ([-0.2, 0.2],), {"repeats": 2}),
    (coincidence._itd_sweep, (), {"n_trials": 2, "n_syn": 8, "seed": 4}),
    (
        coincidence._probability_trials,
        ([0.0, 0.3], 55.0),
        {"events": synaptic.PairSource(), "jitter": 0.1},
    ),
]


@pytest.mark.parametrize("model", ["multi", "two"])
@pytest.mark.parametrize(("fn", "args", "kw"), TRIALS)
def test_the_trial_protocols_run_in_rust_to_the_bit(
    model, fn, args, kw, monkeypatch
):
    kw = {"n_trials": 6, "workers": 1, **kw}
    cell = models._Resolved(model, -68.0, 3, {})
    with monkeypatch.context() as m:
        m.setattr(_fast.Native, "decide_segments", no_decision)
        got = fn(cell, *args, **kw)
    with monkeypatch.context() as m:  # every trial from Python, as before
        m.setattr(_dispatch, "event_trials", lambda *a, **k: None)
        assert repr(fn(cell, *args, **kw)) == repr(got)


@pytest.mark.parametrize("model", ["multi", "two"])
def test_trials_settle_below_half_the_criterion(model, monkeypatch):
    # #219: one fast EPSG read at node 5. When its input ends every voltage
    # falls with axon - soma between 0.5 and 0.6 of the criterion, so the
    # trial must run on past t_off: a fraction of 0.6 stops it there
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", True)
    tau, factor, t_end = (0.02, 0.05), 1.1, coincidence.T_END
    t_off = 5.0 + _solve.EPSG_TAIL * tau[1]
    stops = {"stop_on_spike": factor, "stop_when_settled": True}
    ev = (E(5.0, 1, 200.0, tau=tau),)
    cell = models._Resolved(model, -68.0, 5, {})
    run = _dispatch.event_trials(cell, ev, t_end, factor=factor)
    got = run([ev])
    site = ("EPSGpair", 1, None)
    search = coincidence._respond(
        model, 1.0, 0.0, 5, -68.0, tau, site, {}, factor=factor, search=True
    )
    got += search.pair_trials(tau, [(100.0, 5.0, 5.0)], True)
    want = [
        _dispatch._run(
            cell, stim, 5.0, 5.0, amp, t_end,
            syn=synaptic.SynParams(t_end=t_end, epsg_tau=tau, events=ev),
            **stops, _decide=True,
        )[::2]  # (spiked, t_last)
        for stim, amp in (("Events", 1.0), ("EPSGpair", 100.0))
    ]  # fmt: skip
    assert got == want
    assert all(not s and t_off + 1.0 < t < t_end for s, t in got)


def test_event_trials_check_every_list():
    args = (models._Resolved("multi", -68.0, 3, {}), EVENT_LISTS[0], 20.0)
    run = _dispatch.event_trials(*args, factor=20.0)
    with pytest.raises(ValueError, match="at least one Event"):
        run([EVENT_LISTS[0], ()])
    with pytest.raises(ValueError, match=r"events\[0\].node must be 1..45"):
        run([(E(5.0, 46, 1.0),)])
    # node 55 is in range with dendrites (n = 55), as Python checks
    lists = [(E(5.0, 1, 60.0),), (E(5.0, 55, 300.0), E(5.0, 1, 40.0))]
    kw = {"mem": multi.membrane(-68.0, morph=multi.with_dendrites())}
    got = coincidence._trial_spikes(
        models._Resolved("multi", -68.0, 3, kw), lists, workers=1
    )
    assert got.tolist() == [False, True]


def test_event_trials_in_a_pool_keep_the_order():
    lists = EVENT_LISTS * 4  # 3 tasks of up to 16 trials
    serial = coincidence._trial_spikes(
        models._Resolved("two", -68.0, 3, {}), lists, workers=1
    )
    assert (
        coincidence._trial_spikes(
            models._Resolved("two", -68.0, 3, {}), lists, workers=2
        ).tolist()
        == serial.tolist()
    )
