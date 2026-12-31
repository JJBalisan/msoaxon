"""One list of awkward responses for every search (#342, T1).

Each response is artificial, so its answer is known by construction. Every
public search gets the whole list, and so does every search of the crate. A
new search has to be added here: the last test fails until it is.

The model runs are replaced (_dispatch.response and _dispatch.search), the
searches are not: a stand-in for the native search hands the response to the
crate's own searches. halving_threshold gets real cells, whose complete runs
give the answer, and its search in the crate the list.
"""

import dataclasses
import importlib
import inspect
import math
import pkgutil
import re

import msoaxon_core as ext
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _dispatch,
    coincidence as C,
    resonance as Q,
    run,
    somatic,
    synaptic,
    threshold,
)

LEVEL = 10.0  # mV, the default criterion
CELL = Two()
TINY = 1e-300  # a tolerance far below the spacing of floats (#337)


def approach(x, edge):
    """The peak of a run that does not fire: it rises towards the edge."""
    return 0.99 * LEVEL * min(x / edge, 1.0) ** 6


class Native:
    """The native search's interface, over response(amp, delay)."""

    def __init__(self, response, amp, delay):
        self.response, self.amp, self.at = response, amp, delay

    def __call__(self, guess, ceiling, rel_tol, *, descent=1.25, scan=False):
        args = lambda x: self.response(x, self.at), guess, ceiling, rel_tol
        if scan:
            return ext.lowest_crossing(*args, LEVEL)
        return ext.smallest_crossing(*args, LEVEL, descent=descent)

    def hold(self, _n):
        return self

    def delay(self, _start, _tau, max_delay, delay_tol):
        def respond(d):
            return self.response(self.amp, d)

        spiked, peak = respond(max_delay)
        if spiked:
            return None
        first, tol = [(max_delay, peak)], lambda _no, _yes: delay_tol
        return ext.crossing(respond, max_delay, 0.0, tol, LEVEL, first)


@pytest.fixture
def replace(monkeypatch):
    """Puts response(amp, delay) -> (spiked, peak) in place of the model.

    The amplitude and the delay are those of the last two events, or of the
    pair, or the step's or sine's current; a train's or sine's delay is its
    period. Give the response a third argument to receive gNa2.
    """

    def install(response):
        def read(stim, start, stop, amp, syn):
            if stim == "sine":
                return amp, 1e3 / syn.sine_freq
            if stim != "Events":
                return amp, stop - start
            first, last = syn.events[-2:]
            return amp * last.g, last.t - first.t

        def with_kw(kw):
            if "gNa2" not in kw:
                return response
            return lambda amp, delay: response(amp, delay, kw["gNa2"])

        def one(cell, stim, start, stop, amp, _t_end, *, syn=None, **kw):
            kw = {**cell.kw, **kw}
            return with_kw(kw)(*read(stim, start, stop, amp, syn))

        def search(cell, stim, start, stop, amp, _t_end, *, syn=None, **kw):
            kw = {**cell.kw, **kw}
            return Native(with_kw(kw), *read(stim, start, stop, amp, syn))

        monkeypatch.setattr(_dispatch, "response", one)
        monkeypatch.setattr(_dispatch, "search", search)

    return install


# --- searches over an amplitude ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class Case:
    """Where the cell fires, as fractions of the ceiling, ends included."""

    ranges: tuple[tuple[float, float], ...]
    rel_tol: float = 1e-6
    towards: int = 0  # the range that the peak of a silent run points to


ON = math.inf
CASES = {
    "one threshold": Case(((0.4, ON),)),
    "two firing ranges": Case(((0.4, 0.405), (0.415, ON))),
    "two firing ranges, drawn to the upper": Case(
        ((0.433, 0.434), (0.44, ON)), towards=1
    ),
    "a narrow range below a wide one": Case(((0.4, 0.4002), (0.41, ON))),
    "a range that ends at the ceiling": Case(((0.98, 1.0),)),
    "a narrow range that ends at the ceiling": Case(((0.9995, 1.0),)),
    "a threshold just under the ceiling": Case(((0.99999, ON),)),
    "nothing fires": Case(()),
    "a tiny tolerance": Case(((0.4, ON),), TINY),
    "a tiny tolerance, two ranges": Case(((0.4, 0.405), (0.415, ON)), TINY),
    "a tiny tolerance near the ceiling": Case(((0.99999, ON),), TINY),
}


def any_edge(case):
    """These assume that more input keeps firing: the edge of any range."""
    return [a for a, _ in case.ranges] or [math.inf]


def lowest_wide(case):
    """The trains report the lowest range at least 0.1% wide (#305)."""
    wide = [a for a, b in case.ranges if b >= a * (1 + 1e-3)]
    return wide[:1] or [math.inf]


def doubling(case, guess=0.025):
    """smallest_firing gives up when the next doubling passes the ceiling."""
    last = guess * 2 ** math.floor(math.log2(1 / guess))
    seen = any(a <= last <= b for a, b in case.ranges)
    return any_edge(case) if seen else [math.inf]


def source(delay, amp):
    """An event source of the caller's own: its runs start from Python."""
    return Event(5.0, 1, amp), Event(5.0 + delay, 1, amp)


PAIR = synaptic.PairSource()
SCAN = {"freqs": (100.0, 200.0, 300.0), "workers": 1}
RATE, SINE = Q.epsg_train_threshold_conductance, Q.sine_threshold_current
# (the search and which form of it, its ceiling, its arguments)
ASSUME_ONE = [
    (C.coincident_threshold, "pair", 2e3, {"delay": 0.1}),
    (C.coincident_threshold, "PairSource", 2e3, {"events": PAIR}),
    (C.coincident_threshold, "own source", 2e3, {"events": source}),
    (C.coincident_threshold_curve, "", 2e3, {"delays": [0, 0.1], "workers": 1}),
    (C.prepulse_coincident_thresholds, "", 2e3, {"workers": 1}),
    (C.coincidence_window, "", 2e3, {"margin": 0.05}),
    (C.coincidence_window_edges, "", 2e3, {"margin": 0.05, "events": PAIR}),
    (C.lowest_threshold, "", 2e3, {}),
    (C.lowest_threshold, "own source", 2e3, {"events": source}),
    (somatic.rheobase_current, "", 1e6, {}),
    (somatic.rheobase_current, "events", 1e6, {"events": source(0.0, 1.0)}),
]
TRAINS = [
    (SINE, "", 2e4, {"freq": 300.0}),
    (RATE, "", 2e3, {"freq": 300.0}),
    (Q.spike_resonance_scan, "", 2e4, SCAN),
    (Q.epsg_resonance_scan, "", 2e3, SCAN),
]
SEARCHES = {
    f"{fn.__name__} {form}".strip(): (fn, ceiling, rule, kw)
    for rule, rows in ((any_edge, ASSUME_ONE), (lowest_wide, TRAINS))
    for fn, form, ceiling, kw in rows
}
CRATE = {
    "smallest_firing": (
        doubling,
        lambda respond, tol: ext.smallest_firing(
            lambda x: respond(x)[0], 0.025, 1.0, tol
        ),
    ),
    "smallest_crossing": (
        any_edge,
        lambda respond, tol: ext.smallest_crossing(
            respond, 0.025, 1.0, tol, LEVEL
        ),
    ),
    "lowest_crossing": (
        lowest_wide,
        lambda respond, tol: ext.lowest_crossing(respond, 0.1, 1.0, tol, LEVEL),
    ),
}


def response(case, ceiling):
    def respond(amp, _delay=0.0):
        x = amp / ceiling
        if any(a <= x <= b for a, b in case.ranges):
            return True, LEVEL
        ranges = case.ranges or ((1.2, ON),)
        return False, approach(x, ranges[case.towards][0])

    return respond


def check(answers, wanted, rel_tol):
    """Each answer is at a wanted edge, or at most rel_tol above one."""
    for got in np.ravel(answers):
        assert any(
            got == edge == math.inf
            or edge * (1 - 1e-15) <= got <= edge * (1 + rel_tol + 1e-15)
            for edge in wanted
        ), (got, wanted)


def amplitudes(found):
    """The amplitudes in a search's result."""
    named = ("baseline", "thresholds", "threshold")
    fields = [getattr(found, k) for k in named if hasattr(found, k)]
    return np.hstack(fields or [found])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_of_an_amplitude(name, case, replace):
    search, ceiling, rule, kw = SEARCHES[name]
    case = CASES[case]
    replace(response(case, ceiling))
    found = amplitudes(search(CELL, rel_tol=case.rel_tol, **kw))
    check(found / ceiling, rule(case), case.rel_tol)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", CRATE)
def test_every_search_of_the_crate(name, case):
    rule, search = CRATE[name]
    case = CASES[case]
    check(search(response(case, 1.0), case.rel_tol), rule(case), case.rel_tol)


@pytest.mark.parametrize("case", CASES)
def test_the_halving_search_of_the_crate(case):
    # a silent ceiling is its answer; else the last value it tried, at most
    # two of its last steps from an end of a range
    case, seen = CASES[case], []
    respond = response(case, 1.0)

    def fires(x):
        seen.append(x)
        return respond(x)[0]

    got = ext.halving(fires, 1.0, case.rel_tol)
    assert seen[:2] == [1.0, 0.0] and got == (seen[2:] or [1.0])[-1]
    if not respond(1.0)[0]:
        assert got == 1.0
        return
    ends = [x for ab in case.ranges for x in ab if x < 1.0]
    assert min(abs(got - x) for x in ends) <= 2 * case.rel_tol + 1e-15


# --- searches over a delay ---------------------------------------------------


def fires_within(*ranges):
    """The threshold at a delay: 40 nS at best, 80 outside the ranges [ms]."""

    def threshold_at(delay):
        inside = any(a <= abs(delay) <= b for a, b in ranges)
        return 40 + 5 * abs(delay) if inside else 80

    return threshold_at


def two_best(low, high):
    """Two dips: `low` nS at -0.233 ms and `high` at 0.217.

    Neither is a delay that lowest_threshold tries first (every 0.05 ms).
    """
    return lambda d: min(
        low + 400 * (d + 0.233) ** 2, high + 400 * (d - 0.217) ** 2
    )


def by_delay(threshold_at):
    def respond(amp, delay):
        limit = threshold_at(delay)
        return amp >= limit, approach(amp, limit)

    return respond


# the threshold over the delay, the tolerance, and the edges that a search may
# give, which assumes one window: at 1.5 times 40 nS, and up to 1 ms
WINDOWS = {
    "one window": (fires_within((0, 0.3)), 1e-6, [0.3]),
    "two windows": (fires_within((0, 0.3), (0.5, 0.6)), 1e-6, [0.3, 0.6]),
    "a narrow window beyond": (
        fires_within((0, 0.3), (0.5, 0.5002)),
        1e-6,
        [0.3, 0.5002],
    ),
    "ends just inside max_delay": (fires_within((0, 0.995)), 1e-6, [0.995]),
    "fires up to max_delay": (fires_within((0, 9)), 1e-6, [math.nan]),
    "nothing fires": (lambda _d: math.inf, 1e-6, [math.nan]),
    "a tiny tolerance": (fires_within((0, 0.3)), TINY, [0.3]),
}


def width(events=None):
    def measure(tol):
        found = C.coincidence_window(CELL, 0.5, events=events, delay_tol=tol)
        return [found.width / 2]

    return measure


def edges(tol):
    found = C.coincidence_window_edges(CELL, 0.5, events=PAIR, delay_tol=tol)
    return [-found.lo, found.hi]


WINDOW_SEARCHES = {
    "coincidence_window": width(),
    "coincidence_window own source": width(source),
    "coincidence_window_edges": edges,
}


@pytest.mark.parametrize("case", WINDOWS)
@pytest.mark.parametrize("name", WINDOW_SEARCHES)
def test_every_search_of_a_window(name, case, replace):
    threshold_at, tol, wanted = WINDOWS[case]
    replace(by_delay(threshold_at))
    for got in WINDOW_SEARCHES[name](tol):
        assert any(
            got == pytest.approx(w, abs=tol + 1e-15, nan_ok=True)
            for w in wanted
        )


# where the threshold is lowest, and there
BEST = {
    "two best delays, the later": (two_best(50, 48), (0.217, 48)),
    "two best delays, the earlier": (two_best(48, 50), (-0.233, 48)),
    "two best delays, nearly equal": (two_best(48, 48.2), (-0.233, 48)),
    "nothing fires": (lambda _d: math.inf, (math.nan, math.inf)),
}


@pytest.mark.parametrize("tol", [1e-4, TINY])
@pytest.mark.parametrize("case", BEST)
def test_the_best_of_two_delays(case, tol, replace):
    threshold_at, (delay, lowest) = BEST[case]
    replace(by_delay(threshold_at))
    got = C.lowest_threshold(CELL, events=source, rel_tol=tol, delay_tol=tol)
    # 400 nS/ms^2: within tol of the lowest is within 4e-3 ms
    assert got.delay == pytest.approx(delay, abs=5e-3, nan_ok=True)
    assert got.threshold == pytest.approx(lowest, rel=2e-4)


def test_every_number_of_a_window_with_two_dips(replace):
    # at 1.5 times 48 nS the two dips make one window
    replace(by_delay(two_best(50, 48)))
    got = C.coincidence_window_edges(CELL, 0.5, events=source, delay_tol=1e-6)
    assert got.threshold == pytest.approx(48, rel=2e-4)
    assert got.delay == pytest.approx(0.217, abs=5e-3)
    assert got.lo == pytest.approx(-0.233 - (22 / 400) ** 0.5, abs=5e-5)
    assert got.hi == pytest.approx(0.217 + (24 / 400) ** 0.5, abs=5e-5)


# --- each point of a curve gets its own search -------------------------------


def test_a_curve_over_the_delay(replace):
    delays = [0.3, 0.0, 0.15]
    replace(by_delay(lambda d: 40 + 50 * d))
    got = C.coincident_threshold_curve(CELL, delays, workers=1)
    assert got == pytest.approx([55, 40, 47.5], rel=1e-4)


def test_a_curve_over_the_prepulse(monkeypatch):
    def search(_cell, _stim, _start, _stop, amp, _t_end, *, syn, **_kw):
        them = syn.events
        limit = 40 + 10 * (them[-2].t - them[0].t)
        return Native(lambda x, _: (x >= limit, approach(x, limit)), amp, 0.0)

    monkeypatch.setattr(_dispatch, "search", search)
    got = C.prepulse_coincident_thresholds(CELL, (-1.0, -0.4), workers=1)
    assert got.baseline == pytest.approx(40, rel=1e-4)
    assert got.thresholds == pytest.approx([50, 44], rel=1e-4)


@pytest.mark.parametrize(
    "scan", [Q.spike_resonance_scan, Q.epsg_resonance_scan]
)
def test_a_curve_over_the_frequency(scan, replace):
    def limit(f):
        return 500 + (f - 230) ** 2 / 100

    replace(by_delay(lambda period: limit(1e3 / period)))
    got = scan(CELL, freqs=(100.0, 200.0, 300.0), workers=1)
    # the scan adds its own points round the lowest, and drops none
    assert {100.0, 200.0, 300.0} <= set(got.freqs)
    wanted = [limit(f) for f in got.freqs]
    assert got.thresholds == pytest.approx(wanted, rel=1e-4)
    # flat there: the tolerance of a threshold is 2 Hz
    assert got.f_best == pytest.approx(230, abs=5)
    assert got.threshold == pytest.approx(min(wanted), rel=1e-4)
    assert got.dip == pytest.approx(limit(100) / min(wanted), rel=2e-4)
    assert (got.resonant, got.at_edge) == (True, False)


# --- the two searches with rules of their own --------------------------------

# the threshold at gNa2 = 1, 10, 100 and 1000 nS, straight between them on a
# logarithmic axis, and where it falls to 60; None: calibrated_gna2 refuses
GNA2 = {
    "one crossing": ((90, 70, 50, 30), 10**1.5),
    "falls, rises, falls": ((90, 50, 70, 40), 10**0.75),
    "rises first": ((70, 80, 40, 30), 10**1.5),
    "below it at the low end": ((50, 90, 70, 30), None),
    "never crosses": ((90, 80, 80, 70), None),
    "nothing fires": ((math.inf,) * 4, None),
}


@pytest.mark.parametrize("tol", [1e-6, 1e-12])
@pytest.mark.parametrize("case", GNA2)
def test_the_calibration_of_gna2(case, tol, replace):
    curve, wanted = GNA2[case]

    def respond(amp, _delay, gna2):
        limit = np.interp(math.log10(gna2), range(4), curve)
        return bool(amp >= limit), approach(amp, limit)

    replace(respond)
    if wanted is None:
        with pytest.raises(ValueError, match="no gNa2 in"):
            C.calibrated_gna2(CELL, 60.0, rel_tol=tol)
        return
    got = C.calibrated_gna2(CELL, 60.0, rel_tol=tol)
    assert got.gNa2 == pytest.approx(wanted, rel=4 * tol)
    assert got.threshold == pytest.approx(60.0, rel=2 * tol)


# BinarySearch.m's search starts at the ceiling. A silent ceiling is its answer
# (at 1e5 pA the 45 compartments no longer fire; below 9e4 they do); else the
# last value it tried, at most two of its last steps from an edge
@pytest.mark.parametrize(
    ("max_i", "zoom"),
    [
        (2e4, 1.0),
        (2e4, TINY),
        (3784.2, 1e-3),  # 0.1 pA above the threshold of the 45 compartments
        (3850.7, 1e-3),  # and of the two
        (1e5, 1.0),
        (3e5, 1.0),
        (3000.0, 1.0),
    ],
)
def test_the_halving_search_against_whole_runs(max_i, zoom):
    def fires(cell, amp):
        t, x = run(cell, "step", 5.0, 15.0, amp, 20.0)
        site = cell.node - 1 if isinstance(cell, Multi) else 1
        return (x[:, site] - x[:, 0]).max() >= LEVEL

    found = threshold.halving_threshold(
        "step", 1, 3, LEVEL, max_i, zoom, rounded=False, workers=1
    )
    for cell, (got,) in zip((Multi(), Two()), found, strict=True):
        if not fires(cell, max_i):
            assert got == max_i
            continue
        near = 2 * zoom + 1e-9 * got
        assert fires(cell, got + near)
        assert not fires(cell, got - near)


# --- the lists are complete --------------------------------------------------


def public_searches():
    """Every public function that takes a search's tolerance.

    The scans pass theirs on, so only their docstrings name it.
    """
    for info in pkgutil.iter_modules(msoaxon.__path__):
        if info.name.startswith("_") or info.name == "plotting":
            continue
        module = importlib.import_module(f"msoaxon.{info.name}")
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if fn.__module__ != module.__name__ or name.startswith("_"):
                continue
            words = {*inspect.signature(fn).parameters}
            words |= set(re.findall(r"\w+", fn.__doc__ or ""))
            if words & {"rel_tol", "delay_tol", "zoom"}:
                yield name


def test_every_search_is_in_the_lists():
    listed = {name.split()[0] for name in (*SEARCHES, *WINDOW_SEARCHES)}
    listed |= {"calibrated_gna2", "halving_threshold"}
    assert set(public_searches()) == listed
    crate = {n for n in dir(ext) if re.search("crossing|firing|halving", n)}
    # `crossing` narrows a window's edge, see Native.delay; `halving` has a
    # rule and a test of its own
    assert crate == {*CRATE, "crossing", "halving"}
