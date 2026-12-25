"""A pair's delay that puts an EPSG outside the run is refused (#459).

The run lasts from 0 to T_END = 20 ms and the pair's first EPSG starts at
START = 5 ms, so the second starts within the run for a delay from -5 ms
to below 15 ms. Outside that, 2.0 before this took the delay in silence
(a threshold of one EPSG, or an onset clipped to 0 ms), or refused it
only after some runs. Every refusal here comes before any run.
"""

import math

import numpy as np
import pytest

import msoaxon
from msoaxon import _checks, coincidence as co, synaptic, threshold

TWO = msoaxon.Two()
PAIR = synaptic.PairSource()
LATE = "must be < 15 ms"
# the last two delays below 15 ms: 5 ms plus the first is 20 ms, the run's
# end, in floating point, and 5 ms plus the second is just below it
ROUNDED = math.nextafter(15.0, 0.0)
LAST = math.nextafter(ROUNDED, 0.0)
ONSET = r"events\[\d\]\.t must be in \[0, t_end=20\.0\)"

PLAIN = {
    "coincident_threshold": lambda d: co.coincident_threshold(TWO, d),
    "coincident_threshold_curve": lambda d: co.coincident_threshold_curve(
        TWO, [0.0, d], workers=1
    ),
    "spike_probability": lambda d: co.spike_probability(
        TWO, [0.0, d], 96.0, n_trials=2, workers=1
    ),
    "calibrated_gna2": lambda d: co.calibrated_gna2(
        TWO, 50.0, delay=d, samples=3
    ),
}

CLIPPED = {
    "events": {"events": PAIR},
    "dt_inh": {"dt_inh": 0.0},
    "inh": {"inh": synaptic.Inhibition()},
}

BEFORE_ANY_RUN = {
    "threshold, late": lambda: co.coincident_threshold(TWO, 15.0, events=PAIR),
    "threshold, rounded": lambda: co.coincident_threshold(
        TWO, ROUNDED, events=PAIR
    ),
    "threshold, early": lambda: co.coincident_threshold(TWO, -5.1, events=PAIR),
    "curve": lambda: co.coincident_threshold_curve(
        TWO, [0.0, 0.2, 16.0], events=PAIR, workers=1
    ),
    "lowest_threshold": lambda: co.lowest_threshold(
        TWO, events=PAIR, span=16.0
    ),
    "pre-pulse, late": lambda: co.prepulse_coincident_thresholds(
        TWO, (-1.0,), delay=16.0, workers=1
    ),
    "pre-pulse, early": lambda: co.prepulse_coincident_thresholds(
        TWO, (-1.0,), delay=-6.0, workers=1
    ),
}


@pytest.fixture
def runs(monkeypatch):
    """Counts the model runs of the searches, single runs included."""
    found = []
    for name in ("_run", "response", "search", "spikes"):
        plain = getattr(co._dispatch, name)

        def counted(*a, _plain=plain, **kw):
            found.append(1)
            return _plain(*a, **kw)

        monkeypatch.setattr(co._dispatch, name, counted)
    return found


def test_the_counter_sees_a_search(runs):
    assert math.isfinite(co.coincident_threshold(TWO, 0.0))
    assert runs


@pytest.mark.parametrize("delay", [ROUNDED, 15.0, 16.0, 30.0])
@pytest.mark.parametrize("name", PLAIN)
def test_a_plain_pair_whose_second_epsg_is_after_the_run(name, delay, runs):
    with pytest.raises(ValueError, match=LATE):
        PLAIN[name](delay)
    assert not runs


@pytest.mark.parametrize("events", [None, PAIR], ids=["plain", "PairSource"])
@pytest.mark.parametrize("delay", [-5.0, 14.99, LAST])
def test_the_delays_at_the_ends_of_the_run_still_search(delay, events):
    got = co.coincident_threshold(TWO, delay, events=events)
    assert math.isfinite(got)


@pytest.mark.parametrize("how", CLIPPED)
def test_the_built_in_pair_is_not_clipped_to_the_start(how, runs):
    # 2.0 before this ran the second EPSG at 0 ms instead of -1 ms
    with pytest.raises(ValueError, match=ONSET):
        co.spike_probability(
            TWO, [-6.0], 96.0, jitter=0, n_trials=1, workers=1, **CLIPPED[how]
        )
    assert not runs


def own_pair(delay, amp):
    return PAIR(delay, amp)


class Derived(synaptic.PairSource):
    pass


class OwnInhibition(synaptic.Inhibition):
    pass


@pytest.mark.parametrize(
    ("events", "delay"),
    [
        (own_pair, -6.0),
        (Derived(), -6.0),
        ((synaptic.Event(-1.0, 1, 1.0),), 0.0),
        (synaptic.PairSource(inh=OwnInhibition(dt=-6.0)), 0.0),
    ],
    ids=["function", "derived", "tuple", "own Inhibition"],
)
def test_an_onset_of_the_callers_own_is_still_clipped(events, delay):
    # documented, and as in 1.x: spike_probability refuses these no more
    # than it did
    got = co.spike_probability(
        TWO, [delay], 96.0, events=events, jitter=0, n_trials=1, workers=1
    )
    assert np.isfinite(got).all()


def test_a_jittered_onset_is_still_clipped():
    # documented, and unchanged: the pair is inside the run, its jitter
    # may put an onset before 0 ms, which is clipped to 0
    got = co.spike_probability(
        TWO, [-5.0], 96.0, events=PAIR, jitter=0.15, n_trials=3, workers=1
    )
    assert got.shape == (1,) and np.isfinite(got).all()


@pytest.mark.parametrize("name", BEFORE_ANY_RUN)
def test_a_source_s_delay_is_refused_before_any_run(name, runs):
    with pytest.raises(ValueError, match=ONSET):
        BEFORE_ANY_RUN[name]()
    assert not runs


@pytest.mark.parametrize(
    ("n_points", "dt"),
    [(2, -6.0), (2, 16.0), (2, ROUNDED), (3, 8.0), (4, -2.0)],
)
def test_a_sweep_whose_pair_leaves_the_run(n_points, dt, runs):
    with pytest.raises(ValueError, match="epsg_pair_dt") as error:
        threshold.halving_threshold(
            "EPSGpair", n_points, 3, 10.0, 200.0, epsg_pair_dt=dt, workers=1
        )
    assert f"point {n_points}" in str(error.value)
    assert not runs


@pytest.mark.parametrize(("n_points", "dt"), [(3, 7.0), (2, LAST)])
def test_a_sweep_whose_pair_stays_in_the_run(n_points, dt):
    multi, two = threshold.halving_threshold(
        "EPSGpair", n_points, 3, 10.0, 200.0, epsg_pair_dt=dt, workers=1
    )
    assert len(multi) == len(two) == n_points


def test_another_sweep_does_not_read_the_pairs_spacing():
    # as before: only "EPSGpair" uses epsg_pair_dt
    got = threshold.halving_threshold(
        "step", 1, 3, 10.0, 100.0, epsg_pair_dt=-6.0, workers=1
    )
    assert got == ([100.0], [100.0])


@pytest.mark.parametrize(
    ("t", "inside"),
    [
        (0.0, True),
        (-0.0, True),
        (19.99, True),
        (math.nextafter(20.0, 0.0), True),
        (20.0, False),
        (-0.1, False),
        (21.0, False),
        (math.nan, False),
        (math.inf, False),
        (-math.inf, False),
    ],
)
def test_one_rule_says_whether_an_onset_is_in_the_run(t, inside):
    assert _checks.starts_in_run(t, 20.0) is inside


@pytest.mark.parametrize(
    ("name", "delay"),
    [
        ("threshold, late", 15.0),
        ("threshold, early", -5.1),
        ("curve", 16.0),
        ("lowest_threshold", -16.0),
        ("pre-pulse, late", 16.0),
        ("pre-pulse, early", -6.0),
    ],
)
def test_the_refusal_of_a_source_s_delay_names_the_delay(name, delay):
    # the wording of #505, for a delay that a search tries by itself
    with pytest.raises(ValueError, match=ONSET) as error:
        BEFORE_ANY_RUN[name]()
    said = str(error.value)
    assert f" at delay={delay!r} ms: every event must be inside the run" in said
    assert "(the default onset is 5 ms)" in said


# --- an Inhibition of a class of the caller's -------------------------------
# Its fields are read by main where 1.x read them, and as often: a check
# that reads them once more gives a field that changes another value in the
# run (review of #535: a threshold of 47.8 nS became 127.9)

FIELDS = ("dt", "g", "tau", "e_rev", "node")
TRIALS = {"n_trials": 2, "jitter": 0, "seed": 1, "workers": 1}


def inhibition(changing=(), **fields):
    """A caller's Inhibition and the list of the reads of its fields."""
    reads, later = [], iter(changing)

    class Own(synaptic.Inhibition):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name in FIELDS:
                reads.append(name)
            return next(later, value) if name == "g" else value

    return Own(**fields), reads


SEARCHES = {
    # the reads of the five fields that main (8793aa4f) makes
    "coincident_threshold": (
        10,
        lambda inh: co.coincident_threshold(
            TWO, 0.0, events=synaptic.PairSource(inh=inh)
        ),
    ),
    "coincident_threshold_curve": (
        25,
        lambda inh: co.coincident_threshold_curve(
            TWO, [0.0, 0.1], events=synaptic.PairSource(inh=inh), workers=1
        ),
    ),
    "spike_probability, events": (
        10,
        lambda inh: co.spike_probability(
            TWO, [0.0], 60.0, events=synaptic.PairSource(inh=inh), **TRIALS
        ),
    ),
    "spike_probability, inh": (
        15,
        lambda inh: co.spike_probability(TWO, [0.0], 60.0, inh=inh, **TRIALS),
    ),
}


@pytest.mark.parametrize("name", SEARCHES)
def test_a_caller_s_inhibition_is_read_as_often_as_on_main(name):
    want, search = SEARCHES[name]
    inh, reads = inhibition()
    reads.clear()
    search(inh)
    assert len(reads) == want


def test_lowest_threshold_reads_no_more_for_the_check(monkeypatch):
    # how many delays it tries is the search's, so against itself
    def count():
        inh, reads = inhibition()
        reads.clear()
        source = synaptic.PairSource(inh=inh)
        kw = {"span": 0.2, "rel_tol": 1e-2, "delay_tol": 0.05}
        return co.lowest_threshold(TWO, events=source, **kw), reads

    checked = count()
    monkeypatch.setattr(co, "_check_in_run", lambda *a, **kw: None)
    assert checked == count()


def test_a_field_that_changes_between_reads_gives_what_it_gave():
    # 0 nS at the two reads that main makes, 500 nS at any after them
    inh, _ = inhibition(changing=[0.0, 0.0], g=500.0)
    got = co.coincident_threshold(TWO, 0.0, events=synaptic.PairSource(inh=inh))
    none = synaptic.PairSource(inh=synaptic.Inhibition(g=0.0))
    assert got == co.coincident_threshold(TWO, 0.0, events=none)


@pytest.mark.parametrize("delay", [-6.0, 16.0])
def test_the_pair_beside_a_caller_s_inhibition_is_checked(delay, runs):
    inh, reads = inhibition()
    reads.clear()
    source = synaptic.PairSource(inh=inh)
    # events[1] and [2] are the pair, events[0] the IPSG
    with pytest.raises(ValueError, match=r"events\[2\]\.t must be in"):
        co.spike_probability(TWO, [delay], 96.0, events=source, **TRIALS)
    assert not runs
    assert not reads  # the fields of the caller's object are left alone


# --- the largest delay of a window (#551) -----------------------------------
# coincidence_window took a max_delay of 16 ms for a plain pair, whose
# second EPSG is then at 21 ms, after the run

MULTI = msoaxon.Multi()
WINDOWS = {
    "threshold searched for": (TWO, {}),
    "threshold given": (TWO, {"threshold": 48.0}),
    "two sites": (MULTI, {"input_node": 1, "input_node2": 2}),
    "Relative criterion": (TWO, {"criterion": co.Relative(0.5)}),
}


@pytest.mark.parametrize("name", ["threshold given", "threshold searched for"])
def test_the_counter_sees_a_window(name, runs):
    cell, kw = WINDOWS[name]
    co.coincidence_window(cell, 0.03, **kw)
    assert runs


@pytest.mark.parametrize("max_delay", [ROUNDED, 15.0, 16.0, 30.0])
@pytest.mark.parametrize("name", WINDOWS)
def test_a_window_whose_largest_delay_is_after_the_run(name, max_delay, runs):
    cell, kw = WINDOWS[name]
    with pytest.raises(ValueError, match=f"max_delay {LATE}"):
        co.coincidence_window(cell, 0.03, max_delay=max_delay, **kw)
    assert not runs


@pytest.mark.parametrize("max_delay", [14.99, LAST])
def test_a_window_whose_largest_delay_is_in_the_run(max_delay):
    # the same boundary as with the default of 1 ms. Each width is within
    # 1e-4 ms (delay_tol) of it; the margin is ten times that
    got = co.coincidence_window(TWO, 0.03, max_delay=max_delay)
    want = co.coincidence_window(TWO, 0.03)
    assert got.threshold == want.threshold
    assert got.width == pytest.approx(want.width, abs=1e-3)


def test_a_late_best_delay_leaves_room_for_max_delay():
    # delay -1 ms would be before the run, but the pre-pulse puts the best
    # delay near 0.3 ms, so the outermost one tried is about -0.7 ms. This
    # is why such a max_delay is not refused before the search (#551)
    source = synaptic.PairSource(start=0.8, pre=((0.4, 60.0),))
    edges = co.coincidence_window_edges(TWO, 0.03, events=source, max_delay=1.0)
    assert edges.lo < edges.delay < edges.hi


def test_a_reference_too_low_to_spike_needs_no_room_for_max_delay():
    # no outer delay is tried then, so that call too goes on working (#551)
    edges = co.coincidence_window_edges(
        TWO,
        0.03,
        events=synaptic.PairSource(start=0.5),
        max_delay=1.0,
        reference=(0.0, 1.0),
    )
    assert math.isnan(edges.lo) and math.isnan(edges.hi)
