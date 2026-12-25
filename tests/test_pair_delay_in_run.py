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


@pytest.mark.parametrize("delay", [15.0, 16.0, 30.0])
@pytest.mark.parametrize("name", PLAIN)
def test_a_plain_pair_whose_second_epsg_is_after_the_run(name, delay, runs):
    with pytest.raises(ValueError, match=LATE):
        PLAIN[name](delay)
    assert not runs


@pytest.mark.parametrize("delay", [-5.0, 14.99])
def test_the_delays_at_the_ends_of_the_run_still_search(delay):
    assert math.isfinite(co.coincident_threshold(TWO, delay))


@pytest.mark.parametrize("how", CLIPPED)
def test_the_built_in_pair_is_not_clipped_to_the_start(how, runs):
    # 2.0 before this ran the second EPSG at 0 ms instead of -1 ms
    with pytest.raises(ValueError, match=ONSET):
        co.spike_probability(
            TWO, [-6.0], 96.0, jitter=0, n_trials=1, workers=1, **CLIPPED[how]
        )
    assert not runs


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
    ("n_points", "dt"), [(2, -6.0), (2, 16.0), (3, 8.0), (4, -2.0)]
)
def test_a_sweep_whose_pair_leaves_the_run(n_points, dt, runs):
    with pytest.raises(ValueError, match="epsg_pair_dt") as error:
        threshold.halving_threshold(
            "EPSGpair", n_points, 3, 10.0, 200.0, epsg_pair_dt=dt, workers=1
        )
    assert f"point {n_points}" in str(error.value)
    assert not runs


def test_a_sweep_whose_pair_stays_in_the_run():
    multi, two = threshold.halving_threshold(
        "EPSGpair", 3, 3, 10.0, 200.0, epsg_pair_dt=7.0, workers=1
    )
    assert len(multi) == len(two) == 3


def test_another_sweep_does_not_read_the_pairs_spacing():
    # as before: only "EPSGpair" uses epsg_pair_dt
    got = threshold.halving_threshold(
        "step", 1, 3, 10.0, 100.0, epsg_pair_dt=-6.0, workers=1
    )
    assert got == ([100.0], [100.0])


@pytest.mark.parametrize(
    ("t", "inside"),
    [(0.0, True), (19.99, True), (20.0, False), (-0.1, False), (21.0, False)],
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
