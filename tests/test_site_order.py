"""spike_probability with two input sites keeps each EPSG at its own (#443).

The earlier EPSG was always at input_node, so a negative delay gave the
positive delay's result, and jitter exchanged the sites in about half of
the trials near delay 0. For one site, or mirror-image sites, that made no
difference; for other sites it did.
"""

import numpy as np
import pytest

from msoaxon import Multi, Two, coincidence, multi, synaptic

CELL = Multi(morph=multi.with_dendrites())
# the far end of one dendrite and the near end of the other: no mirror images
SITES = {"input_node": 50, "input_node2": 51}
SOURCE = synaptic.PairSource(node=50, node2=51)
NO_NOISE = {"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1}


def test_a_negative_delay_is_not_the_positive_one():
    """The thresholds are 72.7 nS at -0.2 ms and 57.9 at +0.2: 65 is between."""
    got = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, **SITES, **NO_NOISE
    )
    assert got.tolist() == [0.0, 1.0]  # was [1, 1]
    same = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, events=SOURCE, **NO_NOISE
    )
    assert np.array_equal(got, same)


@pytest.mark.parametrize("delay", [-0.2, 0.2])
def test_it_agrees_with_the_threshold_at_that_delay(delay):
    th = coincidence.coincident_threshold(CELL, delay, **SITES, rel_tol=1e-3)
    assert th == pytest.approx(72.7 if delay < 0 else 57.9, rel=2e-3)
    for factor, spikes in ((0.99, 0.0), (1.01, 1.0)):
        got = coincidence.spike_probability(
            CELL, [delay], factor * th, **SITES, **NO_NOISE
        )
        assert got.tolist() == [spikes]


def test_exchanged_sites_mirror_the_delay():
    there = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, input_node=51, input_node2=50, **NO_NOISE
    )
    assert there.tolist() == [1.0, 0.0]


def test_jitter_that_changes_the_order_keeps_the_sites():
    """The draws are the PairSource's, in its order: the same trials."""
    kw = {"n_trials": 40, "jitter": 0.15, "seed": 3, "workers": 1}
    delays = [-0.2, 0.0, 0.2]
    got = coincidence.spike_probability(CELL, delays, 65.0, **SITES, **kw)
    same = coincidence.spike_probability(
        CELL, delays, 65.0, events=SOURCE, **kw
    )
    assert np.array_equal(got, same)
    assert 0 < got[0] < got[2] < 1  # the later delay needs less


@pytest.fixture
def runs(monkeypatch):
    """Stands in for the runs; returns each one's (site, start, delay)."""
    seen = []

    def respond(
        _model, _amp, delay, _node, _v0, _tau, site, _kw, start=5.0, **kw
    ):
        if kw.get("search"):
            return None  # each trial is then run alone
        seen.append((site, start, round(delay, 9)))
        return site[1] == 50, 0.0

    monkeypatch.setattr(coincidence, "_respond", respond)
    return seen


def chunk(site, trials):
    run = (3, -68.0, synaptic.EPSG_TAU, site, {}, 10.0)
    return coincidence._trial_chunk(("multi", trials, *run))


def test_a_chunk_runs_each_order_with_its_own_sites(runs):
    there, back = ("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)
    trials = [
        (1.0, 5.0, 5.2),
        (1.0, 5.2, 5.0),
        (1.0, 5.1, 5.1),
        (1.0, 4.9, 4.8),
    ]
    hits = chunk(there, trials)
    # in the trials' order, whichever call ran them
    assert hits == [True, False, True, False]
    assert sorted(runs) == sorted(
        [
            (there, 5.0, 0.2),
            (back, 5.0, 0.2),
            (there, 5.1, 0.0),
            (back, 4.8, 0.1),
        ]
    )
    assert hits == [
        coincidence._trial(
            ("multi", *t, 3, -68.0, synaptic.EPSG_TAU, there, {}, 10.0)
        )
        for t in trials
    ]


@pytest.mark.parametrize(
    "site", [("EPSGpair", 1, None), ("EPSGbilateral", 50, 50)]
)
def test_one_site_is_run_as_before(runs, site):
    chunk(site, [(1.0, 5.0, 5.2), (1.0, 5.2, 5.0)])
    assert runs == [(site, 5.0, 0.2), (site, 5.0, 0.2)]


def test_two_orders_are_two_native_calls(monkeypatch):
    calls = []
    real = coincidence._respond

    def spy(*args, **kw):
        if kw.get("search") == "pairs":
            calls.append(args[6])
        return real(*args, **kw)

    monkeypatch.setattr(coincidence, "_respond", spy)
    kw = {"amp_cv": 0.0, "jitter": 0.0, "workers": 1}
    coincidence.spike_probability(CELL, [0.2], 65.0, n_trials=3, **SITES, **kw)
    assert calls == [("EPSGbilateral", 50, 51)]
    calls.clear()
    coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, n_trials=1, **SITES, **kw
    )
    assert calls == [("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)]
    calls.clear()
    coincidence.spike_probability(Two(), [-0.2, 0.2], 50.0, n_trials=1, **kw)
    assert calls == [("EPSGpair", 1, None)]
