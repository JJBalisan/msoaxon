"""A value test of itd_tuning whose curve is not zero (#449).

The other value test in the ordinary suite compared a curve of zeros, so a
fault that scales the probabilities passed it. Here the curve has trials
that fire and trials that do not at three of its five ITDs.

Two checks, of two kinds. The exact one holds on every processor: the
curve is the count, made here, of the same run's own trial decisions. The
approximate one compares the counts with stored ones, and allows one
trial either way at each ITD: a trial at its edge may fall the other way
on another processor. Nothing else here is stricter than that.
"""

import numpy as np
import pytest

from msoaxon import Two, coincidence, measure, synaptic

ITDS = [-0.4, -0.2, 0.0, 0.2, 0.4]
SEED = 3
# what itd_tuning draws each trial's events with, at its defaults
DRIVE = {"n": 125, "release_p": 0.45, "g": 1.1, "jitter": 0.1}
# of Two() at those defaults and SEED: the trials that fire at each ITD,
# by the number of trials
FIRED = {10: [0, 9, 9, 5, 0], 20: [0, 13, 20, 12, 0]}
EDGE = 1  # the trials at each ITD that may fall the other way


def sweep(monkeypatch, n):
    """Runs itd_tuning: its result, each trial's events and decision."""
    seen = []
    real = coincidence._trial_spikes

    def spy(cell, lists, *args, **kw):
        hits = real(cell, lists, *args, **kw)
        seen.append(([tuple(events) for events in lists], hits.tolist()))
        return hits

    monkeypatch.setattr(coincidence, "_trial_spikes", spy)
    got = coincidence.itd_tuning(Two(), ITDS, n_trials=n, seed=SEED, workers=1)
    monkeypatch.undo()
    ((lists, hits),) = seen  # one batch of trials, and no other run
    return got, lists, hits


def by_itd(n):
    """The events of each trial as the seed gives them, ITD by ITD."""
    rng = np.random.default_rng(SEED)
    return [
        [synaptic.bilateral_events(itd, rng, **DRIVE) for _ in range(n)]
        for itd in ITDS
    ]


@pytest.mark.parametrize("n", sorted(FIRED))
def test_the_probability_is_the_share_of_trials_that_fire(monkeypatch, n):
    got, lists, hits = sweep(monkeypatch, n)
    p = got.probability
    assert p.shape == (len(ITDS),)
    # the trials are the seed's, n at each ITD, in the ITDs' order
    drawn = by_itd(n)
    assert lists == [events for row in drawn for events in row]
    # exact, on any processor: the curve is the count of this run's own
    # decisions, taken here trial by trial and not as the function takes it
    fired = [0] * len(ITDS)
    for i, hit in enumerate(hits):
        assert hit is True or hit is False
        fired[i // n] += hit
    assert p.tolist() == [count / n for count in fired]
    # approximate: the stored counts, to EDGE trials at each ITD. A factor
    # of 2 or of 1/2 is outside it, and so is a curve of zeros
    assert np.abs(np.subtract(fired, FIRED[n])).max() <= EDGE
    # the summary is the curve's own
    assert got.summary == measure.tuning_summary(ITDS, p)._asdict()
    assert got.summary["peak"] == max(fired) / n


@pytest.mark.parametrize("n", sorted(FIRED))
def test_each_decision_is_that_of_the_trial_run_alone(monkeypatch, n):
    # the decisions the count above trusts: a trial run by itself, through
    # another call, fires or not as it did in the sweep
    _, lists, hits = sweep(monkeypatch, n)
    alone = [
        bool(coincidence.spiking_trials(Two(), [events], workers=1)[0])
        for events in lists
    ]
    assert alone == hits
    assert 0 < sum(hits) < len(hits)


def test_the_curve_is_the_seed_s_and_no_other():
    kw = {"n_trials": min(FIRED), "workers": 1}
    one = coincidence.itd_tuning(Two(), ITDS, seed=SEED, **kw).probability
    assert np.array_equal(
        one, coincidence.itd_tuning(Two(), ITDS, seed=SEED, **kw).probability
    )
    other = coincidence.itd_tuning(Two(), ITDS, seed=SEED + 1, **kw)
    assert not np.array_equal(one, other.probability)
