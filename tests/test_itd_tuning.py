"""A value test of itd_tuning whose curve is not zero (#449).

The other value test in the ordinary suite compared a curve of zeros, so a
fault that scales the probabilities passed it. Here the curve has trials
that fire and trials that do not at three of its five ITDs.
"""

import numpy as np

from msoaxon import Two, coincidence, measure

ITDS = [-0.4, -0.2, 0.0, 0.2, 0.4]
N = 10
# of Two() at the defaults (125 synapses a side, release 0.45, 1.1 nS,
# jitter 0.1 ms), seed 3: the trials that fire, of N, at each ITD
FIRED = [0, 9, 9, 5, 0]


def test_the_probability_is_the_share_of_trials_that_fire():
    got = coincidence.itd_tuning(Two(), ITDS, n_trials=N, seed=3, workers=1)
    p = got.probability
    assert p.shape == (len(ITDS),)
    # a share of N trials: a whole number of tenths, so a curve scaled by
    # any factor but 1 is not one
    fired = p * N
    assert np.allclose(fired, np.round(fired), rtol=0, atol=1e-9)
    assert p[0] == 0 and p[-1] == 0  # half a millisecond apart: never
    # one trial either way is allowed: a trial at its edge may fall the
    # other way on another processor. A factor of 2 or of 1/2 is not
    assert np.abs(fired - FIRED).max() <= 1 + 1e-9
    assert 0 < p[3] < 1 and p[3] < p[2]  # a curve, not zeros and ones
    # the summary is the curve's own
    assert got.summary == measure.tuning_summary(ITDS, p)._asdict()
    assert got.summary["peak"] == p.max() >= 0.8
    assert abs(got.summary["centre"]) < 0.1
    assert 0.3 < got.summary["width"] < 0.7


def test_the_curve_is_the_seed_s_and_no_other():
    kw = {"n_trials": N, "workers": 1}
    one = coincidence.itd_tuning(Two(), ITDS, seed=3, **kw).probability
    assert np.array_equal(
        one, coincidence.itd_tuning(Two(), ITDS, seed=3, **kw).probability
    )
    # twice the trials is another curve of the same height, not half of it
    more = coincidence.itd_tuning(
        Two(), ITDS, n_trials=2 * N, seed=3, workers=1
    )
    assert np.abs(more.probability - one).max() <= 0.3
    assert more.probability.max() >= 0.8
