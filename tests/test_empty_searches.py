"""A guess above the ceiling starts the search at the ceiling (deep review B4).

It gave inf with no run, a threshold that says "nothing up to the ceiling
fires" when the caller's own ceiling fires. Now the search is the one that
starts at the ceiling, run for run.
"""

import math

import pytest

from msoaxon import Multi, Two, coincidence, resonance


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_a_ceiling_below_the_default_guess_is_searched(cell):
    # the hidden default guess is 50 nS; both cells fire below 49
    got = coincidence.coincident_threshold(cell, ceiling=49.0)
    assert got == coincidence.coincident_threshold(
        cell, ceiling=49.0, guess=49.0
    )
    assert 47.0 < got < 49.0  # 47.757 and 48.008 nS


def test_a_train_search_starts_at_its_ceiling():
    # sine thresholds near 4485 pA, EPSG trains near 95.5 nS at 300 Hz
    sine = resonance.sine_threshold_current(
        Two(), 300.0, guess=3e4, ceiling=2e4
    )
    assert sine == resonance.sine_threshold_current(
        Two(), 300.0, guess=2e4, ceiling=2e4
    )
    train = resonance.epsg_train_threshold_conductance(
        Two(), 300.0, guess=3000.0, ceiling=2000.0
    )
    assert train == resonance.epsg_train_threshold_conductance(
        Two(), 300.0, guess=2000.0, ceiling=2000.0
    )
    assert math.isfinite(sine) and math.isfinite(train)
